// Licensed to the LF AI & Data foundation under one
// or more contributor license agreements. See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership. The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "storage/DaxRegionManager.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <exception>
#include <limits>
#include <list>
#include <mutex>
#include <utility>

#include "common/EasyAssert.h"

namespace milvus::storage {
namespace dax_detail {
enum class BlockState { Free, Reserved, Allocated };
struct Block {
    size_t offset;
    size_t bytes;
    BlockState state;
};

struct AllocatorState {
    explicit AllocatorState(MmapRegion value) : region(std::move(value)) {
        blocks.push_back({0, region.memory.size(), BlockState::Free});
    }
    MmapRegion region;
    mutable std::mutex mutex;
    std::list<Block> blocks;
    size_t reserved{0};
    size_t allocated{0};
    size_t reserved_payload{0};
    size_t allocated_payload{0};
    uint64_t failures{0};
    const std::shared_ptr<cachinglayer::PublicationGate> publication_gate =
        std::make_shared<cachinglayer::PublicationGate>();
    std::exception_ptr health_error;
    std::chrono::steady_clock::time_point next_check{};

    // Caller must hold mutex.
    void
    CheckHealthy(bool force = false) {
        const auto now = std::chrono::steady_clock::now();
        if (!health_error && region.check_available &&
            (force || now >= next_check)) {
            try {
                region.check_available();
                next_check = now + std::chrono::seconds(1);
            } catch (...) {
                auto failure = std::current_exception();
                // Lock order: allocator -> gate, or cache node -> gate.
                // Gate holders must not acquire allocator/list locks or release owners.
                try {
                    ThrowIfUnhealthy(failure);
                } catch (...) {
                    publication_gate->Close(std::current_exception());
                    health_error = std::move(failure);
                    throw;
                }
            }
        }
        ThrowIfUnhealthy(health_error);
    }

    static void
    ThrowIfUnhealthy(const std::exception_ptr& error) {
        if (error) {
            try {
                std::rethrow_exception(error);
            } catch (const std::exception& error) {
                ThrowInfo(MmapError,
                          "DAX region is unhealthy; restart required: {}",
                          error.what());
            } catch (...) {
                ThrowInfo(MmapError,
                          "DAX region is unhealthy; restart required");
            }
        }
    }
};

struct AllocationLease {
    explicit AllocationLease(std::shared_ptr<AllocatorState> value)
        : state(std::move(value)) {
    }
    std::shared_ptr<AllocatorState> state;
    std::list<Block>::iterator block;
    size_t payload_bytes{0};
    bool active{false};
    ~AllocationLease() {
        if (!active) {
            return;
        }
        std::lock_guard<std::mutex> lock(state->mutex);
        if (block->state == BlockState::Reserved) {
            state->reserved -= block->bytes;
            state->reserved_payload -= payload_bytes;
        } else {
            state->allocated -= block->bytes;
            state->allocated_payload -= payload_bytes;
        }
        block->state = BlockState::Free;
        // Release must not allocate host memory: list nodes already exist.
        if (block != state->blocks.begin()) {
            auto previous = std::prev(block);
            if (previous->state == BlockState::Free) {
                previous->bytes += block->bytes;
                state->blocks.erase(block);
                block = previous;
            }
        }
        auto next = std::next(block);
        if (next != state->blocks.end() && next->state == BlockState::Free) {
            block->bytes += next->bytes;
            state->blocks.erase(next);
        }
    }
};
}  // namespace dax_detail
using dax_detail::BlockState;

DaxReservation::DaxReservation(
    std::shared_ptr<dax_detail::AllocationLease> lease)
    : lease_(std::move(lease)) {
}

DaxReservation::DaxReservation(DaxReservation&& other) noexcept
    : lease_(std::move(other.lease_)) {
}

DaxReservation&
DaxReservation::operator=(DaxReservation&& other) noexcept {
    if (this != &other) {
        Cancel();
        lease_ = std::move(other.lease_);
    }
    return *this;
}

void
DaxReservation::Cancel() noexcept {
    lease_.reset();
}

MmapMemoryView
DaxReservation::Commit() {
    AssertInfo(
        lease_ != nullptr,
        "DAX reservation is invalid, cancelled, moved, or already committed");
    // Consume on failure too; the local lease rolls back outside the mutex.
    auto lease = std::move(lease_);
    const auto& state = lease->state;
    try {
        {
            std::lock_guard<std::mutex> lock(state->mutex);
            state->CheckHealthy();
        }
        if (!lease->active) {
            return {nullptr, nullptr, 0, 0, MmapBackendKind::Dax};
        }
        const auto block = lease->block;
        auto* data = state->region.memory.data() + block->offset;
        std::memset(data, 0, block->bytes);
        {
            std::lock_guard<std::mutex> lock(state->mutex);
            state->CheckHealthy();
            AssertInfo(block->state == BlockState::Reserved,
                       "DAX reservation is not pending");
            block->state = BlockState::Allocated;
            state->reserved -= block->bytes;
            state->reserved_payload -= lease->payload_bytes;
            state->allocated += block->bytes;
            state->allocated_payload += lease->payload_bytes;
        }
        return MmapMemoryView(lease,
                              data,
                              lease->payload_bytes,
                              block->bytes,
                              MmapBackendKind::Dax);
    } catch (...) {
        std::lock_guard<std::mutex> lock(state->mutex);
        ++state->failures;
        throw;
    }
}

DaxRegionManager::DaxRegionManager(MmapRegion region) {
    const auto& memory = region.memory;
    AssertInfo(
        memory.has_owner() && memory.data() != nullptr && memory.size() != 0 &&
            memory.backend() == MmapBackendKind::Dax &&
            memory.size() == memory.reserved_bytes() && region.alignment != 0 &&
            (region.alignment & (region.alignment - 1)) == 0 &&
            memory.size() % region.alignment == 0 &&
            reinterpret_cast<uintptr_t>(memory.data()) % region.alignment ==
                0 &&
            memory.size() <= std::numeric_limits<uintptr_t>::max() -
                                 reinterpret_cast<uintptr_t>(memory.data()),
        "DAX allocator requires a valid owned region");
    state_ = std::make_shared<dax_detail::AllocatorState>(std::move(region));
}

DaxReservation
DaxRegionManager::Reserve(size_t payload_bytes, size_t alignment) {
    std::lock_guard<std::mutex> lock(state_->mutex);
    try {
        state_->CheckHealthy();
        if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
            ThrowInfo(
                UnexpectedError,
                "DAX allocation alignment must be a nonzero power of two");
        }
        if (payload_bytes == 0) {
            return DaxReservation(
                std::make_shared<dax_detail::AllocationLease>(state_));
        }
        if (payload_bytes >
            std::numeric_limits<size_t>::max() - (alignment - 1)) {
            ThrowInfo(UnexpectedError,
                      "DAX allocation size/alignment overflows");
        }
        const auto bytes = (payload_bytes + alignment - 1) & ~(alignment - 1);
        const auto base =
            reinterpret_cast<uintptr_t>(state_->region.memory.data());
        for (auto it = state_->blocks.begin(); it != state_->blocks.end();
             ++it) {
            if (it->state != BlockState::Free) {
                continue;
            }
            const size_t padding =
                (alignment - ((base + it->offset) & (alignment - 1))) &
                (alignment - 1);
            if (padding > it->bytes || bytes > it->bytes - padding) {
                continue;
            }
            auto lease = std::make_shared<dax_detail::AllocationLease>(state_);
            auto allocated = state_->blocks.insert(
                it, {it->offset + padding, bytes, BlockState::Reserved});
            try {
                if (padding != 0) {
                    state_->blocks.insert(
                        allocated, {it->offset, padding, BlockState::Free});
                }
            } catch (...) {
                state_->blocks.erase(allocated);
                throw;
            }
            const size_t consumed = padding + bytes;
            it->offset += consumed;
            it->bytes -= consumed;
            if (it->bytes == 0) {
                state_->blocks.erase(it);
            }
            lease->block = allocated;
            lease->payload_bytes = payload_bytes;
            lease->active = true;
            state_->reserved += bytes;
            state_->reserved_payload += payload_bytes;
            return DaxReservation(std::move(lease));
        }
        ThrowInfo(
            InsufficientResource,
            "DAX region has no contiguous space for {} bytes aligned to {}",
            payload_bytes,
            alignment);
    } catch (...) {
        ++state_->failures;
        throw;
    }
}

MmapMemoryView
DaxRegionManager::Allocate(size_t payload_bytes, size_t alignment) {
    return Reserve(payload_bytes, alignment).Commit();
}

DaxUsage
DaxRegionManager::Usage() const {
    std::lock_guard<std::mutex> lock(state_->mutex);
    size_t largest = 0;
    for (const auto& block : state_->blocks) {
        if (block.state == BlockState::Free) {
            largest = std::max(largest, block.bytes);
        }
    }
    const size_t total = state_->region.memory.size();
    return {total,
            state_->allocated,
            state_->reserved,
            total - state_->allocated - state_->reserved,
            largest,
            state_->failures,
            state_->allocated_payload,
            state_->reserved_payload,
            !state_->health_error};
}

void
DaxRegionManager::CheckHealthy(bool force) const {
    std::lock_guard<std::mutex> lock(state_->mutex);
    state_->CheckHealthy(force);
}

std::shared_ptr<cachinglayer::PublicationGate>
DaxRegionManager::GetPublicationGate() const {
    return state_->publication_gate;
}
}  // namespace milvus::storage
