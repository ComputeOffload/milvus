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

#include "storage/IndexMmapStorage.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <limits>
#include <filesystem>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "common/EasyAssert.h"
#include "common/File.h"
#include "storage/MmapManager.h"

namespace milvus::storage {

IndexMmapStorage::IndexMmapStorage()
    : IndexMmapStorage(MmapManager::GetInstance().GetDaxAllocator()) {
}

IndexMmapStorage::IndexMmapStorage(std::shared_ptr<DaxRegionManager> allocator)
    : allocator_(std::move(allocator)) {
}

MmapMemoryView
IndexMmapStorage::Track(MmapMemoryView view) {
    struct TrackedOwner {
        MmapMemoryView memory;
        std::shared_ptr<std::atomic<size_t>> counter;
        TrackedOwner(MmapMemoryView memory,
                     std::shared_ptr<std::atomic<size_t>> counter)
            : memory(std::move(memory)), counter(std::move(counter)) {
            this->counter->fetch_add(this->memory.size(),
                                     std::memory_order_relaxed);
        }
        ~TrackedOwner() {
            counter->fetch_sub(memory.size(), std::memory_order_relaxed);
        }
    };
    auto owner = std::make_shared<TrackedOwner>(std::move(view), dax_bytes_);
    return MmapMemoryView(owner, owner->memory.data(), owner->memory.size(),
                          owner->memory.reserved_bytes(), MmapBackendKind::Dax);
}

void*
IndexMmapStorage::Map(
    void* address, size_t bytes, int prot, int flags, int fd, off_t offset) {
    AssertInfo(address == nullptr && !(flags & MAP_FIXED),
               "index mappings must not replace an existing address");
    MmapMemoryView view;
    if (!allocator_) {
        auto* mapped = ::mmap(address, bytes, prot, flags, fd, offset);
        if (mapped == MAP_FAILED) {
            return MAP_FAILED;
        }
        auto owner = std::shared_ptr<void>(
            mapped, [bytes](void* p) { ::munmap(p, bytes); });
        view = MmapMemoryView(std::move(owner),
                              static_cast<uint8_t*>(mapped),
                              bytes,
                              bytes,
                              MmapBackendKind::File);
    } else {
        AssertInfo(
            bytes > 0 && offset >= 0,
            "index mapping requires a positive size and nonnegative offset");
        AssertInfo(!(prot & PROT_EXEC), "index payload must not be executable");
        const bool anonymous = (flags & MAP_ANONYMOUS) != 0;
        if (!anonymous) {
            struct stat info {};
            if (::fstat(fd, &info) != 0) {
                ThrowInfo(FileReadFailed,
                          "cannot stat index staging file: {}",
                          std::strerror(errno));
            }
            if (info.st_size < offset ||
                bytes > static_cast<uint64_t>(info.st_size - offset)) {
                ThrowInfo(DataFormatBroken,
                          "index mapping exceeds staging file: offset {}, "
                          "bytes {}, size {}",
                          offset,
                          bytes,
                          info.st_size);
            }
        }
        view = Track(allocator_->Allocate(bytes, 4096));
        if (!anonymous) {
            size_t copied = 0;
            while (copied < bytes) {
                const auto amount =
                    std::min<size_t>(bytes - copied, 8 * 1024 * 1024);
                const auto count = ::pread(fd,
                                           view.data() + copied,
                                           amount,
                                           offset + static_cast<off_t>(copied));
                if (count < 0) {
                    if (errno == EINTR) {
                        continue;
                    }
                    ThrowInfo(FileReadFailed,
                              "cannot read index staging file: {}",
                              std::strerror(errno));
                }
                if (count == 0) {
                    ThrowInfo(
                        DataFormatBroken,
                        "index staging file ended during load at byte {} of {}",
                        copied,
                        bytes);
                }
                copied += static_cast<size_t>(count);
            }
        }
    }
    if (allocator_) {
        allocator_->CheckHealthy();
    }
    auto* data = view.data();
    std::lock_guard lock(mutex_);
    auto guard = LockPublication();
    // Keep the local owner alive if emplace throws while holding the guard.
    const auto [entry, inserted] = mappings_.emplace(data, view);
    AssertInfo(inserted, "index mapping address is already owned");
    has_mapped_ = true;
    return data;
}

MmapMemoryView
IndexMmapStorage::Allocate(size_t bytes) {
    AssertInfo(allocator_ != nullptr, "external index allocation requires DAX");
    auto view = Track(allocator_->Allocate(bytes, 4096));
    std::lock_guard lock(mutex_);
    auto guard = LockPublication();
    has_mapped_ = true;
    return view;
}

bool
IndexMmapStorage::HasMapped() const {
    std::lock_guard lock(mutex_);
    return has_mapped_;
}

MmapMemoryView
IndexMmapStorage::CreatePayload(const std::string& name, size_t bytes) {
    auto view = Allocate(std::max<size_t>(1, bytes));
    auto owner = std::make_shared<MmapMemoryView>(view);
    MmapMemoryView payload(
        owner, view.data(), bytes, view.reserved_bytes(), MmapBackendKind::Dax);
    const auto key = std::filesystem::path(name).lexically_normal().string();
    std::lock_guard lock(mutex_);
    auto guard = LockPublication();
    AssertInfo(payloads_.emplace(key, payload).second,
               "duplicate index payload: {}",
               name);
    fileless_load_ = true;
    return payload;
}

MmapMemoryView
IndexMmapStorage::GetPayload(const std::string& name) const {
    CheckHealthy();
    const auto key = std::filesystem::path(name).lexically_normal().string();
    std::lock_guard lock(mutex_);
    auto it = payloads_.find(key);
    AssertInfo(it != payloads_.end(), "index payload is not loaded: {}", name);
    auto guard = LockPublication();
    return it->second;
}

bool
IndexMmapStorage::HasPayload(const std::string& name) const {
    std::lock_guard lock(mutex_);
    return payloads_.count(
               std::filesystem::path(name).lexically_normal().string()) != 0;
}
bool
IndexMmapStorage::FilelessLoad() const {
    std::lock_guard lock(mutex_);
    return fileless_load_;
}

void
IndexMmapStorage::ClearPayloads() noexcept {
    std::lock_guard lock(mutex_);
    payloads_.clear();
}
void
IndexMmapStorage::RemovePayload(const std::string& name) noexcept {
    try {
        auto key = std::filesystem::path(name).lexically_normal().string();
        std::lock_guard lock(mutex_);
        payloads_.erase(key);
    } catch (...) {
        // Cleanup is best-effort; the index still owns the payload.
    }
}

void
IndexMmapStorage::CheckHealthy() const {
    if (allocator_) {
        allocator_->CheckHealthy();
    }
}

void*
IndexMmapStorage::MapPath(const std::string& path, size_t bytes) {
    if (!IsDax()) {
        auto file = File::Open(path, O_RDONLY);
        return Map(
            nullptr, bytes, PROT_READ, MAP_PRIVATE, file.Descriptor(), 0);
    }
    CheckHealthy();
    // Normalize before publishing; this can allocate.
    const auto key = std::filesystem::path(path).lexically_normal().string();
    std::lock_guard lock(mutex_);
    auto payload = payloads_.find(key);
    AssertInfo(payload != payloads_.end(), "index payload is not loaded: {}", path);
    AssertInfo(payload->second.size() == bytes,
               "index payload size mismatch: {}",
               path);
    auto* data = payload->second.data();
    auto guard = LockPublication();
    AssertInfo(mappings_.emplace(data, payload->second).second,
               "index payload is already mapped: {}",
               path);
    payloads_.erase(payload);
    return data;
}

int
IndexMmapStorage::Unmap(void* address, size_t bytes) noexcept {
    std::lock_guard lock(mutex_);
    auto entry = mappings_.find(address);
    if (entry == mappings_.end() || entry->second.size() != bytes) {
        errno = EINVAL;
        return -1;
    }
    mappings_.erase(entry);
    return 0;
}

MmapMemoryView
IndexMmapStorage::Pin(const void* address) const {
    std::lock_guard lock(mutex_);
    auto entry = mappings_.find(address);
    AssertInfo(entry != mappings_.end(), "index mapping is not owned");
    return entry->second;
}

MmapMemoryView
IndexMmapStorage::MapFile(const std::string& path) {
    CheckHealthy();
    const auto key = std::filesystem::path(path).lexically_normal().string();
    {
        std::lock_guard lock(mutex_);
        auto it = payloads_.find(key);
        if (it != payloads_.end()) {
            auto guard = LockPublication();
            return it->second;
        }
        AssertInfo(!fileless_load_, "index payload is not loaded: {}", path);
    }
    auto file = File::Open(path, O_RDONLY);
    struct stat info {};
    if (::fstat(file.Descriptor(), &info) != 0) {
        ThrowInfo(FileReadFailed,
                  "cannot stat index file {}: {}",
                  path,
                  std::strerror(errno));
    }
    if (info.st_size == 0 && IsDax()) {
        auto owner = std::make_shared<MmapMemoryView>(Allocate(1));
        return MmapMemoryView(owner,
                              owner->data(),
                              0,
                              owner->reserved_bytes(),
                              MmapBackendKind::Dax);
    }
    if (info.st_size <= 0 || static_cast<uint64_t>(info.st_size) >
                                 std::numeric_limits<size_t>::max()) {
        ThrowInfo(DataFormatBroken,
                  "invalid index file size {}: {}",
                  path,
                  info.st_size);
    }
    auto* address = Map(
        nullptr, info.st_size, PROT_READ, MAP_PRIVATE, file.Descriptor(), 0);
    if (address == MAP_FAILED) {
        ThrowInfo(MmapError,
                  "cannot map index file {}: {}",
                  path,
                  std::strerror(errno));
    }
    auto view = Pin(address);
    Unmap(address, info.st_size);
    return view;
}

size_t
IndexMmapStorage::MappedBytes() const {
    std::lock_guard lock(mutex_);
    size_t bytes = 0;
    for (const auto& [address, view] : mappings_) {
        bytes += view.size();
    }
    return bytes;
}
}  // namespace milvus::storage
