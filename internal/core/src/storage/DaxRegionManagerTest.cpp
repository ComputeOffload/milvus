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

#include <gtest/gtest.h>

#include <algorithm>
#include <barrier>
#include <cstdlib>
#include <cstring>
#include <future>
#include <limits>
#include <thread>
#include <vector>

#include "common/EasyAssert.h"
#include "storage/DaxRegionManager.h"

namespace milvus::storage {
namespace {
MmapRegion
TestRegion(size_t bytes = 4096) {
    auto* data = static_cast<uint8_t*>(std::aligned_alloc(64, bytes));
    if (!data) {
        throw std::bad_alloc();
    }
    std::memset(data, 0xa5, bytes);
    return {MmapMemoryView(std::shared_ptr<void>(data, std::free),
                           data,
                           bytes,
                           bytes,
                           MmapBackendKind::Dax),
            64};
}

template <typename F>
void
CheckDaxError(F&& call, ErrorCode code) {
    try {
        call();
        FAIL() << "Expected typed error";
    } catch (const SegcoreError& error) {
        EXPECT_EQ(error.get_error_code(), code);
    }
}

TEST(DaxRegionManager, ReservationCommitAndLastOwnerRelease) {
    DaxRegionManager manager(TestRegion());
    auto ticket = manager.Reserve(100, 64);
    EXPECT_EQ(manager.Usage().reserved, 128);
    EXPECT_EQ(manager.Usage().allocated, 0);
    auto view = ticket.Commit();
    EXPECT_EQ(view.size(), 100);
    EXPECT_EQ(view.reserved_bytes(), 128);
    EXPECT_EQ(manager.Usage().reserved, 0);
    EXPECT_EQ(manager.Usage().allocated, 128);
    EXPECT_TRUE(std::all_of(
        view.data(), view.data() + 128, [](uint8_t x) { return x == 0; }));
    std::memset(view.data(), 0x5a, 128);
    auto retained = view;
    view = {};
    EXPECT_EQ(manager.Usage().allocated, 128);
    retained = {};
    EXPECT_EQ(manager.Usage().available, 4096);
    auto reused = manager.Allocate(100, 64);
    EXPECT_TRUE(std::all_of(
        reused.data(), reused.data() + 128, [](uint8_t x) { return x == 0; }));
    CheckDaxError([&] { ticket.Commit(); }, UnexpectedError);
}

TEST(DaxRegionManager, CancelMoveAndInvalidTickets) {
    DaxRegionManager manager(TestRegion());
    auto first = manager.Reserve(128);
    auto second = manager.Reserve(256);
    second = std::move(first);
    EXPECT_EQ(manager.Usage().reserved, 128);
    CheckDaxError([&] { first.Commit(); }, UnexpectedError);
    second.Cancel();
    second.Cancel();
    CheckDaxError([&] { second.Commit(); }, UnexpectedError);
    EXPECT_EQ(manager.Usage().reserved, 0);
    EXPECT_EQ(manager.Usage().available, 4096);
    {
        auto partial = manager.Reserve(512);
        EXPECT_EQ(manager.Usage().reserved, 512);
    }
    EXPECT_EQ(manager.Usage().largest_free, 4096);
    DaxReservation invalid;
    CheckDaxError([&] { invalid.Commit(); }, UnexpectedError);
}

TEST(DaxRegionManager, ZeroOverflowAlignmentAndCapacity) {
    DaxRegionManager manager(TestRegion());
    auto zero = manager.Reserve(0, 64);
    auto moved = std::move(zero);
    CheckDaxError([&] { zero.Commit(); }, UnexpectedError);
    auto empty = moved.Commit();
    EXPECT_EQ(empty.size(), 0);
    EXPECT_EQ(empty.data(), nullptr);
    EXPECT_EQ(empty.backend(), MmapBackendKind::Dax);
    CheckDaxError([&] { moved.Commit(); }, UnexpectedError);
    CheckDaxError([&] { manager.Reserve(1, 0); }, UnexpectedError);
    CheckDaxError([&] { manager.Reserve(1, 3); }, UnexpectedError);
    CheckDaxError(
        [&] { manager.Reserve(std::numeric_limits<size_t>::max(), 16); },
        UnexpectedError);
    CheckDaxError([&] { manager.Reserve(8192, 1); }, InsufficientResource);
    EXPECT_EQ(manager.Usage().allocation_failures, 4);
    auto view = manager.Allocate(10, 512);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(view.data()) % 512, 0);
    EXPECT_EQ(view.reserved_bytes(), 512);
    view = {};
    EXPECT_EQ(manager.Usage().available, 4096);
    EXPECT_EQ(manager.Usage().largest_free, 4096);
}

TEST(DaxRegionManager, FragmentationAndCoalescing) {
    DaxRegionManager manager(TestRegion(1024));
    auto a = manager.Allocate(256, 64);
    auto b = manager.Allocate(256, 64);
    auto c = manager.Allocate(256, 64);
    auto d = manager.Allocate(256, 64);
    a = {};
    c = {};
    EXPECT_EQ(manager.Usage().available, 512);
    EXPECT_EQ(manager.Usage().largest_free, 256);
    CheckDaxError([&] { manager.Reserve(512, 64); }, InsufficientResource);
    b = {};
    auto combined = manager.Allocate(768, 64);
    EXPECT_EQ(manager.Usage().allocated, 1024);
    d = {};
    combined = {};
    EXPECT_EQ(manager.Usage().largest_free, 1024);
}

TEST(DaxRegionManager, ConcurrentReservationsCannotOvercommit) {
    DaxRegionManager manager(TestRegion());
    std::barrier gate(32);
    std::vector<std::future<MmapMemoryView>> workers;
    for (int i = 0; i < 32; ++i) {
        workers.push_back(std::async(std::launch::async, [&] {
            DaxReservation reservation;
            bool success = false;
            try {
                reservation = manager.Reserve(256, 64);
                success = true;
            } catch (const SegcoreError& error) {
                EXPECT_EQ(error.get_error_code(), InsufficientResource);
            }
            gate.arrive_and_wait();
            return success ? reservation.Commit() : MmapMemoryView{};
        }));
    }
    std::vector<MmapMemoryView> views;
    for (auto& worker : workers) {
        auto view = worker.get();
        if (view.has_owner()) {
            views.push_back(std::move(view));
        }
    }
    ASSERT_EQ(views.size(), 16);
    EXPECT_EQ(manager.Usage().allocated, 4096);
    EXPECT_EQ(manager.Usage().reserved, 0);
    EXPECT_EQ(manager.Usage().allocation_failures, 16);
    for (size_t i = 0; i < views.size(); ++i) {
        for (size_t j = i + 1; j < views.size(); ++j) {
            EXPECT_NE(views[i].data(), views[j].data());
        }
    }
    workers.clear();
    for (auto& view : views) {
        workers.push_back(
            std::async(std::launch::async, [owned = std::move(view)]() mutable {
                owned = {};
                return MmapMemoryView{};
            }));
    }
    for (auto& worker : workers) {
        worker.get();
    }
    EXPECT_EQ(manager.Usage().available, 4096);
    EXPECT_EQ(manager.Usage().largest_free, 4096);
}

TEST(DaxRegionManager, AllocationOutlivesManager) {
    auto region = TestRegion();
    auto manager = std::make_unique<DaxRegionManager>(std::move(region));
    auto reserved = manager->Reserve(128);
    manager.reset();
    auto view = reserved.Commit();
    view.data()[0] = 7;
    EXPECT_EQ(view.data()[0], 7);
    auto retained = view;
    view = {};
    EXPECT_EQ(retained.data()[0], 7);
    retained = {};
}

TEST(DaxRegionManager, InterleavedReserveCommitCancelAndRelease) {
    DaxRegionManager manager(TestRegion(65536));
    std::barrier gate(16);
    std::vector<std::future<void>> workers;
    for (int id = 1; id <= 16; ++id) {
        workers.push_back(std::async(std::launch::async, [&, id] {
            gate.arrive_and_wait();
            for (int i = 0; i < 200; ++i) {
                const size_t bytes = 33 + ((i * 37 + id) % 512);
                auto reservation = manager.Reserve(bytes, 64);
                if (i % 3 == 0) {
                    reservation.Cancel();
                    continue;
                }
                auto view = reservation.Commit();
                std::memset(view.data(), id, view.size());
                auto retained = view;
                view = {};
                std::this_thread::yield();
                EXPECT_TRUE(std::all_of(retained.data(),
                                        retained.data() + retained.size(),
                                        [id](uint8_t x) { return x == id; }));
            }
        }));
    }
    for (auto& worker : workers) {
        worker.get();
    }
    EXPECT_EQ(manager.Usage().allocated, 0);
    EXPECT_EQ(manager.Usage().reserved, 0);
    EXPECT_EQ(manager.Usage().available, 65536);
    EXPECT_EQ(manager.Usage().largest_free, 65536);
    EXPECT_EQ(manager.Usage().allocation_failures, 0);
}
}  // namespace
}  // namespace milvus::storage
