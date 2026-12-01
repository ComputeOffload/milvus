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
#include <barrier>
#include <cstdlib>
#include <cstring>
#include <future>
#include <unordered_set>

#include "common/EasyAssert.h"
#include "storage/DaxRegionManager.h"
#include "storage/MmapChunkManager.h"

namespace milvus::storage {
namespace {
std::shared_ptr<DaxRegionManager>
Allocator() {
    constexpr size_t bytes = 65536;
    auto* data = static_cast<uint8_t*>(std::aligned_alloc(4096, bytes));
    if (!data) {
        throw std::bad_alloc();
    }
    return std::make_shared<DaxRegionManager>(
        MmapRegion{MmapMemoryView(std::shared_ptr<void>(data, std::free),
                                  data,
                                  bytes,
                                  bytes,
                                  MmapBackendKind::Dax),
                   4096});
}

TEST(DaxChunkManager, DescriptorPinsDataAfterUnregisterAndManagerDestruction) {
    auto allocator = Allocator();
    auto manager = std::make_unique<MmapChunkManager>(allocator);
    auto descriptor = manager->Register();
    auto* data = static_cast<uint64_t*>(manager->Allocate(descriptor, 8));
    *data = 12345;
    auto query_pin = descriptor;
    manager->UnRegister(descriptor);
    EXPECT_FALSE(manager->HasRegister(descriptor));
    EXPECT_THROW(manager->Allocate(descriptor, 8), SegcoreError);
    manager->UnRegister(descriptor);
    manager.reset();
    descriptor.reset();
    EXPECT_EQ(*data, 12345);
    EXPECT_GT(allocator->Usage().allocated, 0);
    query_pin.reset();
    EXPECT_EQ(allocator->Usage().allocated, 0);
}

TEST(DaxChunkManager, RejectsForeignDescriptorsAndPreservesAlignment) {
    auto allocator = Allocator();
    MmapChunkManager first(allocator), second(allocator);
    auto descriptor = first.Register();
    ASSERT_NE(first.Allocate(descriptor, 0), nullptr);
    ASSERT_NE(first.Allocate(descriptor, 1), nullptr);
    auto* typed = first.Allocate(descriptor, sizeof(double));
    EXPECT_EQ(reinterpret_cast<uintptr_t>(typed) % alignof(std::max_align_t),
              0);
    EXPECT_FALSE(second.HasRegister(descriptor));
    EXPECT_THROW(second.Allocate(descriptor, 8), SegcoreError);
    EXPECT_THROW(second.UnRegister(descriptor), SegcoreError);
    EXPECT_FALSE(first.HasRegister(nullptr));
    EXPECT_THROW(first.Allocate(nullptr, 8), SegcoreError);
}

TEST(DaxChunkManager, ConcurrentPayloadsAreDistinctAndReclaimedTogether) {
    auto allocator = Allocator();
    MmapChunkManager manager(allocator);
    auto descriptor = manager.Register();
    std::vector<std::future<std::vector<uint8_t*>>> workers;
    for (int worker = 0; worker < 8; ++worker) {
        workers.emplace_back(
            std::async(std::launch::async, [&, worker, descriptor] {
                std::vector<uint8_t*> addresses;
                for (int i = 0; i < 64; ++i) {
                    auto* data =
                        static_cast<uint8_t*>(manager.Allocate(descriptor, 64));
                    std::memset(data, worker + 1, 64);
                    addresses.push_back(data);
                }
                return addresses;
            }));
    }
    std::unordered_set<uint8_t*> addresses;
    for (int worker = 0; worker < 8; ++worker) {
        for (auto* data : workers[worker].get()) {
            EXPECT_TRUE(addresses.insert(data).second);
            for (int i = 0; i < 64; ++i) {
                EXPECT_EQ(data[i], worker + 1);
            }
        }
    }
    EXPECT_EQ(allocator->Usage().allocated, 8 * 64 * 64);
    workers.clear();
    descriptor.reset();
    EXPECT_EQ(allocator->Usage().allocated, 0);
}

TEST(DaxChunkManager, UnregisterRacesWithWritersWithoutInvalidatingTheirPins) {
    auto allocator = Allocator();
    MmapChunkManager manager(allocator);
    auto descriptor = manager.Register();
    std::barrier start(9);
    std::promise<void> unregistered;
    auto after_unregister = unregistered.get_future().share();
    std::vector<std::future<std::vector<uint8_t*>>> writers;
    for (int worker = 0; worker < 8; ++worker) {
        writers.emplace_back(std::async(std::launch::async, [&, descriptor] {
            std::vector<uint8_t*> payloads;
            payloads.push_back(
                static_cast<uint8_t*>(manager.Allocate(descriptor, 64)));
            start.arrive_and_wait();
            for (int i = 0; i < 64; ++i) {
                try {
                    auto* data =
                        static_cast<uint8_t*>(manager.Allocate(descriptor, 64));
                    std::memset(data, 0x3c, 64);
                    payloads.push_back(data);
                } catch (const SegcoreError& error) {
                    EXPECT_EQ(error.get_error_code(), UnexpectedError);
                    break;
                }
            }
            after_unregister.wait();
            std::memset(payloads.front(), 0x3c, 64);
            return payloads;
        }));
    }
    start.arrive_and_wait();
    manager.UnRegister(descriptor);
    unregistered.set_value();
    std::unordered_set<uint8_t*> addresses;
    for (auto& writer : writers) {
        for (auto* data : writer.get()) {
            EXPECT_TRUE(addresses.insert(data).second);
            EXPECT_EQ(data[0], 0x3c);
            EXPECT_EQ(data[63], 0x3c);
        }
    }
    EXPECT_FALSE(manager.HasRegister(descriptor));
    EXPECT_THROW(manager.Allocate(descriptor, 64), SegcoreError);
    EXPECT_GE(addresses.size(), 8);
    EXPECT_EQ(allocator->Usage().allocated, addresses.size() * 64);
    writers.clear();
    descriptor.reset();
    EXPECT_EQ(allocator->Usage().allocated, 0);
}

TEST(DaxChunkManager,
     CapacityFailureKeepsExistingPayloadAndReclaimsFailedOwner) {
    auto allocator = Allocator();
    MmapChunkManager manager(allocator);
    auto descriptor = manager.Register();
    auto* data = static_cast<uint8_t*>(manager.Allocate(descriptor, 65536));
    data[0] = 42;
    auto failed = manager.Register();
    try {
        manager.Allocate(failed, 1);
        FAIL() << "exhausted DAX must not fall back to file";
    } catch (const SegcoreError& error) {
        EXPECT_EQ(error.get_error_code(), InsufficientResource);
    }
    failed.reset();
    EXPECT_EQ(data[0], 42);
    EXPECT_EQ(allocator->Usage().allocated, 65536);
    descriptor.reset();
    EXPECT_EQ(allocator->Usage().available, 65536);
}
}  // namespace
}  // namespace milvus::storage
