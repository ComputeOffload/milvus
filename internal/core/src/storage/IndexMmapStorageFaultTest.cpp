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
#include <cstdlib>
#include <new>
#include <sys/mman.h>
#include "storage/IndexMmapStorage.h"
#include "test_utils/DaxTestUtils.h"

// Build separately: this test overrides global operator new/delete.
namespace {
thread_local long fail_allocation_at = -1;
thread_local long allocation_ordinal = 0;
struct Injection {
    explicit Injection(long ordinal) {
        allocation_ordinal = 0;
        fail_allocation_at = ordinal;
    }
    ~Injection() {
        fail_allocation_at = -1;
    }
};
}  // namespace
void*
operator new(std::size_t size) {
    if (fail_allocation_at >= 0 && allocation_ordinal++ == fail_allocation_at)
        throw std::bad_alloc();
    if (auto* p = std::malloc(size ? size : 1))
        return p;
    throw std::bad_alloc();
}
void
operator delete(void* p) noexcept {
    std::free(p);
}
void
operator delete(void* p, std::size_t) noexcept {
    std::free(p);
}

namespace milvus::storage {
TEST(IndexMmapStorageFault, FilelessAdoptionFailureDoesNotPublishMapping) {
    size_t failures = 0;
    bool completed = false;
    const std::string path =
        "/proc/milvus-dax-fileless/" + std::string(256, 'x');
    for (long ordinal = 0; ordinal < 64; ++ordinal) {
        SCOPED_TRACE(ordinal);
        test::DaxTestRegion region;
        IndexMmapStorage storage(region.allocator);
        auto input = storage.CreatePayload(path, 4096);
        input.data()[0] = 42;
        void* mapped = nullptr;
        bool threw = false;
        try {
            Injection injection(ordinal);
            mapped = storage.MapPath(path, input.size());
        } catch (const std::bad_alloc&) {
            threw = true;
            ++failures;
        }
        if (threw) {
            EXPECT_EQ(storage.MappedBytes(), 0);
            EXPECT_TRUE(storage.HasPayload(path));
            EXPECT_EQ(storage.GetPayload(path).data()[0], 42);
            input = {};
            storage.ClearPayloads();
            EXPECT_EQ(region.allocator->Usage().allocated, 0);
            EXPECT_EQ(region.allocator->Usage().reserved, 0);
        } else {
            EXPECT_FALSE(storage.HasPayload(path));
            EXPECT_EQ(static_cast<uint8_t*>(mapped)[0], 42);
            EXPECT_EQ(storage.Unmap(mapped, input.size()), 0);
            input = {};
            EXPECT_EQ(region.allocator->Usage().allocated, 0);
            completed = true;
            break;
        }
    }
    EXPECT_GT(failures, 0);
    EXPECT_TRUE(completed);
}

TEST(IndexMmapStorageFault, EveryMetadataAllocationFailureReclaimsDax) {
    size_t failures = 0;
    bool completed = false;
    for (long ordinal = 0; ordinal < 32; ++ordinal) {
        SCOPED_TRACE(ordinal);
        test::DaxTestRegion region;
        IndexMmapStorage storage(region.allocator);
        void* mapped = nullptr;
        bool threw = false;
        try {
            Injection injection(ordinal);
            mapped = storage.Map(nullptr,
                                 12345,
                                 PROT_READ | PROT_WRITE,
                                 MAP_PRIVATE | MAP_ANONYMOUS,
                                 -1,
                                 0);
        } catch (const std::bad_alloc&) {
            threw = true;
            ++failures;
        }
        if (threw) {
            EXPECT_EQ(storage.MappedBytes(), 0);
            EXPECT_EQ(region.allocator->Usage().allocated, 0);
            EXPECT_EQ(region.allocator->Usage().reserved, 0);
            auto all = region.allocator->Allocate(region.size);
            EXPECT_EQ(all.size(), region.size);
        } else {
            ASSERT_NE(mapped, nullptr);
            EXPECT_EQ(storage.Unmap(mapped, 12345), 0);
            EXPECT_EQ(region.allocator->Usage().allocated, 0);
            completed = true;
            break;
        }
    }
    EXPECT_TRUE(completed);
    EXPECT_GE(failures, 4);
    std::cout << "Index mmap metadata OOM ordinals verified=" << failures
              << '\n';
}
}  // namespace milvus::storage
