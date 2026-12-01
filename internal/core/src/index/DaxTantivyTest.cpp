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
#include <filesystem>
#include <fstream>
#include <unistd.h>

#include "tantivy-wrapper.h"
#include "test_utils/DaxTestUtils.h"

namespace milvus::index {
namespace {
void
Collect(void* output, const uint32_t* ids, uintptr_t count) {
    auto& result = *static_cast<std::vector<uint32_t>*>(output);
    result.insert(result.end(), ids, ids + count);
}

TEST(DaxTantivy, V5AndCurrentReaderSearchReloadMoveAndRelease) {
    for (uint32_t version : {5, 7}) {
        SCOPED_TRACE(version);
        test::DaxTestRegion region;
        const auto path = "/tmp/dax-tantivy-" + std::to_string(getpid()) + "-" +
                          std::to_string(version);
        std::filesystem::remove_all(path);
        std::filesystem::create_directories(path);
        struct Cleanup {
            std::string path;
            ~Cleanup() {
                std::filesystem::remove_all(path);
            }
        } cleanup{path};
        {
            tantivy::TantivyIndexWrapper writer("value",
                                                TantivyDataType::I64,
                                                path.c_str(),
                                                version,
                                                false,
                                                false,
                                                1,
                                                16 * 1024 * 1024);
            const int64_t values[] = {7, 10, 7, 20, 30};
            writer.add_data(values, 5, 0);
            writer.finish();
        }
        {
            auto buffers =
                std::make_shared<storage::IndexMmapStorage>(region.allocator);
            const auto logical =
                "/proc/milvus-dax-tantivy-" + std::to_string(version);
            for (const auto& entry :
                 std::filesystem::directory_iterator(path)) {
                if (!entry.is_regular_file())
                    continue;
                auto memory = buffers->CreatePayload(
                    logical + "/" + entry.path().filename().string(),
                    entry.file_size());
                std::ifstream input(entry.path(), std::ios::binary);
                input.read(reinterpret_cast<char*>(memory.data()),
                           memory.size());
                ASSERT_TRUE(input.good());
            }
            {
                tantivy::TantivyIndexWrapper reader(
                    logical.c_str(), true, Collect, buffers);
                ASSERT_EQ(reader.count(), 5);
                const int64_t key = 7;
                std::vector<uint32_t> hits;
                reader.terms_query(&key, 1, &hits);
                EXPECT_EQ(hits.size(), 2);
                reader.reload();
                reader.create_reader(Collect);
                EXPECT_EQ(reader.count(), 5);
                EXPECT_FALSE(std::filesystem::exists(logical));
            }
            buffers->ClearPayloads();
            EXPECT_EQ(region.allocator->Usage().allocated, 0);
        }
        auto storage =
            std::make_shared<storage::IndexMmapStorage>(region.allocator);
        {
            tantivy::TantivyIndexWrapper reader(
                path.c_str(), true, Collect, storage);
            ASSERT_GT(region.allocator->Usage().allocated, 0);
            auto bytes = region.allocator->Usage().allocated;
            EXPECT_EQ(reader.count(), 5);
            std::vector<uint32_t> result;
            const int64_t key = 7;
            reader.terms_query(&key, 1, &result);
            std::sort(result.begin(), result.end());
            EXPECT_EQ(result, (std::vector<uint32_t>{0, 2}));
            reader.reload();
            EXPECT_EQ(region.allocator->Usage().allocated, bytes);
            tantivy::TantivyIndexWrapper moved(std::move(reader));
            EXPECT_EQ(moved.count(), 5);
            moved.create_reader(Collect);
            EXPECT_EQ(moved.count(), 5);
        }
        EXPECT_EQ(region.allocator->Usage().allocated, 0);
        {
            tantivy::TantivyIndexWrapper host(
                path.c_str(), false, Collect, storage);
            EXPECT_EQ(host.count(), 5);
            EXPECT_EQ(region.allocator->Usage().allocated, 0);
            tantivy::TantivyIndexWrapper moved(std::move(host));
            moved.free();
            moved.create_reader(Collect);
            EXPECT_EQ(moved.count(), 5);
            EXPECT_EQ(region.allocator->Usage().allocated, 0);
        }
        test::DaxTestRegion small(4096);
        auto tiny =
            std::make_shared<storage::IndexMmapStorage>(small.allocator);
        try {
            tantivy::TantivyIndexWrapper failed(
                path.c_str(), true, Collect, tiny);
            FAIL() << "all payload mappings cannot fit in a single page";
        } catch (const SegcoreError& error) {
            EXPECT_EQ(error.get_error_code(), InsufficientResource);
        }
        EXPECT_EQ(small.allocator->Usage().allocated, 0);
        EXPECT_EQ(small.allocator->Usage().reserved, 0);
    }
}
}  // namespace
}  // namespace milvus::index
