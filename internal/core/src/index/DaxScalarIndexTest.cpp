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
#include <numeric>
#include <filesystem>
#include <unistd.h>

#include "index/BitmapIndex.h"
#include "index/ScalarIndexSort.h"
#include "index/StringIndexMarisa.h"
#include "index/StringIndexSort.h"
#include "index/FMIndex.h"
#include "index/InvertedIndexTantivy.h"
#include "storage/Util.h"
#include "test_utils/Constants.h"
#include "test_utils/DaxTestUtils.h"

namespace milvus::index {
namespace {
TEST(DaxScalarIndex, SortQueryReadsDaxAndReclaims) {
    test::DaxTestRegion region;
    std::vector<int64_t> values{50, 10, 30, 20, 40};
    ScalarIndexSort<int64_t> built;
    built.Build(values.size(), values.data());
    auto binary = built.Serialize({});
    {
        ScalarIndexSort<int64_t> loaded;
        loaded.SetMmapStorage(
            std::make_shared<storage::IndexMmapStorage>(region.allocator));
        loaded.Load(binary, {{ENABLE_MMAP, true}});
        ASSERT_TRUE(region.Contains(loaded.begin()));
        auto matches = loaded.Range(int64_t{20}, true, int64_t{40}, true);
        EXPECT_EQ(matches.count(), 3);
        for (size_t i = 0; i < values.size(); ++i)
            EXPECT_EQ(loaded.Reverse_Lookup(i), values[i]);
        EXPECT_GT(region.allocator->Usage().allocated, 0);
        EXPECT_THROW(loaded.SetMmapStorage(
                         std::make_shared<storage::IndexMmapStorage>(nullptr)),
                     SegcoreError);
    }
    EXPECT_EQ(region.allocator->Usage().allocated, 0);
}

TEST(DaxScalarIndex, StringSortAndMarisaLegacyViews) {
    const std::vector<std::string> values{"alpha", "beta", "", "alpha", "한글"};
    for (bool marisa : {false, true}) {
        test::DaxTestRegion region;
        std::unique_ptr<ScalarIndex<std::string>> built =
            marisa ? std::unique_ptr<ScalarIndex<std::string>>(
                         new StringIndexMarisa())
                   : std::unique_ptr<ScalarIndex<std::string>>(
                         new StringIndexSort());
        built->Build(values.size(), values.data());
        auto binary = built->Serialize({});
        {
            std::unique_ptr<ScalarIndex<std::string>> loaded =
                marisa ? std::unique_ptr<ScalarIndex<std::string>>(
                             new StringIndexMarisa())
                       : std::unique_ptr<ScalarIndex<std::string>>(
                             new StringIndexSort());
            loaded->SetMmapStorage(
                std::make_shared<storage::IndexMmapStorage>(region.allocator));
            Config config{{MMAP_FILE_PATH,
                           "/proc/milvus-dax-fileless-string-" +
                               std::to_string(getpid()) +
                               (marisa ? "-marisa" : "-sort")}};
            loaded->Load(binary, config);
            EXPECT_GT(region.allocator->Usage().allocated, 0);
            std::string key = "alpha";
            EXPECT_EQ(loaded->In(1, &key).count(), 2);
            for (size_t i = 0; i < values.size(); ++i)
                EXPECT_EQ(loaded->Reverse_Lookup(i), values[i]);
            EXPECT_THROW(
                loaded->SetMmapStorage(
                    std::make_shared<storage::IndexMmapStorage>(nullptr)),
                SegcoreError);
        }
        EXPECT_EQ(region.allocator->Usage().allocated, 0);
    }
}

TEST(DaxScalarIndex, BitmapFrozenPayloadAndExistingSmallBitsetPolicy) {
    storage::StorageConfig storage_config;
    storage_config.storage_type = "local";
    storage_config.root_path = TestLocalPath;
    auto cm = storage::CreateChunkManager(storage_config);
    auto fs = storage::InitArrowFileSystem(storage_config);
    storage::FieldDataMeta field{1, 2, 3, 101};
    field.field_schema.set_data_type(proto::schema::DataType::Int64);
    storage::IndexMeta index_meta{3, 101, 2000, 1};
    storage::FileManagerContext ctx(field, index_meta, cm, fs);

    for (int64_t cardinality : {4, 1024}) {
        test::DaxTestRegion region;
        std::vector<int64_t> values(4096);
        for (size_t i = 0; i < values.size(); ++i) values[i] = i % cardinality;
        BitmapIndex<int64_t> built(ctx);
        built.Build(values.size(), values.data());
        auto binary = built.Serialize({});
        {
            BitmapIndex<int64_t> loaded(ctx);
            loaded.SetMmapStorage(
                std::make_shared<storage::IndexMmapStorage>(region.allocator));
            loaded.SetCellSize({128, 4096});
            loaded.Load(binary,
                        {{MMAP_FILE_PATH,
                          "/proc/milvus-dax-fileless-bitmap-" +
                              std::to_string(getpid())}});
            int64_t key = 2;
            EXPECT_EQ(loaded.In(1, &key).count(), values.size() / cardinality);
            EXPECT_EQ(loaded.CellByteSize().file_bytes, 0);
            if (cardinality == 4)
                EXPECT_EQ(region.allocator->Usage().allocated, 0);
            else
                EXPECT_GT(region.allocator->Usage().allocated, 0);
        }
        EXPECT_EQ(region.allocator->Usage().allocated, 0);
    }
}

TEST(DaxScalarIndex, UnifiedSyncAndAsyncQueryAndFailureReclaim) {
    std::vector<std::string> values;
    for (int i = 0; i < 1024; ++i)
        values.push_back((i % 2 ? "beta-" : "alpha-") + std::to_string(i));
    for (bool async : {false, true}) {
        for (int kind = 0; kind < 5; ++kind) {
            SCOPED_TRACE(std::to_string(kind) + (async ? ":async" : ":sync"));
            storage::StorageConfig storage_config;
            storage_config.storage_type = "local";
            storage_config.root_path = TestLocalPath;
            auto cm = storage::CreateChunkManager(storage_config);
            auto fs = storage::InitArrowFileSystem(storage_config);
            storage::FieldDataMeta field{1, 2, 3, 101};
            field.field_schema.set_data_type(proto::schema::DataType::VarChar);
            storage::IndexMeta index_meta{3, 101, 2000 + kind, 1};
            storage::FileManagerContext ctx(field, index_meta, cm, fs);
            ctx.use_async_load = async;
            auto create = [&]() -> std::unique_ptr<ScalarIndex<std::string>> {
                switch (kind) {
                    case 0:
                        return std::make_unique<StringIndexSort>(ctx);
                    case 1:
                        return std::make_unique<StringIndexMarisa>(ctx);
                    case 2:
                        return std::make_unique<BitmapIndex<std::string>>(ctx);
                    case 3:
                        return std::make_unique<FMIndex>(ctx, FMIndexParams{});
                    default:
                        return std::make_unique<
                            InvertedIndexTantivy<std::string>>(7, ctx);
                }
            };
            auto built = create();
            if (kind < 3)
                built->Build(values.size(), values.data());
            else
                built->BuildWithRawDataForUT(values.size(), values.data());
            auto stats = built->UploadUnified({});
            Config config{{INDEX_FILES, stats->GetIndexFiles()},
                          {ENABLE_MMAP, true},
                          {MMAP_FILE_PATH,
                           "/proc/milvus-dax-fileless-unified-" +
                               std::to_string(getpid())}};
            test::DaxTestRegion region;
            {
                auto loaded = create();
                loaded->SetMmapStorage(
                    std::make_shared<storage::IndexMmapStorage>(
                        region.allocator));
                loaded->SetCellSize({1024 * 1024, 1024 * 1024});
                loaded->LoadUnified(config);
                ASSERT_GT(region.allocator->Usage().allocated, 0);
                const auto usage = loaded->CellByteSize();
                EXPECT_EQ(usage.file_bytes, 0);
                EXPECT_EQ(usage.dax_bytes, loaded->DaxByteSize());
                if (kind == 3)
                    EXPECT_EQ(usage.memory_bytes, loaded->ByteSize());
                loaded->SetCellMemorySize(usage.memory_bytes);
                EXPECT_EQ(loaded->CellByteSize().file_bytes, 0);
                EXPECT_EQ(loaded->Count(), values.size());
                if (kind == 3)
                    EXPECT_EQ(loaded
                                  ->PatternMatch(
                                      "alpha", proto::plan::OpType::PrefixMatch)
                                  .count(),
                              512);
                else
                    EXPECT_EQ(loaded->In(1, values.data()).count(), 1);
            }
            EXPECT_EQ(region.allocator->Usage().allocated, 0);
            test::DaxTestRegion small(4096);
            {
                auto failed = create();
                failed->SetMmapStorage(
                    std::make_shared<storage::IndexMmapStorage>(
                        small.allocator));
                try {
                    failed->LoadUnified(config);
                    FAIL() << "capacity failure expected";
                } catch (const SegcoreError& error) {
                    EXPECT_EQ(error.get_error_code(), InsufficientResource);
                }
            }
            EXPECT_EQ(small.allocator->Usage().allocated, 0);
            EXPECT_EQ(small.allocator->Usage().reserved, 0);
        }
    }
}
}  // namespace
}  // namespace milvus::index
