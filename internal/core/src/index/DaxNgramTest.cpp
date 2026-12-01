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
#include <unistd.h>

#include "common/FieldData.h"
#include "index/IndexResourceUsage.h"
#include "index/NgramInvertedIndex.h"
#include "storage/Util.h"
#include "test_utils/Constants.h"
#include "test_utils/DaxTestUtils.h"

namespace milvus::index {
namespace {
class InspectNgram : public NgramInvertedIndex {
 public:
    using NgramInvertedIndex::NgramInvertedIndex;

    const std::string&
    CachePath() const {
        return path_;
    }
};

class DaxNgramLegacy : public ::testing::Test {
 protected:
    void
    SetUp() override {
        storage::StorageConfig config;
        config.storage_type = "local";
        config.root_path = TestLocalPath;
        storage::FieldDataMeta field{1, 2, 3, 101};
        field.field_schema.set_data_type(proto::schema::VarChar);
        field.field_schema.set_nullable(true);
        context_ = std::make_unique<storage::FileManagerContext>(
            field,
            storage::IndexMeta{3, 101, int64_t(getpid()) * 100 + 37, 1},
            storage::CreateChunkManager(config),
            storage::InitArrowFileSystem(config));

        std::vector<std::string> values;
        std::vector<uint8_t> validity(kRows / 8, 0);
        for (size_t i = 0; i < kRows; ++i) {
            values.push_back((i % 2 == 0 ? "alpha-" : "beta-") +
                             std::to_string(i));
            if (i % 7 != 0)
                validity[i / 8] |= uint8_t(1 << (i % 8));
        }
        auto data =
            storage::CreateFieldData(DataType::VARCHAR, DataType::NONE, true);
        data->FillFieldData(values.data(), validity.data(), kRows, 0);
        {
            NgramInvertedIndex built(*context_, NgramParams{false, 2, 4});
            built.BuildWithFieldData({data});
            files_ = built.Upload({})->GetIndexFiles();
        }
        context_->set_for_loading_index(true);
    }

    Config
    LoadConfig(bool mmap = true) const {
        return {{INDEX_FILES, files_},
                {INDEX_TYPE, NGRAM_INDEX_TYPE},
                {SCALAR_INDEX_ENGINE_VERSION, "2"},
                {ENABLE_MMAP, mmap}};
    }

    void
    CheckQuery(InspectNgram& loaded) {
        ASSERT_EQ(loaded.Count(), kRows);
        const auto nulls = loaded.IsNull();
        TargetBitmap matches(kRows, true);
        loaded.ExecutePhase1("%alpha%", proto::plan::Match, matches);
        for (size_t i = 0; i < kRows; ++i) {
            EXPECT_EQ(nulls[i], i % 7 == 0) << i;
            EXPECT_EQ(matches[i], i % 7 != 0 && i % 2 == 0) << i;
        }
    }

    static constexpr size_t kRows = 64;
    std::unique_ptr<storage::FileManagerContext> context_;
    std::vector<std::string> files_;
};

TEST_F(DaxNgramLegacy, DirectDaxLoadAndExistingFileAndHostPlacement) {
    for (bool dax : {false, true}) {
        for (bool mmap : {false, true}) {
            SCOPED_TRACE("dax=" + std::to_string(dax) +
                         ", mmap=" + std::to_string(mmap));
            test::DaxTestRegion region;
            {
                auto storage = std::make_shared<storage::IndexMmapStorage>(
                    dax ? region.allocator : nullptr);
                InspectNgram loaded(*context_, NgramParams{true, 2, 4});
                loaded.SetMmapStorage(storage);
                const auto usage = ClassifyIndexLoadResource(
                    LoadResourceRequest{
                        2048, 8192, 1024, mmap ? 4096UL : 0UL, false},
                    dax,
                    mmap);
                loaded.SetLoadResourceUsage(usage.resident,
                                            usage.file_bytes_if_retained);
                loaded.Load(milvus::tracer::TraceContext{}, LoadConfig(mmap));
                CheckQuery(loaded);
                EXPECT_EQ(std::filesystem::exists(loaded.CachePath()),
                          mmap && !dax);
                EXPECT_EQ(storage->FilelessLoad(), dax && mmap);
                EXPECT_EQ(loaded.CellByteSize().file_bytes,
                          mmap && !dax ? 4096 : 0);
                EXPECT_EQ(loaded.CellByteSize().dax_bytes, storage->DaxBytes());
                if (dax && mmap) {
                    EXPECT_GT(storage->DaxBytes(), 0);
                    auto metadata =
                        storage->GetPayload(loaded.CachePath() + "meta.json");
                    EXPECT_TRUE(region.Contains(metadata.data()));
                } else {
                    EXPECT_EQ(region.allocator->Usage().allocated, 0);
                }
            }
            EXPECT_EQ(region.allocator->Usage().allocated, 0);
            EXPECT_EQ(region.allocator->Usage().reserved, 0);
        }
    }
}

TEST_F(DaxNgramLegacy, PartialCapacityFailureReclaimsWithoutFileFallback) {
    test::DaxTestRegion small(8192);
    {
        InspectNgram failed(*context_, NgramParams{true, 2, 4});
        failed.SetMmapStorage(
            std::make_shared<storage::IndexMmapStorage>(small.allocator));
        try {
            failed.Load(milvus::tracer::TraceContext{}, LoadConfig());
            FAIL() << "Tantivy payloads must exceed two allocation pages";
        } catch (const SegcoreError& error) {
            EXPECT_EQ(error.get_error_code(), InsufficientResource);
            EXPECT_GT(small.allocator->Usage().allocated, 0);
        }
        EXPECT_FALSE(std::filesystem::exists(failed.CachePath()));
    }
    EXPECT_EQ(small.allocator->Usage().allocated, 0);
    EXPECT_EQ(small.allocator->Usage().reserved, 0);

    test::DaxTestRegion region;
    {
        InspectNgram retried(*context_, NgramParams{true, 2, 4});
        retried.SetMmapStorage(
            std::make_shared<storage::IndexMmapStorage>(region.allocator));
        retried.Load(milvus::tracer::TraceContext{}, LoadConfig());
        CheckQuery(retried);
        EXPECT_FALSE(std::filesystem::exists(retried.CachePath()));
    }
    EXPECT_EQ(region.allocator->Usage().allocated, 0);
    EXPECT_EQ(region.allocator->Usage().reserved, 0);
}
}  // namespace
}  // namespace milvus::index
