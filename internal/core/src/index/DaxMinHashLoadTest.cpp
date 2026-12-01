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
#include <folly/ScopeGuard.h>
#include <filesystem>
#include <random>
#include <set>

#include "index/VectorDiskIndex.h"
#include "index/IndexResourceUsage.h"
#include "index/MinHashIndexUtils.h"
#include "index/VectorIndexValidDataUtils.h"
#include "storage/DiskFileManagerImpl.h"
#include "segcore/storagev1translator/SealedIndexTranslator.h"
#include "storage/MmapResourceUsage.h"
#include "storage/MmapManager.h"
#include "test_utils/DaxTestUtils.h"
#include "test_utils/storage_test_utils.h"

namespace milvus::index {
namespace {
using MinHash = VectorDiskAnnIndex<knowhere::bin1>;

std::set<std::string>
LocalFiles() {
    std::set<std::string> result;
    for (const auto& entry :
         std::filesystem::recursive_directory_iterator(TestLocalPath))
        if (entry.is_regular_file())
            result.insert(entry.path().string());
    return result;
}

struct MinHashFixture {
    static constexpr uint32_t count = 128, hashes = 64, dim = hashes * 32;
    int version;
    storage::FileManagerContext context;
    Config config;
    std::vector<uint32_t> rows;
    std::vector<std::string> files;

    MinHashFixture(bool raw,
                   bool nullable = false,
                   bool all_null = false,
                   int version = 10)
        : version(version) {
        static int64_t next_id = 97300;
        auto storage_config = get_default_local_storage_config();
        context = storage::FileManagerContext(
            storage::FieldDataMeta{1, 2, 3, 100},
            storage::IndexMeta{3, 100, next_id++, 1},
            storage::CreateChunkManager(storage_config),
            storage::InitArrowFileSystem(storage_config));
        config = {{"index_type", "MINHASH_LSH"},
                  {"metric_type", "MHJACCARD"},
                  {"dim", dim},
                  {"mh_lsh_band", 8},
                  {"mh_element_bit_width", 32},
                  {"with_raw_data", raw},
                  {"mh_lsh_aligned_block_size", 4096}};
        rows.resize(count * hashes);
        std::mt19937 random(91);
        for (auto& value : rows) value = random();
        auto dataset =
            knowhere::GenDataSet(all_null ? 0 : count, dim, rows.data());
        std::unique_ptr<bool[]> valid;
        if (nullable || all_null) {
            valid = std::make_unique<bool[]>(count * 2);
            for (size_t i = 0; i < count * 2; ++i)
                valid[i] = !all_null && i % 2;
            dataset->SetIdMapData(
                knowhere::IdMapData::FromValidData(valid.get(), count * 2));
        }
        {
            MinHash built(
                DataType::NONE, "MINHASH_LSH", "MHJACCARD", version, context);
            built.BuildWithDataset(dataset, config);
            files = built.Upload(config)->GetIndexFiles();
        }
        config["index_files"] = files;
        context.set_for_loading_index(true);
    }

    void
    Check(MinHash& loaded, bool raw, bool nullable) {
        SearchInfo search;
        search.topk_ = 1;
        search.metric_type_ = "MHJACCARD";
        search.search_params_ = {{"mh_search_with_jaccard", raw},
                                 {"refine_k", 1}};
        auto queries = knowhere::GenDataSet(2, dim, rows.data());
        SearchResult result;
        loaded.Query(queries, search, nullptr, nullptr, result);
        ASSERT_EQ(result.seg_offsets_.size(), 2);
        EXPECT_EQ(result.seg_offsets_[0], nullable ? 1 : 0);
        EXPECT_EQ(result.seg_offsets_[1], nullable ? 3 : 1);
        EXPECT_FLOAT_EQ(result.distances_[0], 1.0f);
        EXPECT_FLOAT_EQ(result.distances_[1], 1.0f);
        EXPECT_EQ(loaded.HasRawData(), raw);
        // Knowhere raw-vector retrieval does not translate nullable row IDs.
        if (raw && !nullable) {
            int64_t ids[] = {0, 1};
            auto data = knowhere::GenIdsDataSet(2, ids);
            const auto actual = loaded.GetVector(data);
            ASSERT_EQ(actual.size(), 2 * hashes * sizeof(uint32_t));
            EXPECT_EQ(memcmp(actual.data(), rows.data(), actual.size()), 0);
        }
    }
};

TEST(DaxMinHashLoad, PlacementMatrixAndStoredHeader) {
    const auto old_slice = FILE_SLICE_SIZE.load();
    auto restore_slice =
        folly::makeGuard([&] { FILE_SLICE_SIZE.store(old_slice); });
    for (const int version : {8, 10}) {
        for (const int64_t slice : {int64_t{32}, int64_t{1024 * 1024}}) {
            FILE_SLICE_SIZE.store(slice);
            for (bool raw : {false, true})
                for (bool nullable : {false, true}) {
                    MinHashFixture fixture(raw, nullable, false, version);
                    for (bool in_memory : {false, true})
                        for (bool dax : {false, true}) {
                            SCOPED_TRACE(testing::Message()
                                         << slice << " raw=" << raw
                                         << " nullable=" << nullable << " host="
                                         << in_memory << " dax=" << dax);
                            test::DaxTestRegion region;
                            auto allocator = storage::MmapManager::GetInstance()
                                                 .GetDaxAllocator();
                            if (!allocator)
                                allocator = region.allocator;
                            const auto before = allocator->Usage().allocated;
                            const auto files_before = LocalFiles();
                            {
                                MinHash loaded(DataType::NONE,
                                               "MINHASH_LSH",
                                               "MHJACCARD",
                                               fixture.version,
                                               fixture.context);
                                auto mapping =
                                    dax ? std::make_shared<
                                              storage::IndexMmapStorage>(
                                              allocator)
                                        : std::make_shared<
                                              storage::IndexMmapStorage>();
                                if (!dax && mapping->IsDax())
                                    continue;
                                loaded.SetMmapStorage(mapping);
                                auto config = fixture.config;
                                config["mh_lsh_code_in_mem"] =
                                    in_memory ? "true" : "false";
                                config["with_raw_data"] = !raw;
                                config[ENABLE_MMAP] = false;
                                const auto usage = ClassifyIndexLoadResource(
                                    LoadResourceRequest{2048, 1024, 1024, 1024, false},
                                    dax,
                                    MinHashUsesMmap(config));
                                loaded.SetLoadResourceUsage(
                                    usage.resident, usage.file_bytes_if_retained);
                                loaded.Load(milvus::tracer::TraceContext{},
                                            config);
                                fixture.Check(loaded, raw, nullable);
                                const bool mapped = !in_memory || raw;
                                EXPECT_EQ(loaded.DaxByteSize() > 0,
                                          dax && mapped);
                                EXPECT_EQ(mapping->FilelessLoad(),
                                          dax && mapped);
                                EXPECT_EQ(loaded.CellByteSize().file_bytes,
                                          dax && mapped ? 0 : 1024);
                                EXPECT_EQ(loaded.CellByteSize().dax_bytes,
                                          loaded.DaxByteSize());
                                if (dax && mapped) {
                                    EXPECT_EQ(LocalFiles(), files_before);
                                    EXPECT_EQ(loaded.CellByteSize().file_bytes,
                                              0);
                                } else {
                                    EXPECT_GT(LocalFiles().size(),
                                              files_before.size());
                                }
                            }
                            EXPECT_EQ(allocator->Usage().allocated, before);
                            EXPECT_EQ(allocator->Usage().reserved, 0);
                            EXPECT_EQ(LocalFiles(), files_before);
                        }
                }
        }
    }
}

TEST(DaxMinHashLoad, FilePayloadAndDaxIdMapsKeepSeparateCosts) {
    MinHashFixture fixture(false, true);
    auto config = fixture.config;
    config["mh_lsh_code_in_mem"] = true;
    config[ENABLE_MMAP_I2O_MAP] = true;
    config[ENABLE_MMAP_O2I_MAP] = true;
    test::DaxTestRegion region;
    const auto before = LocalFiles();
    {
        MinHash loaded(DataType::NONE, "MINHASH_LSH", "MHJACCARD",
                       fixture.version, fixture.context);
        auto mapping =
            std::make_shared<storage::IndexMmapStorage>(region.allocator);
        loaded.SetMmapStorage(mapping);
        const auto ids = IdMapMmapDiskCost(config, MinHashFixture::count * 2);
        const auto usage = ClassifyIndexLoadResource(
            LoadResourceRequest{4096, 4096 + ids, 2048, 4096 + ids, false},
            true, false, ids);
        loaded.SetLoadResourceUsage(usage.resident, usage.file_bytes_if_retained);
        loaded.Load(milvus::tracer::TraceContext{}, config);
        fixture.Check(loaded, false, true);
        EXPECT_FALSE(mapping->FilelessLoad());
        EXPECT_GT(LocalFiles().size(), before.size());
        EXPECT_EQ(loaded.CellByteSize().file_bytes, 4096);
        EXPECT_GT(loaded.CellByteSize().dax_bytes, 0);
        EXPECT_EQ(loaded.CellByteSize().dax_bytes, loaded.DaxByteSize());
    }
    EXPECT_EQ(LocalFiles(), before);
    EXPECT_EQ(region.allocator->Usage().allocated, 0);
    EXPECT_EQ(region.allocator->Usage().reserved, 0);
}

TEST(DaxMinHashLoad, AllNullMetadataStaysOnHost) {
    MinHashFixture fixture(false, true, true);
    fixture.config["mh_lsh_code_in_mem"] = false;
    test::DaxTestRegion region;
    const auto files_before = LocalFiles();
    {
        MinHash loaded(DataType::NONE,
                       "MINHASH_LSH",
                       "MHJACCARD",
                       fixture.version,
                       fixture.context);
        loaded.SetMmapStorage(
            std::make_shared<storage::IndexMmapStorage>(region.allocator));
        const auto usage = ClassifyIndexLoadResource(
            LoadResourceRequest{1024, 1024, 0, 1024, false}, true, true);
        loaded.SetLoadResourceUsage(usage.resident, usage.file_bytes_if_retained);
        loaded.Load(milvus::tracer::TraceContext{}, fixture.config);
        EXPECT_EQ(loaded.GetIdMap().InCount(), 0);
        EXPECT_EQ(loaded.GetIdMap().ValidBitmap().size(), 256);
        EXPECT_EQ(LocalFiles(), files_before);
        EXPECT_EQ(loaded.DaxByteSize(), 0);
        EXPECT_EQ(loaded.CellByteSize().file_bytes, 0);
        EXPECT_EQ(loaded.CellByteSize(), cachinglayer::ResourceUsage{});
        EXPECT_TRUE(loaded.HasCellByteSize());
    }
    EXPECT_EQ(region.allocator->Usage().allocated, 0);
}

TEST(DaxMinHashLoad, CapacityFailureNoFileFallbackAndRetry) {
    MinHashFixture fixture(true, true);
    const auto files_before = LocalFiles();
    test::DaxTestRegion limited(4096);
    {
        MinHash failed(DataType::NONE,
                       "MINHASH_LSH",
                       "MHJACCARD",
                       fixture.version,
                       fixture.context);
        failed.SetMmapStorage(
            std::make_shared<storage::IndexMmapStorage>(limited.allocator));
        try {
            failed.Load(milvus::tracer::TraceContext{}, fixture.config);
            FAIL() << "expected capacity failure";
        } catch (const SegcoreError& error) {
            EXPECT_EQ(error.get_error_code(), InsufficientResource);
        }
        EXPECT_EQ(LocalFiles(), files_before);
    }
    EXPECT_EQ(limited.allocator->Usage().allocated, 0);
    EXPECT_EQ(limited.allocator->Usage().reserved, 0);
    test::DaxTestRegion enough;
    {
        MinHash retry(DataType::NONE,
                      "MINHASH_LSH",
                      "MHJACCARD",
                      fixture.version,
                      fixture.context);
        retry.SetMmapStorage(
            std::make_shared<storage::IndexMmapStorage>(enough.allocator));
        retry.Load(milvus::tracer::TraceContext{}, fixture.config);
        fixture.Check(retry, true, true);
    }
    EXPECT_EQ(enough.allocator->Usage().allocated, 0);
}

TEST(DaxMinHashLoad, MissingPayloadDoesNotUseLocalCache) {
    MinHashFixture fixture(true);
    auto config = fixture.config;
    config["index_files"] = std::vector<std::string>{};
    test::DaxTestRegion region;
    {
        MinHash loaded(DataType::NONE,
                       "MINHASH_LSH",
                       "MHJACCARD",
                       fixture.version,
                       fixture.context);
        loaded.SetMmapStorage(
            std::make_shared<storage::IndexMmapStorage>(region.allocator));
        try {
            loaded.Load(milvus::tracer::TraceContext{}, config);
            FAIL() << "expected missing payload error";
        } catch (const SegcoreError& error) {
            EXPECT_EQ(error.get_error_code(), DataFormatBroken);
        }
    }
    EXPECT_EQ(region.allocator->Usage().allocated, 0);
    EXPECT_EQ(region.allocator->Usage().reserved, 0);
}

TEST(DaxMinHashLoad, RejectsTruncatedHeaderAndBrokenSliceSequence) {
    MinHashFixture fixture(true);
    auto files = fixture.files;
    ASSERT_EQ(files.size(), 1);
    const uint8_t short_header[] = {0, 1, 2};
    storage::PutIndexData(fixture.context.chunkManagerPtr.get(),
                          {short_header},
                          {sizeof(short_header)},
                          files,
                          fixture.context.fieldDataMeta,
                          fixture.context.indexMeta,
                          nullptr);
    for (int kind = 0; kind < 4; ++kind) {
        auto inputs = files;
        if (kind == 1)
            inputs.push_back(files[0]);
        if (kind == 2)
            inputs[0] = files[0].substr(0, files[0].size() - 1) + "1";
        if (kind == 3)
            inputs[0] = files[0].substr(0, files[0].size() - 1) + "bad";
        auto config = fixture.config;
        config["index_files"] = inputs;
        test::DaxTestRegion region;
        const auto files_before = LocalFiles();
        {
            MinHash loaded(DataType::NONE,
                           "MINHASH_LSH",
                           "MHJACCARD",
                           fixture.version,
                           fixture.context);
            loaded.SetMmapStorage(
                std::make_shared<storage::IndexMmapStorage>(region.allocator));
            try {
                loaded.Load(milvus::tracer::TraceContext{}, config);
                FAIL() << "accepted corrupt index: " << kind;
            } catch (const SegcoreError& error) {
                EXPECT_EQ(error.get_error_code(), DataFormatBroken);
            }
        }
        EXPECT_EQ(region.allocator->Usage().allocated, 0);
        EXPECT_EQ(region.allocator->Usage().reserved, 0);
        EXPECT_EQ(LocalFiles(), files_before);
    }
}

TEST(DaxMinHashLoad, SidecarFailureReclaimsAlreadyLoadedPayload) {
    MinHashFixture fixture(true, true);
    storage::DiskFileManagerImpl manager(fixture.context);
    auto payload = manager.ReadIndexFileToMemory(
        fixture.files, "minhash_lsh_index", proto::common::LoadPriority::HIGH);
    ASSERT_TRUE(payload);
    const auto aligned = (payload->size() + 4095) / 4096 * 4096;
    test::DaxTestRegion region(aligned + 4096);
    const auto files_before = LocalFiles();
    {
        MinHash loaded(DataType::NONE,
                       "MINHASH_LSH",
                       "MHJACCARD",
                       fixture.version,
                       fixture.context);
        loaded.SetMmapStorage(
            std::make_shared<storage::IndexMmapStorage>(region.allocator));
        auto config = fixture.config;
        config[ENABLE_MMAP_I2O_MAP] = true;
        config[ENABLE_MMAP_O2I_MAP] = true;
        try {
            loaded.Load(milvus::tracer::TraceContext{}, config);
            FAIL() << "expected sidecar capacity failure";
        } catch (const SegcoreError& error) {
            EXPECT_EQ(error.get_error_code(), InsufficientResource);
        }
    }
    EXPECT_EQ(region.allocator->Usage().allocated, 0);
    EXPECT_EQ(region.allocator->Usage().reserved, 0);
    EXPECT_EQ(LocalFiles(), files_before);
}

TEST(DaxMinHashLoad, CacheEstimatesRespectInternalPlacement) {
    for (bool host : {false, true})
        for (bool raw : {false, true}) {
            MinHashFixture fixture(raw);
            segcore::LoadIndexInfo info{};
            info.field_type = DataType::VECTOR_BINARY;
            info.element_type = DataType::NONE;
            info.enable_mmap = false;
            info.index_engine_version = 8;
            info.index_size = 1048576;
            info.num_rows = MinHashFixture::count;
            info.dim = MinHashFixture::dim;
            info.index_params = {
                {"index_type", "MINHASH_LSH"},
                {"metric_type", "MHJACCARD"},
                {"mh_lsh_code_in_mem", host ? "true" : "false"},
                {"with_raw_data", raw ? "true" : "false"}};
            CreateIndexInfo create{};
            create.index_type = "MINHASH_LSH";
            create.field_type = info.field_type;
            create.index_engine_version = 8;
            segcore::storagev1translator::SealedIndexTranslator translator(
                create,
                &info,
                milvus::tracer::TraceContext{},
                fixture.context,
                Config(info.index_params));
            auto [final, overhead] = translator.estimated_byte_size_of_cell(0);
            const bool dax = storage::UsesDaxMmap() && (!host || raw);
            EXPECT_EQ(final.dax_bytes > 0, dax);
            EXPECT_EQ(overhead.dax_bytes > 0, dax);
            EXPECT_EQ(final.file_bytes == 0, dax);
            EXPECT_EQ(overhead.file_bytes == 0, dax);
            if (host)
                EXPECT_GT(final.memory_bytes, 0);
        }
}
}  // namespace
}  // namespace milvus::index
