// Licensed to the LF AI & Data foundation under one
// or more contributor license agreements. See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership. The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <gtest/gtest.h>
#include <filesystem>
#include <numeric>

#include "common/Geometry.h"
#include "common/GeometryCache.h"
#include "index/IndexResourceUsage.h"
#include "index/RTreeIndex.h"
#include "index/ScalarIndexSort.h"
#include "segcore/storagev1translator/SealedIndexTranslator.h"
#include "storage/MmapResourceUsage.h"
#include "test_utils/DaxTestUtils.h"
#include "test_utils/storage_test_utils.h"

namespace milvus::index {
namespace {
using namespace cachinglayer;
using namespace std::chrono_literals;

TEST(DaxIndexResourceUsage, EstimatesSeparateFilePayloadAndMappedSidecars) {
    const LoadResourceRequest request{256, 768, 128, 512, false};
    auto file = ClassifyIndexLoadResource(request, false, true, 128);
    EXPECT_EQ(file.resident, (ResourceUsage{128, 512, 0}));
    EXPECT_EQ(file.overhead, (ResourceUsage{128, 1024, 0}));
    auto mapped = ClassifyIndexLoadResource(request, true, true, 128);
    EXPECT_EQ(mapped.resident, (ResourceUsage{128, 0, 512}));
    EXPECT_EQ(mapped.overhead, (ResourceUsage{128, 0, 1024}));
    EXPECT_EQ(mapped.file_bytes_if_retained, 384);
    auto mixed = ClassifyIndexLoadResource(request, true, false, 128);
    EXPECT_EQ(mixed.resident, (ResourceUsage{128, 384, 128}));
    EXPECT_EQ(mixed.overhead, (ResourceUsage{128, 896, 128}));
    EXPECT_EQ(mixed.file_bytes_if_retained, 384);
    auto disabled = ClassifyIndexLoadResource(request, true, false);
    EXPECT_EQ(disabled.resident, file.resident);
    EXPECT_EQ(disabled.overhead, file.overhead);
}

TEST(DaxIndexResourceUsage, RTreeRetainsFileChargeWithGlobalMmap) {
    const auto storage_config = get_default_local_storage_config();
    auto field = storage::FieldDataMeta{1, 1, 1, 100};
    field.field_schema.set_data_type(proto::schema::DataType::Geometry);
    storage::FileManagerContext context(
        field,
        storage::IndexMeta{1, 100, 97391, 1},
        storage::CreateChunkManager(storage_config),
        storage::InitArrowFileSystem(storage_config));
    std::vector<std::string> files;
    int64_t bytes;
    {
        RTreeIndex<std::string> built(context);
        const auto point = Geometry(GetThreadLocalGEOSContext(), "POINT (1 1)")
                               .to_wkb_string();
        built.BuildWithStrings({point, point});
        auto stats = built.UploadUnified({});
        files = stats->GetIndexFiles();
        bytes = stats->GetSerializedSize();
    }
    ASSERT_GT(bytes, 0);
    context.set_for_loading_index(true);
    for (bool async : {false, true}) {
        SCOPED_TRACE(async);
        context.use_async_load = async;
        for (bool enable_mmap : {false, true}) {
            SCOPED_TRACE(enable_mmap);
            segcore::LoadIndexInfo info{};
            info.field_type = DataType::GEOMETRY;
            info.element_type = DataType::NONE;
            info.enable_mmap = enable_mmap;
            info.index_engine_version = 8;
            info.index_size = bytes;
            info.num_rows = 2;
            info.mmap_dir_path = TestMmapPath;
            info.index_params = {{"index_type", RTREE_INDEX_TYPE},
                                 {SCALAR_INDEX_ENGINE_VERSION, "3"}};
            info.index_files = files;
            CreateIndexInfo create{};
            create.index_type = RTREE_INDEX_TYPE;
            create.field_type = info.field_type;
            create.index_engine_version = info.index_engine_version;
            Config config{{"index_type", RTREE_INDEX_TYPE},
                          {SCALAR_INDEX_ENGINE_VERSION, "3"},
                          {INDEX_FILES, files}};
            segcore::storagev1translator::SealedIndexTranslator translator(
                create, &info, {}, context, config);
            EXPECT_EQ(translator.meta()->storage_type, StorageType::MEMORY);
            const auto [resident, overhead] =
                translator.estimated_byte_size_of_cell(0);
            EXPECT_EQ(resident.file_bytes, bytes);
            EXPECT_EQ(resident.dax_bytes, 0);
            EXPECT_GT(overhead.file_bytes, 0);
            EXPECT_EQ(overhead.dax_bytes, 0);
            auto cells = translator.get_cells(nullptr, {0});
            ASSERT_EQ(cells.size(), 1);
            auto& index = *cells[0].second;
            EXPECT_FALSE(index.IsMmapSupported());
            EXPECT_EQ(index.Count(), 2);
            EXPECT_EQ(index.DaxByteSize(), 0);
            EXPECT_EQ(index.CellByteSize().file_bytes, bytes);
            size_t local_bytes = 0;
            for (const auto& entry :
                 std::filesystem::recursive_directory_iterator(TestLocalPath)) {
                if (entry.is_regular_file() &&
                    entry.path().extension() == ".bgi")
                    local_bytes += entry.file_size();
            }
            EXPECT_GT(local_bytes, 0);
        }
    }
}

TEST(DaxIndexResourceUsage, NgramRetainsInvertedMmapEligibility) {
    segcore::LoadIndexInfo info{};
    info.field_type = DataType::VARCHAR;
    info.element_type = DataType::NONE;
    info.enable_mmap = true;
    info.index_size = 1024;
    info.num_rows = 10;
    info.index_params = {{INDEX_TYPE, NGRAM_INDEX_TYPE}};
    CreateIndexInfo create{};
    create.index_type = NGRAM_INDEX_TYPE;
    create.field_type = info.field_type;
    segcore::storagev1translator::SealedIndexTranslator translator(
        create, &info, {}, {}, Config(info.index_params));
    EXPECT_EQ(translator.meta()->storage_type, storage::MmapStorageType());
    const auto [resident, overhead] = translator.estimated_byte_size_of_cell(0);
    EXPECT_EQ(resident.file_bytes, storage::UsesDaxMmap() ? 0 : 1024);
    EXPECT_EQ(resident.dax_bytes, storage::UsesDaxMmap() ? 1024 : 0);
}

TEST(DaxIndexResourceUsage, DetachedOwnersDoNotImplyFilelessStorage) {
    test::DaxTestRegion region;
    auto storage =
        std::make_shared<storage::IndexMmapStorage>(region.allocator);
    ScalarIndexSort<int64_t> index;
    index.SetMmapStorage(storage);
    index.SetCellSize({16, 256});
    auto memory = storage->Allocate(123);
    auto pin = memory;
    ASSERT_FALSE(storage->FilelessLoad());
    EXPECT_EQ(index.CellByteSize(), (ResourceUsage{16, 256, 123}));
    memory = {};
    EXPECT_EQ(index.CellByteSize(), (ResourceUsage{16, 256, 123}));
    pin = {};
    EXPECT_EQ(index.CellByteSize(), (ResourceUsage{16, 256, 0}));
    EXPECT_EQ(region.allocator->Usage().allocated, 0);
}

enum class LoadFault { None, Capacity, Read, Cancel };

struct ZeroSizedCell {
    bool known;
    ResourceUsage
    CellByteSize() const {
        return {};
    }
    bool
    HasCellByteSize() const {
        return known;
    }
};

class ZeroSizeTranslator : public Translator<ZeroSizedCell> {
 public:
    explicit ZeroSizeTranslator(bool known)
        : known_(known),
          meta_(StorageType::MIXED,
                CellIdMappingMode::ALWAYS_ZERO,
                CellDataType::SCALAR_INDEX,
                CacheWarmupPolicy_Disable,
                true) {
    }
    size_t
    num_cells() const override {
        return 1;
    }
    cid_t
    cell_id_of(cachinglayer::uid_t) const override {
        return 0;
    }
    int64_t
    cells_storage_bytes(const std::vector<cid_t>&) const override {
        return 0;
    }
    const std::string&
    key() const override {
        return key_;
    }
    Meta*
    meta() override {
        return &meta_;
    }
    std::pair<ResourceUsage, ResourceUsage>
    estimated_byte_size_of_cell(cid_t) const override {
        return {{128, 0}, {0, 0}};
    }
    std::vector<std::pair<cid_t, std::unique_ptr<ZeroSizedCell>>>
    get_cells(OpContext*, const std::vector<cid_t>&) override {
        std::vector<std::pair<cid_t, std::unique_ptr<ZeroSizedCell>>> result;
        result.emplace_back(0, std::make_unique<ZeroSizedCell>(known_));
        return result;
    }

 private:
    bool known_;
    Meta meta_;
    std::string key_ = "zero-index-usage";
};

TEST(DaxIndexResourceUsage,
     ExplicitZeroAndUnknownSizeUseDifferentCacheCharges) {
    for (bool known : {false, true}) {
        SCOPED_TRACE(known);
        EvictionConfig config;
        config.overloaded_memory_threshold_percentage = 1.0;
        config.background_eviction_enabled = false;
        cachinglayer::internal::DList list(
            true, {1024, 0}, {512, 0}, {768, 0}, config);
        auto slot = std::make_shared<CacheSlot<ZeroSizedCell>>(
            std::make_unique<ZeroSizeTranslator>(known),
            &list,
            true,
            true,
            true,
            0ms,
            0ms);
        auto pin = SemiInlineGet(slot->PinCells(nullptr, {0}));
        const auto full_budget = SemiInlineGet(
            list.ReserveLoadingResourceWithTimeout({1024, 0}, 0ms));
        EXPECT_EQ(full_budget, known);
        if (full_budget)
            list.ReleaseLoadingResource({1024, 0});
        pin.reset();
        slot.reset();
        const auto refunded = SemiInlineGet(
            list.ReserveLoadingResourceWithTimeout({1024, 0}, 0ms));
        EXPECT_TRUE(refunded);
        if (refunded)
            list.ReleaseLoadingResource({1024, 0});
    }
}

struct LoadState {
    LoadFault fault = LoadFault::None;
    folly::CancellationSource cancellation;
    size_t attempts = 0;
};

class AccountingTranslator : public Translator<IndexBase> {
 public:
    AccountingTranslator(std::shared_ptr<storage::DaxRegionManager> allocator,
                         std::shared_ptr<LoadState> state)
        : allocator_(std::move(allocator)),
          state_(std::move(state)),
          meta_(StorageType::MIXED,
                CellIdMappingMode::ALWAYS_ZERO,
                CellDataType::SCALAR_INDEX,
                CacheWarmupPolicy_Disable,
                true) {
        std::vector<int64_t> values(256);
        std::iota(values.begin(), values.end(), 0);
        ScalarIndexSort<int64_t> built;
        built.Build(values.size(), values.data());
        binary_ = built.Serialize({});
    }
    size_t
    num_cells() const override {
        return 1;
    }
    cid_t
    cell_id_of(cachinglayer::uid_t) const override {
        return 0;
    }
    int64_t
    cells_storage_bytes(const std::vector<cid_t>&) const override {
        return 0;
    }
    const std::string&
    key() const override {
        return key_;
    }
    Meta*
    meta() override {
        return &meta_;
    }
    std::pair<ResourceUsage, ResourceUsage>
    estimated_byte_size_of_cell(cid_t) const override {
        const auto usage = Estimate();
        return {usage.resident, usage.overhead};
    }
    std::vector<std::pair<cid_t, std::unique_ptr<IndexBase>>>
    get_cells(OpContext*, const std::vector<cid_t>&) override {
        ++state_->attempts;
        auto index = std::make_unique<ScalarIndexSort<int64_t>>();
        index->SetMmapStorage(
            std::make_shared<storage::IndexMmapStorage>(allocator_));
        const auto usage = Estimate();
        index->SetLoadResourceUsage(usage.resident,
                                    usage.file_bytes_if_retained);
        index->Load(binary_, Config{{ENABLE_MMAP, true}});
        EXPECT_GT(index->DaxByteSize(), 0);
        const auto fault = std::exchange(state_->fault, LoadFault::None);
        if (fault == LoadFault::Read)
            ThrowInfo(FileReadFailed,
                      "injected read failure before cache publication");
        if (fault == LoadFault::Cancel)
            state_->cancellation.requestCancellation();
        std::vector<std::pair<cid_t, std::unique_ptr<IndexBase>>> result;
        result.emplace_back(0, std::move(index));
        return result;
    }

 private:
    static IndexLoadResourceUsage
    Estimate() {
        return ClassifyIndexLoadResource(
            LoadResourceRequest{256, 8192, 128, 8192, false}, true, true);
    }
    std::shared_ptr<storage::DaxRegionManager> allocator_;
    std::shared_ptr<LoadState> state_;
    BinarySet binary_;
    Meta meta_;
    std::string key_ = "dax-index-accounting";
};

void
CheckCacheFailureAndRetry(LoadFault fault) {
    test::DaxTestRegion region(65536);
    auto state = std::make_shared<LoadState>();
    state->fault = fault;
    EvictionConfig config;
    config.overloaded_memory_threshold_percentage = 1.0;
    config.background_eviction_enabled = false;
    cachinglayer::internal::DList list(
        true, {1024, 0}, {512, 0}, {768, 0}, config);
    auto slot = std::make_shared<CacheSlot<IndexBase>>(
        std::make_unique<AccountingTranslator>(region.allocator, state),
        &list,
        true,
        true,
        true,
        0ms,
        0ms);
    auto survivor = region.allocator->Allocate(
        fault == LoadFault::Capacity ? region.size : 4096);
    survivor.data()[0] = 0x5a;
    const auto before = region.allocator->Usage().allocated;
    OpContext ctx(state->cancellation.getToken());
    try {
        SemiInlineGet(slot->PinCells(&ctx, {0}));
        FAIL() << "expected load failure";
    } catch (const SegcoreError& error) {
        const auto expected = fault == LoadFault::Capacity
                                  ? InsufficientResource
                              : fault == LoadFault::Cancel ? FollyCancel
                                                           : FileReadFailed;
        EXPECT_EQ(error.get_error_code(), expected);
    }
    EXPECT_EQ(state->attempts, 1);
    EXPECT_EQ(region.allocator->Usage().allocated, before);
    EXPECT_EQ(region.allocator->Usage().reserved, 0);
    EXPECT_EQ(survivor.data()[0], 0x5a);
    const auto refunded =
        SemiInlineGet(list.ReserveLoadingResourceWithTimeout({1024, 0}, 0ms));
    EXPECT_TRUE(refunded);
    if (refunded)
        list.ReleaseLoadingResource({1024, 0});
    survivor = {};
    state->fault = LoadFault::None;
    auto pin = SemiInlineGet(slot->PinCells(nullptr, {0}));
    EXPECT_EQ(state->attempts, 2);
    auto* loaded = pin->get_ith_cell(0);
    const auto usage = loaded->CellByteSize();
    EXPECT_EQ(usage.memory_bytes, 128);
    EXPECT_EQ(usage.file_bytes, 0);
    EXPECT_GT(usage.dax_bytes, 0);
    auto* sorted = dynamic_cast<ScalarIndexSort<int64_t>*>(loaded);
    ASSERT_NE(sorted, nullptr);
    const int64_t value = 42;
    auto hits = sorted->In(1, &value);
    EXPECT_EQ(hits.count(), 1);
    EXPECT_TRUE(hits[42]);
    EXPECT_FALSE(slot->ManualEvict(0));
    pin.reset();
    EXPECT_TRUE(slot->ManualEvict(0));
    EXPECT_EQ(region.allocator->Usage().allocated, 0);
    EXPECT_EQ(region.allocator->Usage().reserved, 0);
}

TEST(DaxIndexResourceUsage, CapacityFailureRefundsAndRetriesSameCell) {
    CheckCacheFailureAndRetry(LoadFault::Capacity);
}

TEST(DaxIndexResourceUsage, LoadFailureRefundsAndRetriesSameCell) {
    CheckCacheFailureAndRetry(LoadFault::Read);
}

TEST(DaxIndexResourceUsage, CancellationRefundsAndRetriesSameCell) {
    CheckCacheFailureAndRetry(LoadFault::Cancel);
}
}  // namespace
}  // namespace milvus::index
