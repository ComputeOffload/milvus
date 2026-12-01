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
#include <functional>
#include "cachinglayer/CacheSlot.h"
#include "segcore/storagev1translator/BsonInvertedIndexTranslator.h"
#include "storage/MmapManager.h"
#include "test_utils/storage_test_utils.h"

namespace milvus::segcore::storagev1translator {
namespace {
using namespace cachinglayer;
using namespace std::chrono_literals;

class FaultAfterBsonLoad : public BsonInvertedIndexTranslator {
 public:
    using BsonInvertedIndexTranslator::BsonInvertedIndexTranslator;
    std::function<void()> after_load;
    std::vector<std::pair<cid_t, std::unique_ptr<index::BsonInvertedIndex>>>
    get_cells(OpContext* ctx, const std::vector<cid_t>& ids) override {
        auto result = BsonInvertedIndexTranslator::get_cells(ctx, ids);
        if (after_load) {
            after_load();
        }
        return result;
    }
};

TEST(BsonPublication, RealReaderLoadQueryAndRejectedCacheResult) {
    const auto config = get_default_local_storage_config();
    storage::FileManagerContext context(
        storage::FieldDataMeta{1, 1, 97531, 100},
        storage::IndexMeta{97531, 100, 97531, 1},
        storage::CreateChunkManager(config),
        storage::InitArrowFileSystem(config));
    std::vector<std::string> files;
    int64_t bytes = 0;
    {
        const auto path = TestLocalPath + "/publication-bson-build";
        std::filesystem::create_directories(path);
        index::BsonInvertedIndex built(path, 100, context, 7);
        built.AddRecord("key", 0, 10);
        built.AddRecord("key", 2, 30);
        built.BuildIndex();
        auto stats = built.UploadIndex();
        files = stats->GetIndexFiles();
        bytes = stats->GetSerializedSize();
    }
    ASSERT_GT(bytes, 0);
    auto& manager = storage::MmapManager::GetInstance();
    auto allocator = manager.GetDaxAllocator();
    const auto initial_bytes = allocator ? allocator->Usage().allocated : 0;
    for (bool mmap : {false, true}) {
        for (bool fail : {false, true}) {
            SCOPED_TRACE(testing::Message()
                         << "mmap=" << mmap << " fail=" << fail);
            context.set_for_loading_index(true);
            BsonInvertedIndexLoadInfo info{
                mmap,
                97531,
                100,
                bytes,
                files,
                static_cast<uint32_t>(proto::common::LoadPriority::HIGH),
                "disable",
                {}};
            auto translator =
                std::make_unique<FaultAfterBsonLoad>(info, context);
            EXPECT_EQ(translator->meta()->publication_gate,
                      manager.GetPublicationGate());
            auto gate = std::make_shared<PublicationGate>();
            translator->meta()->publication_gate = gate;
            if (fail) {
                translator->after_load = [gate] {
                    try {
                        ThrowInfo(MmapError, "BSON load publication failure");
                    } catch (...) {
                        gate->Close(std::current_exception());
                    }
                };
            }
            EvictionConfig eviction;
            internal::DList list(true,
                                 {16 * 1024 * 1024, 16 * 1024 * 1024},
                                 {8 * 1024 * 1024, 8 * 1024 * 1024},
                                 {12 * 1024 * 1024, 12 * 1024 * 1024},
                                 eviction);
            auto slot = std::make_shared<CacheSlot<index::BsonInvertedIndex>>(
                std::move(translator), &list, true, true, true, 0ms, 0ms);
            try {
                auto pin = slot->PinOneCellDirect(nullptr, 0);
                EXPECT_FALSE(fail);
                std::vector<uint32_t> rows, offsets;
                pin->get_cell_of(0)->TermQuery(
                    "key",
                    [&](const uint32_t* r, const uint32_t* o, int64_t count) {
                        rows.insert(rows.end(), r, r + count);
                        offsets.insert(offsets.end(), o, o + count);
                    });
                EXPECT_EQ(rows, (std::vector<uint32_t>{0, 2}));
                EXPECT_EQ(offsets, (std::vector<uint32_t>{10, 30}));
                pin.reset();
                EXPECT_TRUE(slot->ManualEvict(0));
            } catch (const SegcoreError& error) {
                EXPECT_TRUE(fail) << error.what();
                EXPECT_EQ(error.get_error_code(), MmapError);
            }
            if (allocator) {
                EXPECT_EQ(allocator->Usage().allocated, initial_bytes);
                EXPECT_EQ(allocator->Usage().reserved, 0);
            }
        }
    }
}
}  // namespace
}  // namespace milvus::segcore::storagev1translator
