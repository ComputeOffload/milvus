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
#include <random>
#include <unistd.h>
#include "index/KnowhereMmapProvider.h"
#include "index/VectorIndexValidDataUtils.h"
#include "knowhere/index/index_factory.h"
#include "knowhere/version.h"
#include "test_utils/DaxTestUtils.h"

namespace milvus::index {
namespace {
TEST(DaxIndexSidecars, EmbeddingListMainAndRawVectorOwners) {
    constexpr size_t rows = 256, dim = 16, docs = rows / 4, nq = 2, k = 3;
    std::vector<float> values(rows * dim);
    std::mt19937 random(93);
    for (auto& value : values)
        value = static_cast<float>(random() % 10007) / 10007;
    std::vector<size_t> offsets(docs + 1);
    for (size_t i = 0; i <= docs; ++i) offsets[i] = i * 4;
    auto data = knowhere::GenDataSet(rows, dim, values.data());
    data->Set(knowhere::meta::EMB_LIST_OFFSET,
              static_cast<const size_t*>(offsets.data()));
    data->Set(knowhere::meta::EMB_LIST_COUNT, int64_t{docs});
    data->Set(knowhere::meta::NQ, int64_t{docs});
    auto query = knowhere::GenDataSet(nq * 4, dim, values.data());
    query->Set(knowhere::meta::EMB_LIST_OFFSET,
               static_cast<const size_t*>(offsets.data()));
    query->Set(knowhere::meta::EMB_LIST_COUNT, int64_t{nq});
    query->Set(knowhere::meta::NQ, int64_t{nq});
    auto create = [] {
        return knowhere::IndexFactory::Instance()
            .Create<knowhere::fp32>(
                "HNSW", knowhere::Version::GetMaximumVersion().VersionNumber())
            .value();
    };
    for (const std::string strategy : {"tokenann", "muvera", "lemur"}) {
        SCOPED_TRACE(strategy);
        knowhere::Json config{{"dim", dim},
                              {"metric_type", "MAX_SIM_IP"},
                              {"k", k},
                              {"M", 8},
                              {"efConstruction", 64},
                              {"ef", 64},
                              {"num_build_thread", 1},
                              {"enable_mmap", true},
                              {"emb_list_strategy", strategy},
                              {"muvera_num_projections", 3},
                              {"muvera_num_repeats", 2},
                              {"muvera_seed", 42},
                              {"lemur_hidden_dim", 8},
                              {"lemur_num_train_samples", 1000},
                              {"lemur_num_epochs", 2},
                              {"lemur_seed", 42}};
        auto built = create();
        ASSERT_EQ(built.Build(data, config), knowhere::Status::success);
        auto expected = built.Search(query, config, nullptr);
        ASSERT_TRUE(expected.has_value());
        knowhere::BinarySet binaries;
        ASSERT_EQ(built.Serialize(binaries), knowhere::Status::success);
        char directory[] = "/tmp/dax-emb-list-XXXXXX";
        ASSERT_NE(mkdtemp(directory), nullptr);
        struct Cleanup {
            std::string path;
            ~Cleanup() {
                std::filesystem::remove_all(path);
            }
        } cleanup{directory};
        auto save = [&](const std::string& key, const std::string& name) {
            auto payload = binaries.GetByName(key);
            auto path = std::string(directory) + "/" + name;
            std::ofstream file(path, std::ios::binary);
            file.write(reinterpret_cast<const char*>(payload->data.get()),
                       payload->size);
            return path;
        };
        const auto main = save("HNSW", "index");
        config["emb_list_meta_file_path"] =
            save(knowhere::meta::EMB_LIST_META, "meta");
        auto rounded = [](size_t size) { return (size + 4095) / 4096 * 4096; };
        auto expected_bytes = rounded(binaries.GetByName("HNSW")->size);
        if (strategy != "tokenann") {
            config["emb_list_raw_index_file_path"] =
                save(knowhere::meta::EMB_LIST_RAW_INDEX, "raw");
            expected_bytes += rounded(
                binaries.GetByName(knowhere::meta::EMB_LIST_RAW_INDEX)->size);
        }
        test::DaxTestRegion region;
        {
            auto loaded = create();
            auto provider = MakeKnowhereMmapProvider(
                std::make_shared<storage::IndexMmapStorage>(region.allocator));
            ASSERT_EQ(loaded.DeserializeFromFile(main, config, provider),
                      knowhere::Status::success);
            provider->RethrowFailure();
            EXPECT_EQ(region.allocator->Usage().allocated, expected_bytes);
            auto result = loaded.Search(query, config, nullptr);
            ASSERT_TRUE(result.has_value());
            for (size_t i = 0; i < nq * k; ++i) {
                EXPECT_EQ(result.value()->GetIds()[i],
                          expected.value()->GetIds()[i]);
                EXPECT_NEAR(result.value()->GetDistance()[i],
                            expected.value()->GetDistance()[i],
                            1e-4);
            }
        }
        EXPECT_EQ(region.allocator->Usage().allocated, 0);
        {
            auto storage =
                std::make_shared<storage::IndexMmapStorage>(region.allocator);
            auto direct = config;
            auto publish = [&](const std::string& key) {
                const auto name = "/proc/milvus-fileless-sidecars/" + key;
                auto payload = binaries.GetByName(key);
                auto bytes = storage->CreatePayload(name, payload->size);
                memcpy(bytes.data(), payload->data.get(), payload->size);
                return name;
            };
            const auto name = publish("HNSW");
            direct["emb_list_meta_file_path"] =
                publish(knowhere::meta::EMB_LIST_META);
            if (strategy != "tokenann")
                direct["emb_list_raw_index_file_path"] =
                    publish(knowhere::meta::EMB_LIST_RAW_INDEX);
            auto loaded = create();
            auto provider = MakeKnowhereMmapProvider(storage);
            ASSERT_EQ(loaded.DeserializeFromFile(name, direct, provider),
                      knowhere::Status::success);
            provider->RethrowFailure();
            storage->ClearPayloads();
            provider.reset();
            EXPECT_EQ(region.allocator->Usage().allocated, expected_bytes);
            auto result = loaded.Search(query, config, nullptr);
            ASSERT_TRUE(result.has_value());
            for (size_t i = 0; i < nq * k; ++i) {
                EXPECT_EQ(result.value()->GetIds()[i],
                          expected.value()->GetIds()[i]);
                EXPECT_NEAR(result.value()->GetDistance()[i],
                            expected.value()->GetDistance()[i],
                            1e-4);
            }
        }
        EXPECT_EQ(region.allocator->Usage().allocated, 0);
        if (strategy != "tokenann") {
            test::DaxTestRegion limited(
                rounded(binaries.GetByName("HNSW")->size));
            {
                auto failed = create();
                auto provider = MakeKnowhereMmapProvider(
                    std::make_shared<storage::IndexMmapStorage>(
                        limited.allocator));
                EXPECT_NE(failed.DeserializeFromFile(main, config, provider),
                          knowhere::Status::success);
                try {
                    provider->RethrowFailure();
                    FAIL() << "sidecar capacity error lost";
                } catch (const SegcoreError& error) {
                    EXPECT_EQ(error.get_error_code(), InsufficientResource);
                }
            }
            EXPECT_EQ(limited.allocator->Usage().allocated, 0);
        }
    }
}

TEST(DaxIndexSidecars, NullableFinalizeKeepsOriginalCapacityFailure) {
    std::vector<float> values(5 * 8, 0.25f);
    auto data = knowhere::GenDataSet(5, 8, values.data());
    auto create = [] {
        return knowhere::IndexFactory::Instance()
            .Create<knowhere::fp32>("FLAT", 8)
            .value();
    };
    auto built = create();
    knowhere::Json config{{"dim", 8},
                          {"metric_type", "L2"},
                          {"enable_mmap", false},
                          {ENABLE_MMAP_I2O_MAP, true},
                          {ENABLE_MMAP_O2I_MAP, true}};
    ASSERT_EQ(built.Build(data, config), knowhere::Status::success);
    knowhere::BinarySet binary;
    ASSERT_EQ(built.Serialize(binary), knowhere::Status::success);
    char directory[] = "/tmp/dax-nullable-failure-XXXXXX";
    ASSERT_NE(mkdtemp(directory), nullptr);
    struct Cleanup {
        std::string path;
        ~Cleanup() {
            std::filesystem::remove_all(path);
        }
    } cleanup{directory};
    const auto path = std::string(directory) + "/index";
    auto payload = binary.GetByName(built.Type());
    {
        std::ofstream file(path, std::ios::binary);
        file.write(reinterpret_cast<const char*>(payload->data.get()),
                   payload->size);
    }
    test::DaxTestRegion region(4096);
    auto provider = MakeKnowhereMmapProvider(
        std::make_shared<storage::IndexMmapStorage>(region.allocator));
    {
        auto failed = create();
        const uint8_t validity[] = {0b10101101};
        RestoreIdMapFromValidData(failed.GetIdMap(),
                                  {true, 8, validity},
                                  &config,
                                  directory,
                                  provider);
        EXPECT_NE(failed.DeserializeFromFile(path, config, provider),
                  knowhere::Status::success);
        try {
            provider->RethrowFailure();
            FAIL() << "nullable capacity error lost in GuardedCall";
        } catch (const SegcoreError& error) {
            EXPECT_EQ(error.get_error_code(), InsufficientResource);
        }
    }
    EXPECT_EQ(region.allocator->Usage().allocated, 0);
    EXPECT_EQ(region.allocator->Usage().reserved, 0);
}

TEST(DaxIndexSidecars, NullableDerivedArraysAndHostValidityBitmap) {
    for (bool enabled : {false, true}) {
        test::DaxTestRegion region;
        char directory[] = "/tmp/dax-id-map-XXXXXX";
        ASSERT_NE(mkdtemp(directory), nullptr);
        struct Cleanup {
            std::string path;
            ~Cleanup() {
                std::filesystem::remove_all(path);
            }
        } cleanup{directory};
        {
            knowhere::IdMap ids;
            ids.SetType(knowhere::IdMap::Type::SEALED);
            knowhere::IdMapMmapOptions options;
            options.provider = MakeKnowhereMmapProvider(
                std::make_shared<storage::IndexMmapStorage>(region.allocator));
            options.enable_in_to_out_ids = enabled;
            options.enable_out_to_in_ids = enabled;
            options.mmap_dir_path = directory;
            ids.ConfigureMmap(options);
            const uint8_t validity[] = {0b10101101};
            ids.AddFromData(knowhere::IdMapData::FromValidBitmap(validity, 8));
            ids.FinalizeVectorIds();
            EXPECT_EQ(ids.InCount(), 5);
            EXPECT_EQ(ids.OutCount(), 8);
            EXPECT_EQ(ids.MapInToOut(2), 3);
            EXPECT_EQ(ids.MapOutToIn(5), 3);
            EXPECT_EQ(region.Contains(ids.InToOutIds().data()), enabled);
            EXPECT_FALSE(region.Contains(ids.ValidBitmap().data()));
            if (enabled)
                EXPECT_EQ(region.allocator->Usage().allocated, 8192);
            else
                EXPECT_EQ(region.allocator->Usage().allocated, 0);
        }
        EXPECT_EQ(region.allocator->Usage().allocated, 0);
    }
}
}  // namespace
}  // namespace milvus::index
