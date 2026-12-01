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
#include <fstream>
#include <filesystem>
#include <random>
#include <unistd.h>

#include "index/KnowhereMmapProvider.h"
#include "knowhere/index/index_factory.h"
#include "knowhere/dataset.h"
#include "knowhere/version.h"
#include "knowhere/sparse_utils.h"
#include "filemanager/impl/LocalFileManager.h"
#include "test_utils/DaxTestUtils.h"

namespace milvus::index {
namespace {
TEST(DaxVectorIndex, FaissAndLegacyHnswQueryOwnerAndCapacityFailure) {
    constexpr size_t rows = 512, dim = 16, nq = 3, k = 5;
    std::vector<float> vectors(rows * dim);
    std::mt19937 random(42);
    for (auto& value : vectors)
        value = static_cast<float>(random() % 10007) / 10007;
    auto dataset = knowhere::GenDataSet(rows, dim, vectors.data());
    auto queries = knowhere::GenDataSet(nq, dim, vectors.data());
    knowhere::Json config{{"dim", dim},
                          {"metric_type", "L2"},
                          {"k", k},
                          {"nlist", 8},
                          {"nprobe", 8},
                          {"M", 8},
                          {"efConstruction", 64},
                          {"ef", 64},
                          {"num_build_thread", 1},
                          {"enable_mmap", true}};
    for (const std::string type :
         {"FLAT", "IVF_FLAT", "HNSW", "HNSWLIB_DEPRECATED"}) {
        SCOPED_TRACE(type);
        test::DaxTestRegion region;
        auto create = [&] {
            return knowhere::IndexFactory::Instance()
                .Create<knowhere::fp32>(type, 8)
                .value();
        };
        auto built = create();
        ASSERT_EQ(built.Build(dataset, config), knowhere::Status::success);
        auto expected = built.Search(queries, config, nullptr);
        ASSERT_TRUE(expected.has_value());
        knowhere::BinarySet binary;
        ASSERT_EQ(built.Serialize(binary), knowhere::Status::success);
        auto payload = binary.GetByName(built.Type());
        ASSERT_NE(payload, nullptr);
        {
            const std::string name = "/proc/milvus-dax-fileless/" + type;
            auto storage =
                std::make_shared<storage::IndexMmapStorage>(region.allocator);
            auto bytes = storage->CreatePayload(name, payload->size);
            memcpy(bytes.data(), payload->data.get(), payload->size);
            auto provider = MakeKnowhereMmapProvider(storage);
            auto loaded = create();
            ASSERT_EQ(loaded.DeserializeFromFile(name, config, provider),
                      knowhere::Status::success);
            provider->RethrowFailure();
            storage->ClearPayloads();
            bytes = {};
            provider.reset();
            ASSERT_FALSE(std::filesystem::exists(name));
            auto result = loaded.Search(queries, config, nullptr);
            ASSERT_TRUE(result.has_value());
            for (size_t i = 0; i < nq * k; ++i) {
                EXPECT_EQ(result.value()->GetIds()[i],
                          expected.value()->GetIds()[i]);
                EXPECT_NEAR(result.value()->GetDistance()[i],
                            expected.value()->GetDistance()[i],
                            1e-5);
            }
        }
        EXPECT_EQ(region.allocator->Usage().allocated, 0);
        const auto path =
            "/tmp/dax-vector-" + std::to_string(getpid()) + "-" + type;
        struct Cleanup {
            std::string path;
            ~Cleanup() {
                std::filesystem::remove(path);
            }
        } cleanup{path};
        {
            std::ofstream file(path, std::ios::binary);
            file.write(reinterpret_cast<const char*>(payload->data.get()),
                       payload->size);
        }
        {
            auto loaded = create();
            auto provider = MakeKnowhereMmapProvider(
                std::make_shared<storage::IndexMmapStorage>(region.allocator));
            ASSERT_EQ(loaded.DeserializeFromFile(path, config, provider),
                      knowhere::Status::success);
            provider->RethrowFailure();
            ASSERT_GT(region.allocator->Usage().allocated, 0);
            provider.reset();
            auto result = loaded.Search(queries, config, nullptr);
            ASSERT_TRUE(result.has_value());
            for (size_t i = 0; i < nq * k; ++i) {
                EXPECT_EQ(result.value()->GetIds()[i],
                          expected.value()->GetIds()[i]);
                EXPECT_NEAR(result.value()->GetDistance()[i],
                            expected.value()->GetDistance()[i],
                            1e-5);
            }
        }
        EXPECT_EQ(region.allocator->Usage().allocated, 0);
        test::DaxTestRegion small(4096);
        auto provider = MakeKnowhereMmapProvider(
            std::make_shared<storage::IndexMmapStorage>(small.allocator));
        {
            auto failed = create();
            EXPECT_NE(failed.DeserializeFromFile(path, config, provider),
                      knowhere::Status::success);
            try {
                provider->RethrowFailure();
                FAIL() << "original error lost";
            } catch (const SegcoreError& error) {
                EXPECT_EQ(error.get_error_code(), InsufficientResource);
            }
        }
        EXPECT_EQ(small.allocator->Usage().allocated, 0);
        EXPECT_EQ(small.allocator->Usage().reserved, 0);
        for (size_t length : {size_t{1}, size_t{64}, static_cast<size_t>(payload->size - 1)}) {
            SCOPED_TRACE(length);
            {
                std::ofstream file(path, std::ios::binary | std::ios::trunc);
                file.write(reinterpret_cast<const char*>(payload->data.get()),
                           length);
            }
            {
                auto corrupt = create();
                auto mapping = MakeKnowhereMmapProvider(
                    std::make_shared<storage::IndexMmapStorage>(
                        region.allocator));
                EXPECT_NE(corrupt.DeserializeFromFile(path, config, mapping),
                          knowhere::Status::success);
            }
            EXPECT_EQ(region.allocator->Usage().allocated, 0);
        }
    }
}

TEST(DaxVectorIndex, IdArrayPinsBackingAndKeepsDisabledPolicy) {
    test::DaxTestRegion region;
    auto provider = MakeKnowhereMmapProvider(
        std::make_shared<storage::IndexMmapStorage>(region.allocator));
    const int32_t values[] = {4, 8, 15, 16, 23, 42};
    knowhere::IdArray survivor;
    {
        knowhere::IdArray array;
        array.Set(values, 6, "/unused-dax-array", provider);
        survivor = array;
        ASSERT_GT(region.allocator->Usage().allocated, 0);
    }
    provider.reset();
    EXPECT_EQ(survivor[5], 42);
    survivor.Clear();
    EXPECT_EQ(region.allocator->Usage().allocated, 0);
}

TEST(DaxVectorIndex, SparseV8V10SerializedPayloads) {
    constexpr size_t count = 512;
    std::vector<knowhere::sparse::SparseRow<float>> rows;
    for (size_t i = 0; i < count; ++i) {
        rows.emplace_back(3);
        rows.back().set_at(0, 1, static_cast<float>(count - i));
        rows.back().set_at(1, 2, 2.0f);
        rows.back().set_at(2, 3, 0.5f);
    }
    auto dataset = knowhere::GenDataSet(count, 4, rows.data());
    dataset->SetIsSparse(true);
    knowhere::sparse::SparseRow<float> query(1);
    query.set_at(0, 1, 1.0f);
    auto queries = knowhere::GenDataSet(1, 4, &query);
    queries->SetIsSparse(true);
    for (int version : {8, 10}) {
        for (const std::string codec : {"default", "block_streamvbyte"}) {
            SCOPED_TRACE(std::to_string(version) + ":" + codec);
            test::DaxTestRegion region;
            knowhere::Json config{{"metric_type", "IP"},
                                  {"k", 5},
                                  {"inverted_index_algo", "BLOCK_MAX_WAND"},
                                  {"block_max_block_size", 64},
                                  {"enable_mmap", true}};
            if (codec != "default")
                config["inverted_index_codec"] = codec;
            auto create = [&] {
                return knowhere::IndexFactory::Instance()
                    .Create<knowhere::sparse_u32_f32>("SPARSE_INVERTED_INDEX",
                                                      version)
                    .value();
            };
            auto built = create();
            ASSERT_EQ(built.Build(dataset, config), knowhere::Status::success);
            knowhere::BinarySet binary;
            ASSERT_EQ(built.Serialize(binary), knowhere::Status::success);
            auto payload = binary.GetByName(built.Type());
            ASSERT_NE(payload, nullptr);
            const auto path = "/tmp/dax-sparse-" + std::to_string(getpid());
            struct Cleanup {
                std::string path;
                ~Cleanup() {
                    std::filesystem::remove(path);
                }
            } cleanup{path};
            {
                std::ofstream file(path, std::ios::binary);
                file.write(reinterpret_cast<const char*>(payload->data.get()),
                           payload->size);
            }
            {
                auto loaded = create();
                auto provider = MakeKnowhereMmapProvider(
                    std::make_shared<storage::IndexMmapStorage>(
                        region.allocator));
                ASSERT_EQ(loaded.DeserializeFromFile(path, config, provider),
                          knowhere::Status::success);
                provider->RethrowFailure();
                ASSERT_GT(region.allocator->Usage().allocated, 0);
                auto result = loaded.Search(queries, config, nullptr);
                ASSERT_TRUE(result.has_value());
                for (int i = 0; i < 5; ++i) {
                    EXPECT_EQ(result.value()->GetIds()[i], i);
                    EXPECT_FLOAT_EQ(result.value()->GetDistance()[i],
                                    count - i);
                }
            }
            EXPECT_EQ(region.allocator->Usage().allocated, 0);
            EXPECT_EQ(region.allocator->Usage().reserved, 0);
        }
    }
}

TEST(DaxVectorIndex, MinHashMappedHashAndRawPayloads) {
    constexpr uint32_t count = 128, hashes = 64, dim = hashes * 32;
    std::vector<uint32_t> rows(count * hashes);
    std::mt19937 random(91);
    for (auto& value : rows) value = random();
    const auto directory = "/tmp/dax-minhash-" + std::to_string(getpid());
    std::filesystem::create_directories(directory + "/index");
    struct Cleanup {
        std::string path;
        ~Cleanup() {
            std::filesystem::remove_all(path);
        }
    } cleanup{directory};
    const auto raw = directory + "/raw";
    {
        std::ofstream file(raw, std::ios::binary);
        file.write(reinterpret_cast<const char*>(&count), sizeof(count));
        file.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
        file.write(reinterpret_cast<const char*>(rows.data()),
                   rows.size() * sizeof(uint32_t));
    }
    std::shared_ptr<milvus::FileManager> manager =
        std::make_shared<milvus::LocalFileManager>();
    auto pack = knowhere::Pack(manager);
    auto create = [&] {
        return knowhere::IndexFactory::Instance()
            .Create<knowhere::bin1>("MINHASH_LSH", 8, pack)
            .value();
    };
    knowhere::Json config{{"dim", dim},
                          {"metric_type", "MHJACCARD"},
                          {"k", 1},
                          {"refine_k", 1},
                          {"mh_lsh_band", 8},
                          {"mh_element_bit_width", 32},
                          {"mh_search_with_jaccard", true},
                          {"index_prefix", directory + "/index/"},
                          {"data_path", raw},
                          {"mh_lsh_aligned_block_size", 4096},
                          {"with_raw_data", true},
                          {"mh_lsh_code_in_mem", false}};
    {
        auto built = create();
        ASSERT_EQ(built.Build(nullptr, config), knowhere::Status::success);
    }
    auto queries = knowhere::GenDataSet(2, dim, rows.data());
    for (bool in_memory_hashes : {false, true}) {
        SCOPED_TRACE(in_memory_hashes);
        config["mh_lsh_code_in_mem"] = in_memory_hashes;
        test::DaxTestRegion region;
        {
            auto loaded = create();
            auto provider = MakeKnowhereMmapProvider(
                std::make_shared<storage::IndexMmapStorage>(region.allocator));
            ASSERT_EQ(loaded.Deserialize({}, config, provider),
                      knowhere::Status::success);
            provider->RethrowFailure();
            EXPECT_GT(region.allocator->Usage().allocated, 0);
            auto result = loaded.Search(queries, config, nullptr);
            ASSERT_TRUE(result.has_value());
            EXPECT_EQ(result.value()->GetIds()[0], 0);
            EXPECT_EQ(result.value()->GetIds()[1], 1);
            EXPECT_FLOAT_EQ(result.value()->GetDistance()[0], 1.0f);
            EXPECT_FLOAT_EQ(result.value()->GetDistance()[1], 1.0f);
        }
        EXPECT_EQ(region.allocator->Usage().allocated, 0);
    }
}
}  // namespace
}  // namespace milvus::index
