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

#include "common/Utils.h"
#include "index/KnowhereMmapProvider.h"
#include "knowhere/index/index_factory.h"
#include "knowhere/sparse_utils.h"
#include "test_utils/DaxTestUtils.h"

namespace milvus::index {
namespace {
struct SparseCase {
    int version;
    std::string type, algo, codec, metric, quant;
};

std::vector<SparseCase>
SparseCases() {
    std::vector<SparseCase> cases;
    for (const std::string metric : {"IP", "BM25"}) {
        const std::vector<std::string> quants =
            metric == "IP" ? std::vector<std::string>{"fp16", "fp32"}
                           : std::vector<std::string>{"u16", "u32"};
        for (const auto& quant : quants) {
            cases.push_back({8,
                             "SPARSE_INVERTED_INDEX",
                             "DAAT_MAXSCORE",
                             "",
                             metric,
                             quant});
            for (const std::string algo : {"TAAT_NAIVE",
                                           "DAAT_WAND",
                                           "DAAT_MAXSCORE",
                                           "BLOCK_MAX_MAXSCORE",
                                           "BLOCK_MAX_WAND"}) {
                for (const std::string codec : {"",
                                                "block_streamvbyte",
                                                "block_maskedvbyte",
                                                "block_adaptive"})
                    cases.push_back({10,
                                     "SPARSE_INVERTED_INDEX",
                                     algo,
                                     codec,
                                     metric,
                                     quant});
            }
            cases.push_back(
                {10, "SPARSE_INVERTED_INDEX", "SINDI", "", metric, quant});
            cases.push_back({10,
                             "SPARSE_WAND",
                             "DAAT_WAND",
                             "block_streamvbyte",
                             metric,
                             quant});
        }
    }
    for (const std::string quant : {"u8", "auto"})
        cases.push_back(
            {11, "SPARSE_INVERTED_INDEX", "SINDI", "", "BM25", quant});
    return cases;
}

class DaxSparseVariants : public ::testing::TestWithParam<SparseCase> {};

TEST_P(DaxSparseVariants, RoundTripFilterAndFailureReclaim) {
    const auto& c = GetParam();
    constexpr size_t count = 512, k = 5;
    std::vector<knowhere::sparse::SparseRow<float>> rows;
    for (size_t i = 0; i < count; ++i) {
        rows.emplace_back(3);
        rows.back().set_at(0, 1, static_cast<float>(count - i));
        rows.back().set_at(1, 2, 2.0f);
        rows.back().set_at(2, 3, 1.0f);
    }
    auto data = knowhere::GenDataSet(count, 4, rows.data());
    data->SetIsSparse(true);
    knowhere::sparse::SparseRow<float> query(1);
    query.set_at(0, 1, 1.0f);
    auto queries = knowhere::GenDataSet(1, 4, &query);
    queries->SetIsSparse(true);
    knowhere::Json config{{"metric_type", c.metric},
                          {"k", k},
                          {"inverted_index_algo", c.algo},
                          {"inverted_index_codec", c.codec},
                          {"quant_type", c.quant},
                          {"block_max_block_size", 64},
                          {"bm25_k1", 1.2f},
                          {"bm25_b", 0.75f},
                          {"bm25_avgdl", 256.0f},
                          {"enable_mmap", true}};
    auto create = [&] {
        return knowhere::IndexFactory::Instance()
            .Create<knowhere::sparse_u32_f32>(c.type, c.version)
            .value();
    };
    auto built = create();
    ASSERT_EQ(built.Build(data, config), knowhere::Status::success);
    knowhere::BinarySet serialized;
    ASSERT_EQ(built.Serialize(serialized), knowhere::Status::success);
    auto payload = serialized.GetByName(built.Type());
    ASSERT_NE(payload, nullptr);
    char path[] = "/tmp/dax-sparse-variants-XXXXXX";
    const int fd = mkstemp(path);
    ASSERT_GE(fd, 0);
    close(fd);
    struct Cleanup {
        std::string path;
        ~Cleanup() {
            std::filesystem::remove(path);
            std::filesystem::remove(path + ".knowhere_sparse_index_supplement");
        }
    } cleanup{path};
    {
        std::ofstream file(path, std::ios::binary);
        file.write(reinterpret_cast<const char*>(payload->data.get()),
                   payload->size);
    }
    std::vector<uint8_t> mask(count / 8, 0);
    mask[0] = mask[1] = 0xff;
    knowhere::BitsetView filter(mask.data(), count, 16);
    for (int mode : {0, 1, 2}) {  // file mmap, DAX mmap, non-mmap BinarySet
        SCOPED_TRACE(mode);
        test::DaxTestRegion region;
        {
            auto loaded = create();
            auto provider =
                mode == 1 ? MakeKnowhereMmapProvider(
                                std::make_shared<storage::IndexMmapStorage>(
                                    region.allocator))
                          : nullptr;
            auto load_config = config;
            load_config["enable_mmap"] = mode != 2;
            auto status =
                mode == 2
                    ? loaded.Deserialize(serialized, load_config)
                    : loaded.DeserializeFromFile(path, load_config, provider);
            ASSERT_EQ(status, knowhere::Status::success);
            if (provider)
                provider->RethrowFailure();
            if (mode == 1)
                EXPECT_GT(region.allocator->Usage().allocated, 0);
            else
                EXPECT_EQ(region.allocator->Usage().allocated, 0);
            provider.reset();
            for (bool filtered : {false, true}) {
                SCOPED_TRACE(filtered);
                auto result =
                    loaded.Search(queries,
                                  config,
                                  filtered ? filter : knowhere::BitsetView{});
                ASSERT_TRUE(result.has_value());
                for (size_t rank = 0; rank < k; ++rank) {
                    const int64_t id = rank + (filtered ? 16 : 0);
                    EXPECT_EQ(result.value()->GetIds()[rank], id);
                    const float tf = count - id;
                    const float score =
                        c.metric == "IP"
                            ? tf
                            : tf * 2.2f /
                                  (tf + 1.2f * (0.25f +
                                                0.75f * (tf + 3.0f) / 256.0f));
                    EXPECT_NEAR(
                        result.value()->GetDistance()[rank], score, 1e-5);
                }
            }
        }
        EXPECT_EQ(region.allocator->Usage().allocated, 0);
        EXPECT_EQ(region.allocator->Usage().reserved, 0);
    }
    test::DaxTestRegion small(4096);
    {
        auto ticket = small.allocator->Reserve(4096, 4096);
        auto retained = ticket.Commit();
        auto failed = create();
        auto provider = MakeKnowhereMmapProvider(
            std::make_shared<storage::IndexMmapStorage>(small.allocator));
        EXPECT_NE(failed.DeserializeFromFile(path, config, provider),
                  knowhere::Status::success);
        try {
            provider->RethrowFailure();
            FAIL() << "DAX capacity error was lost";
        } catch (const SegcoreError& error) {
            EXPECT_EQ(error.get_error_code(), InsufficientResource);
        }
        EXPECT_EQ(small.allocator->Usage().allocated, 4096);
        EXPECT_EQ(small.allocator->Usage().reserved, 0);
    }
    EXPECT_EQ(small.allocator->Usage().allocated, 0);
}

INSTANTIATE_TEST_SUITE_P(Supported,
                         DaxSparseVariants,
                         ::testing::ValuesIn(SparseCases()),
                         [](const ::testing::TestParamInfo<SparseCase>& info) {
                             const auto& c = info.param;
                             return "V" + std::to_string(c.version) + "_" +
                                    c.type + "_" + c.algo + "_" +
                                    (c.codec.empty() ? "default" : c.codec) +
                                    "_" + c.metric + "_" + c.quant;
                         });
}  // namespace
}  // namespace milvus::index
