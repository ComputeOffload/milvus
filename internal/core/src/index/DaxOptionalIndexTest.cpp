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
#include <filesystem>
#include <fstream>
#include <random>
#include <unistd.h>

#include "index/KnowhereMmapProvider.h"
#include "knowhere/index/index_factory.h"
#include "test_utils/DaxTestUtils.h"

namespace milvus::index {
namespace {
TEST(DaxOptionalIndex, SvsEligibilityAndUnmappedRoundTrip) {
    if (std::getenv("MILVUS_TEST_SVS") == nullptr) {
        GTEST_SKIP() << "requires an explicitly selected WITH_SVS build";
    }
    auto& factory = knowhere::IndexFactory::Instance();
    for (const auto* type : {"SVS_FLAT",
                             "SVS_IVF",
                             "SVS_IVF_LEANVEC",
                             "SVS_VAMANA",
                             "SVS_VAMANA_LVQ",
                             "SVS_VAMANA_LEANVEC"}) {
        SCOPED_TRACE(type);
        EXPECT_FALSE(factory.FeatureCheck(type, knowhere::feature::MMAP));
        ASSERT_TRUE(factory.Create<knowhere::fp32>(type, 8).has_value());
    }
    constexpr size_t rows = 512, dim = 64, nq = 8, k = 5;
    std::vector<float> vectors(rows * dim);
    std::mt19937 random(53977);
    for (auto& value : vectors) value = (random() % 10007) / 10007.0f;
    auto dataset = knowhere::GenDataSet(rows, dim, vectors.data());
    auto queries = knowhere::GenDataSet(nq, dim, vectors.data());
    for (const auto* type : {"SVS_FLAT", "SVS_IVF", "SVS_VAMANA"}) {
        SCOPED_TRACE(type);
        auto create = [&] {
            return factory.Create<knowhere::fp32>(type, 8).value();
        };
        knowhere::Json config{
            {"dim", dim},
            {"metric_type", "L2"},
            {"k", k},
            {"svs_ivf_nlist", 8},
            {"svs_ivf_nprobe", 8},
            {"svs_graph_max_degree", 16},
            {"svs_construction_window_size", 64},
            {"svs_search_window_size", 64},
            {"svs_search_buffer_capacity", 64},
            {"num_build_thread", 1},
            {"enable_mmap",
             factory.FeatureCheck(type, knowhere::feature::MMAP)}};
        auto built = create();
        ASSERT_EQ(built.Build(dataset, config), knowhere::Status::success);
        auto expected = built.Search(queries, config, nullptr);
        ASSERT_TRUE(expected.has_value());
        knowhere::BinarySet binary;
        ASSERT_EQ(built.Serialize(binary), knowhere::Status::success);
        auto payload = binary.GetByName(built.Type());
        ASSERT_NE(payload, nullptr);
        const auto path =
            "/tmp/milvus-dax-svs-" + std::to_string(getpid()) + "-" + type;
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
        test::DaxTestRegion region;
        auto provider = MakeKnowhereMmapProvider(
            std::make_shared<storage::IndexMmapStorage>(region.allocator));
        auto loaded = create();
        ASSERT_EQ(loaded.DeserializeFromFile(path, config, provider),
                  knowhere::Status::success);
        provider->RethrowFailure();
        EXPECT_EQ(region.allocator->Usage().allocated, 0);
        auto actual = loaded.Search(queries, config, nullptr);
        ASSERT_TRUE(actual.has_value());
        for (size_t i = 0; i < nq * k; ++i) {
            EXPECT_EQ(actual.value()->GetIds()[i],
                      expected.value()->GetIds()[i]);
            EXPECT_NEAR(actual.value()->GetDistance()[i],
                        expected.value()->GetDistance()[i],
                        1e-4);
        }
    }
}
}  // namespace
}  // namespace milvus::index
