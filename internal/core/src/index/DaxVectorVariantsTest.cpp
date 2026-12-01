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
#include "knowhere/index/index_factory.h"
#include "test_utils/DaxTestUtils.h"

namespace milvus::index {
namespace {
template <typename T>
void
CheckMappedVariants(
    const std::vector<std::string>& types,
    const std::string& metric = "",
    const knowhere::Json& overrides = knowhere::Json::object()) {
    constexpr size_t rows = 512, dim = 64, nq = 2, k = 5;
    constexpr bool binary = std::is_same_v<T, knowhere::bin1>;
    using Element = std::conditional_t<binary, uint8_t, T>;
    std::vector<Element> values(rows * (binary ? dim / 8 : dim));
    std::mt19937 random(501);
    for (auto& value : values) {
        if constexpr (binary || std::is_same_v<T, knowhere::int8>)
            value = random() % 127;
        else
            value = static_cast<Element>(static_cast<float>(random() % 10007) /
                                         10007);
    }
    auto data = knowhere::GenDataSet(rows, dim, values.data());
    auto query = knowhere::GenDataSet(nq, dim, values.data());
    knowhere::Json config{
        {"dim", dim},
        {"metric_type", metric.empty() ? (binary ? "HAMMING" : "L2") : metric},
        {"k", k},
        {"nlist", 8},
        {"nprobe", 8},
        {"M", 8},
        {"efConstruction", 64},
        {"ef", 64},
        {"m", 4},
        {"nbits", 4},
        {"nrq", 2},
        {"num_build_thread", 1},
        {"enable_mmap", true}};
    config.update(overrides);
    for (const auto& type : types) {
        SCOPED_TRACE(type);
        ASSERT_TRUE(knowhere::IndexFactory::Instance().FeatureCheck(
            type, knowhere::feature::MMAP));
        auto create = [&] {
            return knowhere::IndexFactory::Instance()
                .Create<T>(type, 8)
                .value();
        };
        auto built = create();
        ASSERT_EQ(built.Build(data, config), knowhere::Status::success);
        auto expected = built.Search(query, config, nullptr);
        ASSERT_TRUE(expected.has_value());
        std::vector<uint8_t> mask(rows / 8, 0x55);
        knowhere::BitsetView filter(mask.data(), rows, rows / 2);
        auto filtered_expected = built.Search(query, config, filter);
        ASSERT_TRUE(filtered_expected.has_value());
        knowhere::BinarySet binary_set;
        ASSERT_EQ(built.Serialize(binary_set), knowhere::Status::success);
        auto payload = binary_set.GetByName(built.Type());
        ASSERT_NE(payload, nullptr);
        char path[] = "/tmp/dax-vector-variants-XXXXXX";
        int fd = mkstemp(path);
        ASSERT_GE(fd, 0);
        close(fd);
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
        for (int mode :
             {0, 1, 2, 3}) {  // file, DAX import, disabled, fileless DAX
            SCOPED_TRACE(mode);
            test::DaxTestRegion region;
            {
                auto loaded = create();
                auto storage = std::make_shared<storage::IndexMmapStorage>(
                    region.allocator);
                auto provider =
                    mode ? MakeKnowhereMmapProvider(storage) : nullptr;
                std::string source = path;
                if (mode == 3) {
                    source = "/proc/milvus-fileless-vector/" + type;
                    auto bytes = storage->CreatePayload(source, payload->size);
                    memcpy(bytes.data(), payload->data.get(), payload->size);
                }
                auto load_config = config;
                load_config["enable_mmap"] = mode != 2;
                ASSERT_EQ(
                    loaded.DeserializeFromFile(source, load_config, provider),
                    knowhere::Status::success);
                if (provider)
                    provider->RethrowFailure();
                storage->ClearPayloads();
                if (mode == 1 || mode == 3)
                    EXPECT_GT(region.allocator->Usage().allocated, 0);
                else
                    EXPECT_EQ(region.allocator->Usage().allocated, 0);
                provider.reset();
                auto result = loaded.Search(query, config, nullptr);
                ASSERT_TRUE(result.has_value());
                for (size_t i = 0; i < nq * k; ++i) {
                    EXPECT_EQ(result.value()->GetIds()[i],
                              expected.value()->GetIds()[i]);
                    EXPECT_NEAR(result.value()->GetDistance()[i],
                                expected.value()->GetDistance()[i],
                                1e-4);
                }
                auto filtered = loaded.Search(query, config, filter);
                ASSERT_TRUE(filtered.has_value());
                for (size_t i = 0; i < nq * k; ++i) {
                    const auto id = filtered.value()->GetIds()[i];
                    EXPECT_EQ(id, filtered_expected.value()->GetIds()[i]);
                    EXPECT_TRUE(id == -1 || id % 2 == 1);
                    EXPECT_NEAR(filtered.value()->GetDistance()[i],
                                filtered_expected.value()->GetDistance()[i],
                                1e-4);
                }
            }
            EXPECT_EQ(region.allocator->Usage().allocated, 0);
            EXPECT_EQ(region.allocator->Usage().reserved, 0);
        }
        test::DaxTestRegion small(4096);
        {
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
        }
        EXPECT_EQ(small.allocator->Usage().allocated, 0);
        EXPECT_EQ(small.allocator->Usage().reserved, 0);
        for (size_t length :
             {size_t{1}, size_t{64}, static_cast<size_t>(payload->size - 1)}) {
            SCOPED_TRACE(length);
            {
                std::ofstream file(path, std::ios::binary | std::ios::trunc);
                file.write(reinterpret_cast<const char*>(payload->data.get()),
                           length);
            }
            test::DaxTestRegion region;
            {
                auto failed = create();
                auto provider = MakeKnowhereMmapProvider(
                    std::make_shared<storage::IndexMmapStorage>(
                        region.allocator));
                EXPECT_NE(failed.DeserializeFromFile(path, config, provider),
                          knowhere::Status::success);
            }
            EXPECT_EQ(region.allocator->Usage().allocated, 0);
        }
    }
}
TEST(DaxVectorVariants, QuantizedIvfAndHnswFileDaxAndDisabled) {
    CheckMappedVariants<knowhere::fp32>({"IVF_PQ",
                                         "IVF_SQ8",
                                         "IVF_RABITQ",
                                         "IVF_RABITQ_FASTSCAN",
                                         "SCANN",
                                         "HNSW_SQ",
                                         "HNSW_PQ",
                                         "HNSW_PRQ"});
}
TEST(DaxVectorVariants, BinaryFileDaxAndDisabled) {
    CheckMappedVariants<knowhere::bin1>({"BIN_FLAT", "BIN_IVF_FLAT", "HNSW"});
}
TEST(DaxVectorVariants, Float16Bfloat16AndInt8FileDaxAndDisabled) {
    CheckMappedVariants<knowhere::fp16>({"FLAT", "IVF_FLAT", "HNSW"});
    CheckMappedVariants<knowhere::bf16>({"FLAT", "IVF_FLAT", "HNSW"});
    CheckMappedVariants<knowhere::int8>({"FLAT", "IVF_FLAT", "HNSW"});
}
TEST(DaxVectorVariants, InnerProductAndCosineFileDaxAndDisabled) {
    for (const auto& metric : {"IP", "COSINE"}) {
        SCOPED_TRACE(metric);
        CheckMappedVariants<knowhere::fp32>({"FLAT", "IVF_FLAT", "HNSW"},
                                            metric);
        CheckMappedVariants<knowhere::fp16>({"FLAT", "IVF_FLAT", "HNSW"},
                                            metric);
        CheckMappedVariants<knowhere::bf16>({"FLAT", "IVF_FLAT", "HNSW"},
                                            metric);
        CheckMappedVariants<knowhere::int8>({"FLAT", "IVF_FLAT", "HNSW"},
                                            metric);
    }
}
TEST(DaxVectorVariants, JaccardFileDaxAndDisabled) {
    CheckMappedVariants<knowhere::bin1>({"BIN_FLAT", "BIN_IVF_FLAT"},
                                        "JACCARD");
}

template <typename T>
class DaxQuantizedVariants : public ::testing::Test {};
using DenseTypes = ::testing::
    Types<knowhere::fp32, knowhere::fp16, knowhere::bf16, knowhere::int8>;
TYPED_TEST_SUITE(DaxQuantizedVariants, DenseTypes);

TYPED_TEST(DaxQuantizedVariants, MetricsAndCapacityFailure) {
    std::vector<std::string> types{
        "IVF_PQ", "IVF_SQ8", "SCANN", "HNSW_SQ", "HNSW_PQ", "HNSW_PRQ"};
    // IVF RaBitQ has FLOAT32/FP16/BF16 registrations, but no INT8 registration.
    if constexpr (!std::is_same_v<TypeParam, knowhere::int8>) {
        types.push_back("IVF_RABITQ");
        types.push_back("IVF_RABITQ_FASTSCAN");
    }
    for (const auto& metric : {"L2", "IP", "COSINE"}) {
        SCOPED_TRACE(metric);
        CheckMappedVariants<TypeParam>(types, metric);
    }
}

TYPED_TEST(DaxQuantizedVariants, RefinePayloadsAndCapacityFailure) {
    const std::string refine_type =
        std::is_same_v<TypeParam, knowhere::fp16>   ? "fp16"
        : std::is_same_v<TypeParam, knowhere::bf16> ? "bf16"
                                                    : "fp32";
    for (const auto& metric : {"L2", "IP", "COSINE"}) {
        SCOPED_TRACE(metric);
        // IVF's data-mock wrapper converts half inputs to float before build.
        CheckMappedVariants<TypeParam>(
            {"IVF_PQ", "IVF_SQ8"},
            metric,
            {{"refine", true}, {"refine_type", "fp32"}, {"refine_k", 2}});
        CheckMappedVariants<TypeParam>(
            {"HNSW_SQ", "HNSW_PQ", "HNSW_PRQ"},
            metric,
            {{"refine", true}, {"refine_type", refine_type}, {"refine_k", 2}});
    }
}

TEST(DaxVectorVariants, NonMmapFamiliesRemainIneligible) {
    for (const auto& type : {"IVF_FLAT_CC", "IVF_SQ_CC", "HNSW_RABITQ"}) {
        SCOPED_TRACE(type);
        EXPECT_TRUE(knowhere::IndexFactory::Instance()
                        .Create<knowhere::fp32>(type, 8)
                        .has_value());
        EXPECT_FALSE(knowhere::IndexFactory::Instance().FeatureCheck(
            type, knowhere::feature::MMAP));
    }
}
}  // namespace
}  // namespace milvus::index
