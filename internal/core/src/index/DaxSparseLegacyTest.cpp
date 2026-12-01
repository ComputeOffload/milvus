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
#include "storage/DeviceDaxProvider.h"
#include "test_utils/DaxTestUtils.h"

namespace milvus::index {
namespace {
struct MappingEvent {
    std::string path;
    void* data;
    size_t size;
    std::weak_ptr<void> owner;
};
class RecordingProvider : public knowhere::MmapProvider {
 public:
    explicit RecordingProvider(
        std::shared_ptr<storage::DaxRegionManager> allocator)
        : delegate(MakeKnowhereMmapProvider(
              std::make_shared<storage::IndexMmapStorage>(allocator))) {
    }
    explicit RecordingProvider(
        std::shared_ptr<storage::IndexMmapStorage> storage)
        : delegate(MakeKnowhereMmapProvider(std::move(storage))) {
    }
    knowhere::MappedMemory
    MapFile(const std::string& path) override {
        ++attempts;
        auto result = delegate->MapFile(path);
        events.push_back({path, result.data, result.size, result.owner});
        return result;
    }
    knowhere::MappedMemory
    Allocate(size_t bytes) override {
        ++attempts;
        auto result = delegate->Allocate(bytes);
        events.push_back({"allocate", result.data, result.size, result.owner});
        return result;
    }
    std::shared_ptr<KnowhereMmapProvider> delegate;
    std::vector<MappingEvent> events;
    size_t attempts = 0;
};
struct LegacyCase {
    int version;
    std::string type, algo, metric;
    bool negative_rows;
};
std::vector<LegacyCase>
Cases() {
    std::vector<LegacyCase> result;
    for (int version : {0, 7})
        for (const std::string type : {"SPARSE_INVERTED_INDEX", "SPARSE_WAND"})
            for (const std::string algo : {"DAAT_MAXSCORE", "BLOCK_MAX_WAND"})
                for (const std::string metric : {"IP", "BM25"})
                    for (bool negative : {false, true})
                        result.push_back(
                            {version, type, algo, metric, negative});
    return result;
}
class DaxSparseLegacy : public ::testing::TestWithParam<LegacyCase> {
 protected:
    static constexpr size_t count = 512;
    std::string directory, path;
    knowhere::Json config;
    std::vector<knowhere::sparse::SparseRow<float>> rows;
    knowhere::sparse::SparseRow<float> query{1};
    knowhere::DataSetPtr queries;
    knowhere::BinarySet binary;
    std::vector<uint8_t> original;
    auto
    Create() {
        return knowhere::IndexFactory::Instance()
            .Create<knowhere::sparse_u32_f32>(GetParam().type,
                                              GetParam().version)
            .value();
    }
    void
    Write(const std::vector<uint8_t>& bytes) {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        ASSERT_TRUE(f.good());
    }
    knowhere::BinarySet
    Binary(const std::vector<uint8_t>& bytes) {
        knowhere::BinarySet result;
        auto copy = std::shared_ptr<uint8_t[]>(new uint8_t[bytes.size()]);
        std::memcpy(copy.get(), bytes.data(), bytes.size());
        result.Append(GetParam().type, copy, bytes.size());
        return result;
    }
    void
    SetUp() override {
        char tmp[] = "/tmp/dax-sparse-legacy-XXXXXX";
        ASSERT_NE(mkdtemp(tmp), nullptr);
        directory = tmp;
        path = directory + "/index";
        const auto& c = GetParam();
        config = {{"metric_type", c.metric},
                  {"k", 5},
                  {"inverted_index_algo", c.algo},
                  {"block_max_block_size", 64},
                  {"bm25_k1", 1.2f},
                  {"bm25_b", 0.75f},
                  {"bm25_avgdl", 256.0f},
                  {"enable_mmap", true}};
        for (size_t i = 0; i < count; ++i) {
            rows.emplace_back(i % 17 == 16 ? 0 : 3);
            if (rows.back().size()) {
                rows.back().set_at(0, 1, static_cast<float>(count - i));
                rows.back().set_at(1, 2, 2.0f);
                rows.back().set_at(2, 3, 1.0f);
            }
        }
        auto data = knowhere::GenDataSet(count, 4, rows.data());
        data->SetIsSparse(true);
        auto built = Create();
        ASSERT_EQ(built.Build(data, config), knowhere::Status::success);
        ASSERT_EQ(built.Serialize(binary), knowhere::Status::success);
        auto payload = binary.GetByName(built.Type());
        ASSERT_NE(payload, nullptr);
        original.assign(payload->data.get(),
                        payload->data.get() + payload->size);
        int64_t encoded_rows = 0;
        std::memcpy(&encoded_rows, original.data(), sizeof(encoded_rows));
        ASSERT_EQ(std::abs(encoded_rows),
                  count);
        encoded_rows = c.negative_rows ? -int64_t(count) : int64_t(count);
        std::memcpy(original.data(), &encoded_rows, sizeof(encoded_rows));
        binary = Binary(original);
        Write(original);
        query.set_at(0, 1, 1.0f);
        queries = knowhere::GenDataSet(1, 4, &query);
        queries->SetIsSparse(true);
    }
    void
    TearDown() override {
        std::filesystem::remove_all(directory);
    }
    void
    Check(knowhere::Index<knowhere::IndexNode>& index) {
        std::vector<uint8_t> mask(count / 8, 0);
        mask[0] = mask[1] = 0xff;
        knowhere::BitsetView filter(mask.data(), count, 16);
        for (bool filtered : {false, true}) {
            auto result = index.Search(
                queries, config, filtered ? filter : knowhere::BitsetView{});
            ASSERT_TRUE(result.has_value());
            size_t id = filtered ? 16 : 0;
            for (int rank = 0; rank < 5; ++rank, ++id) {
                while (id % 17 == 16) ++id;
                EXPECT_EQ(result.value()->GetIds()[rank], id);
                const float tf = count - id;
                const float expected =
                    GetParam().metric == "IP"
                        ? tf
                        : tf * 2.2f /
                              (tf +
                               1.2f * (0.25f + 0.75f * (tf + 3.0f) / 256.0f));
                EXPECT_NEAR(
                    result.value()->GetDistance()[rank], expected, 1e-5);
            }
        }
    }
};
TEST_P(DaxSparseLegacy, RebuildWithoutSourceOrSupplementFiles) {
    test::DaxTestRegion region;
    auto storage =
        std::make_shared<storage::IndexMmapStorage>(region.allocator);
    const std::string name = "/proc/milvus-dax-fileless-sparse/index";
    auto memory = storage->CreatePayload(name, original.size());
    memcpy(memory.data(), original.data(), original.size());
    auto provider = std::make_shared<RecordingProvider>(storage);
    {
        auto loaded = Create();
        ASSERT_EQ(loaded.DeserializeFromFile(name, config, provider),
                  knowhere::Status::success);
        provider->delegate->RethrowFailure();
        storage->ClearPayloads();
        memory = {};
        Check(loaded);
        EXPECT_FALSE(std::filesystem::exists(name));
        ASSERT_GT(region.allocator->Usage().allocated, 0);
    }
    EXPECT_EQ(region.allocator->Usage().allocated, 0);
    EXPECT_EQ(region.allocator->Usage().reserved, 0);
}

TEST_P(DaxSparseLegacy, RebuildOwnersAndPartialCapacityFailure) {
    std::vector<MappingEvent> mappings;
    for (int mode : {0, 1, 2}) {
        SCOPED_TRACE(mode);
        test::DaxTestRegion region;
        {
            auto loaded = Create();
            auto provider =
                std::make_shared<RecordingProvider>(region.allocator);
            auto cfg = config;
            cfg["enable_mmap"] = mode != 2;
            ASSERT_EQ(mode == 2
                          ? loaded.Deserialize(binary, cfg)
                          : loaded.DeserializeFromFile(
                                path, cfg, mode == 1 ? provider : nullptr),
                      knowhere::Status::success);
            if (mode == 1) {
                provider->delegate->RethrowFailure();
                mappings = provider->events;
                ASSERT_EQ(mappings.size(),
                          GetParam().algo == "BLOCK_MAX_WAND" ? 3 : 2);
                EXPECT_TRUE(
                    mappings[0]
                        .owner
                        .expired());
                size_t live_payload = 0;
                for (size_t i = 1; i < mappings.size(); ++i) {
                    EXPECT_FALSE(mappings[i].owner.expired());
                    EXPECT_TRUE(region.Contains(mappings[i].data));
                    live_payload += mappings[i].size;
                }
                EXPECT_EQ(region.allocator->Usage().allocated_payload,
                          live_payload);
            } else
                EXPECT_EQ(region.allocator->Usage().allocated, 0);
            provider.reset();
            Check(loaded);
            if (mode == 1 && GetParam().metric == "IP" &&
                GetParam().algo == "DAAT_MAXSCORE") {
                size_t offsets[4];
                std::memcpy(offsets, mappings[1].data, sizeof(offsets));
                ASSERT_EQ(offsets[0], 0);
                size_t value_offset =
                    sizeof(offsets) + offsets[3] * sizeof(uint32_t);
                // Dimension-to-posting order is internal; locate the unique
                // original score instead of assuming dimension 1 comes first.
                size_t posting = 0;
                for (; posting < offsets[3]; ++posting) {
                    float value;
                    std::memcpy(&value,
                                static_cast<uint8_t*>(mappings[1].data) +
                                    value_offset + posting * sizeof(float),
                                sizeof(float));
                    if (value == count)
                        break;
                }
                ASSERT_LT(posting, offsets[3]);
                value_offset += posting * sizeof(float);
                ASSERT_LE(value_offset + sizeof(float), mappings[1].size);
                auto* address =
                    static_cast<uint8_t*>(mappings[1].data) + value_offset;
                float before, changed = 2048;
                std::memcpy(&before, address, sizeof(float));
                ASSERT_FLOAT_EQ(before, count);
                std::memcpy(address, &changed, sizeof(float));
                auto result = loaded.Search(queries, config, nullptr);
                std::memcpy(address, &before, sizeof(float));
                ASSERT_TRUE(result.has_value());
                EXPECT_EQ(result.value()->GetIds()[0], 0);
                EXPECT_FLOAT_EQ(result.value()->GetDistance()[0], changed);
            }
        }
        EXPECT_EQ(region.allocator->Usage().allocated, 0);
        EXPECT_EQ(region.allocator->Usage().reserved, 0);
        for (auto& m : mappings) EXPECT_TRUE(m.owner.expired());
    }
    size_t prefix = 0;
    for (size_t fail_at = 0; fail_at < mappings.size(); ++fail_at) {
        SCOPED_TRACE(fail_at);
        test::DaxTestRegion region(4096 + prefix);
        {
            auto unrelated = region.allocator->Allocate(4096, 4096);
            unrelated.data()[0] = 91;
            auto provider =
                std::make_shared<RecordingProvider>(region.allocator);
            {
                auto failed = Create();
                EXPECT_NE(failed.DeserializeFromFile(path, config, provider),
                          knowhere::Status::success);
                EXPECT_EQ(provider->attempts, fail_at + 1);
                try {
                    provider->delegate->RethrowFailure();
                    FAIL() << "capacity error lost";
                } catch (const SegcoreError& e) {
                    EXPECT_EQ(e.get_error_code(), InsufficientResource);
                }
            }
            EXPECT_EQ(region.allocator->Usage().allocated, 4096);
            EXPECT_EQ(region.allocator->Usage().reserved, 0);
            EXPECT_EQ(unrelated.data()[0], 91);
            for (auto& m : provider->events) EXPECT_TRUE(m.owner.expired());
        }
        EXPECT_EQ(region.allocator->Usage().allocated, 0);
        prefix += (mappings[fail_at].size + 4095) / 4096 * 4096;
    }
}
TEST_P(DaxSparseLegacy, IndependentLegacyLayout) {
    std::vector<uint8_t> bytes;
    auto append = [&](const auto value) {
        const auto* data = reinterpret_cast<const uint8_t*>(&value);
        bytes.insert(bytes.end(), data, data + sizeof(value));
    };
    append(GetParam().negative_rows ? -int64_t(count) : int64_t(count));
    append(size_t{4});
    append(0.0f);
    for (size_t i = 0; i < count; ++i) {
        append(size_t{i % 17 == 16 ? 0u : 3u});
        if (i % 17 != 16) {
            append(uint32_t{1});
            append(float(count - i));
            append(uint32_t{2});
            append(2.0f);
            append(uint32_t{3});
            append(1.0f);
        }
    }
    Write(bytes);
    test::DaxTestRegion region;
    {
        auto loaded = Create();
        auto provider = std::make_shared<RecordingProvider>(region.allocator);
        ASSERT_EQ(loaded.DeserializeFromFile(path, config, provider),
                  knowhere::Status::success);
        ASSERT_GE(provider->events.size(), 2);
        provider.reset();
        Check(loaded);
    }
    EXPECT_EQ(region.allocator->Usage().allocated, 0);
    EXPECT_EQ(region.allocator->Usage().reserved, 0);
}
TEST(DaxSparseLegacyHardware, RealDeviceRawRebuild) {
    const char* device = std::getenv("MILVUS_TEST_DAX_DEVICE");
    if (!device || !*device)
        GTEST_SKIP() << "requires exclusive scratch DAX";
    storage::DeviceDaxProvider provider;
    auto region = provider.Open(device);
    const auto begin = reinterpret_cast<uintptr_t>(region.memory.data());
    const auto size = region.memory.size();
    auto allocator =
        std::make_shared<storage::DaxRegionManager>(std::move(region));
    std::vector<uint8_t> bytes;
    auto append = [&](const auto value) {
        const auto* data = reinterpret_cast<const uint8_t*>(&value);
        bytes.insert(bytes.end(), data, data + sizeof(value));
    };
    append(int64_t{-128});
    append(size_t{4});
    append(0.0f);
    for (int i = 0; i < 128; ++i) {
        append(size_t{1});
        append(uint32_t{1});
        append(float(128 - i));
    }
    char tmp[] = "/tmp/dax-raw-device-XXXXXX";
    ASSERT_NE(mkdtemp(tmp), nullptr);
    struct Cleanup {
        std::string path;
        ~Cleanup() {
            std::filesystem::remove_all(path);
        }
    } cleanup{tmp};
    const auto path = std::string(tmp) + "/index";
    {
        std::ofstream f(path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    }
    for (int reload = 0; reload < 2; ++reload) {
        {
            auto loaded = knowhere::IndexFactory::Instance()
                              .Create<knowhere::sparse_u32_f32>(
                                  "SPARSE_INVERTED_INDEX", 7)
                              .value();
            auto storage =
                std::make_shared<storage::IndexMmapStorage>(allocator);
            const auto source =
                reload == 0 ? path : "/proc/milvus-fileless-sparse-hardware";
            if (reload != 0) {
                auto payload = storage->CreatePayload(source, bytes.size());
                memcpy(payload.data(), bytes.data(), bytes.size());
            }
            auto adapter = std::make_shared<RecordingProvider>(storage);
            knowhere::Json config{{"metric_type", "IP"},
                                  {"k", 5},
                                  {"inverted_index_algo", "BLOCK_MAX_WAND"},
                                  {"block_max_block_size", 64},
                                  {"enable_mmap", true}};
            ASSERT_EQ(loaded.DeserializeFromFile(source, config, adapter),
                      knowhere::Status::success);
            storage->ClearPayloads();
            ASSERT_EQ(adapter->events.size(), 3);
            EXPECT_TRUE(adapter->events[0].owner.expired());
            for (size_t i = 1; i < adapter->events.size(); ++i) {
                const auto address =
                    reinterpret_cast<uintptr_t>(adapter->events[i].data);
                ASSERT_GE(address, begin);
                ASSERT_LT(address - begin, size);
                EXPECT_FALSE(adapter->events[i].owner.expired());
            }
            adapter.reset();
            knowhere::sparse::SparseRow<float> row(1);
            row.set_at(0, 1, 1.0f);
            auto query = knowhere::GenDataSet(1, 4, &row);
            query->SetIsSparse(true);
            auto result = loaded.Search(query, config, nullptr);
            ASSERT_TRUE(result.has_value());
            for (int i = 0; i < 5; ++i) {
                EXPECT_EQ(result.value()->GetIds()[i], i);
                EXPECT_FLOAT_EQ(result.value()->GetDistance()[i], 128 - i);
            }
        }
        EXPECT_EQ(allocator->Usage().allocated, 0);
        EXPECT_EQ(allocator->Usage().reserved, 0);
    }
}
INSTANTIATE_TEST_SUITE_P(Supported,
                         DaxSparseLegacy,
                         ::testing::ValuesIn(Cases()),
                         [](const ::testing::TestParamInfo<LegacyCase>& info) {
                             const auto& c = info.param;
                             return "V" + std::to_string(c.version) + "_" +
                                    c.type + "_" + c.algo + "_" + c.metric +
                                    (c.negative_rows ? "_negative"
                                                     : "_positive");
                         });
}  // namespace
}  // namespace milvus::index
