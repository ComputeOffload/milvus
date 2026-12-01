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
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <unistd.h>

#include "index/KnowhereMmapProvider.h"
#include "index/ScalarIndexSort.h"
#include "knowhere/index/index_factory.h"
#include "storage/DeviceDaxProvider.h"
#include "tantivy-wrapper.h"

namespace milvus::index {
namespace {
TEST(DaxHardwareIndex, ScalarVectorAndTantivySearchAndRestore) {
    const char* device = std::getenv("MILVUS_TEST_DAX_DEVICE");
    if (!device || !*device)
        GTEST_SKIP() << "requires an exclusive scratch DAX device";
    constexpr size_t bytes = 16 * 1024 * 1024;
    storage::DeviceDaxProvider provider;
    auto full = provider.Open(device);
    ASSERT_GE(full.memory.size(), bytes);
    struct Backup {
        storage::MmapMemoryView memory;
        std::vector<uint8_t> saved;
        bool restored = false;
        void
        Restore() {
            if (!restored) {
                std::memcpy(memory.data(), saved.data(), saved.size());
                restored = true;
            }
        }
        ~Backup() {
            Restore();
        }
    } backup{full.memory, {full.memory.data(), full.memory.data() + bytes}};
    auto owner = std::make_shared<storage::MmapMemoryView>(full.memory);
    storage::MmapMemoryView bounded(
        owner, full.memory.data(), bytes, bytes, storage::MmapBackendKind::Dax);
    auto allocator = std::make_shared<storage::DaxRegionManager>(
        storage::MmapRegion{std::move(bounded), full.alignment});
    auto mapping = std::make_shared<storage::IndexMmapStorage>(allocator);
    char directory[] = "/tmp/dax-hardware-index-XXXXXX";
    ASSERT_NE(mkdtemp(directory), nullptr);
    struct Cleanup {
        std::string path;
        ~Cleanup() {
            std::filesystem::remove_all(path);
        }
    } cleanup{directory};
    {
        const int64_t values[] = {7, 10, 7, 20, 30};
        ScalarIndexSort<int64_t> built, loaded;
        built.Build(5, values);
        loaded.SetMmapStorage(mapping);
        loaded.Load(built.Serialize({}), {{ENABLE_MMAP, true}});
        auto pointer = reinterpret_cast<uintptr_t>(loaded.begin());
        auto base = reinterpret_cast<uintptr_t>(full.memory.data());
        ASSERT_GE(pointer, base);
        ASSERT_LT(pointer - base, bytes);
        EXPECT_EQ(loaded.In(1, values).count(), 2);
        EXPECT_EQ(loaded.Reverse_Lookup(3), 20);
    }
    EXPECT_EQ(allocator->Usage().allocated, 0);
    {
        constexpr size_t rows = 256, dim = 8;
        std::vector<float> values(rows * dim);
        for (size_t i = 0; i < values.size(); ++i) values[i] = i * 0.01f;
        auto dataset = knowhere::GenDataSet(rows, dim, values.data());
        auto query = knowhere::GenDataSet(1, dim, values.data());
        knowhere::Json config{{"dim", dim},
                              {"metric_type", "L2"},
                              {"k", 1},
                              {"nlist", 4},
                              {"nprobe", 4},
                              {"enable_mmap", true}};
        for (const std::string type : {"FLAT", "IVF_FLAT"}) {
            SCOPED_TRACE(type);
            {
                auto create = [&] {
                    return knowhere::IndexFactory::Instance()
                        .Create<knowhere::fp32>(type, 8)
                        .value();
                };
                auto built = create();
                ASSERT_EQ(built.Build(dataset, config),
                          knowhere::Status::success);
                knowhere::BinarySet binary;
                ASSERT_EQ(built.Serialize(binary), knowhere::Status::success);
                auto payload = binary.GetByName(built.Type());
                const auto path = std::string(directory) + "/" + type;
                {
                    std::ofstream file(path, std::ios::binary);
                    file.write(
                        reinterpret_cast<const char*>(payload->data.get()),
                        payload->size);
                }
                auto loaded = create();
                auto adapter = MakeKnowhereMmapProvider(mapping);
                ASSERT_EQ(loaded.DeserializeFromFile(path, config, adapter),
                          knowhere::Status::success);
                adapter->RethrowFailure();
                ASSERT_GT(allocator->Usage().allocated, 0);
                auto result = loaded.Search(query, config, nullptr);
                ASSERT_TRUE(result.has_value());
                EXPECT_EQ(result.value()->GetIds()[0], 0);
                EXPECT_FLOAT_EQ(result.value()->GetDistance()[0], 0);
            }
            EXPECT_EQ(allocator->Usage().allocated, 0);
        }
    }
    {
        const auto path = std::string(directory) + "/tantivy";
        std::filesystem::create_directories(path);
        {
            tantivy::TantivyIndexWrapper writer("value",
                                                TantivyDataType::I64,
                                                path.c_str(),
                                                7,
                                                false,
                                                false,
                                                1,
                                                16 * 1024 * 1024);
            const int64_t values[] = {7, 10, 7, 20, 30};
            writer.add_data(values, 5, 0);
            writer.finish();
        }
        const auto collect =
            [](void* output, const uint32_t* ids, uintptr_t count) {
                auto& result = *static_cast<std::vector<uint32_t>*>(output);
                result.insert(result.end(), ids, ids + count);
            };
        tantivy::TantivyIndexWrapper reader(
            path.c_str(), true, collect, mapping);
        ASSERT_GT(allocator->Usage().allocated, 0);
        const int64_t key = 7;
        std::vector<uint32_t> result;
        reader.terms_query(&key, 1, &result);
        std::sort(result.begin(), result.end());
        EXPECT_EQ(result, (std::vector<uint32_t>{0, 2}));
        reader.reload();
        EXPECT_EQ(reader.count(), 5);
    }
    EXPECT_EQ(allocator->Usage().allocated, 0);
    EXPECT_EQ(allocator->Usage().reserved, 0);
    mapping.reset();
    allocator.reset();
    owner.reset();
    backup.Restore();
    EXPECT_EQ(std::memcmp(full.memory.data(), backup.saved.data(), bytes), 0);
    backup.memory = {};
    full = {};
    auto reopened = provider.Open(device);
    EXPECT_EQ(std::memcmp(reopened.memory.data(), backup.saved.data(), bytes),
              0);
    std::cout << "DAX index hardware: scalar/FLAT/IVF_FLAT/Tantivy search; "
                 "allocated/reserved=0; restored/reopened first "
              << bytes << " bytes\n";
}
}  // namespace
}  // namespace milvus::index
