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
#include <algorithm>
#include <array>
#include <limits>
#include <memory>
#include <type_traits>
#include <unistd.h>

#include "index/ScalarIndexSort.h"
#include "index/IndexResourceUsage.h"
#include "storage/Util.h"
#include "test_utils/Constants.h"
#include "test_utils/DaxTestUtils.h"

namespace milvus::index {
namespace {
template <typename T>
class DaxScalarMatrix : public ::testing::Test {};
using NumericTypes =
    ::testing::Types<bool, int8_t, int16_t, int32_t, int64_t, float, double>;
TYPED_TEST_SUITE(DaxScalarMatrix, NumericTypes);

template <typename T>
T
Value(size_t i) {
    if constexpr (std::is_same_v<T, bool>) {
        return i % 3 == 0;
    } else {
        const std::array<T, 8> values{std::numeric_limits<T>::lowest(),
                                      std::numeric_limits<T>::max(),
                                      T(-3),
                                      T(-1),
                                      T(0),
                                      T(1),
                                      T(3),
                                      T(7)};
        if constexpr (std::is_floating_point_v<T>) {
            if (i % 11 == 0)
                return T(-0.25);
            if (i % 13 == 0)
                return T(0.5);
        }
        return values[i % values.size()];
    }
}

template <typename T>
void
CheckRows(ScalarIndexSort<T>& loaded,
          size_t n,
          const T* values,
          const bool* valid) {
    ASSERT_EQ(loaded.Count(), n);
    const std::array<T, 2> keys{T(0), T(1)};
    auto in = loaded.In(keys.size(), keys.data());
    auto not_in = loaded.NotIn(keys.size(), keys.data());
    auto nulls = loaded.IsNull();
    auto non_nulls = loaded.IsNotNull();
    const T lower = std::is_same_v<T, bool> ? T(0) : T(-1);
    const T upper = T(1);
    auto closed = loaded.Range(lower, true, upper, true);
    auto open = loaded.Range(lower, false, upper, false);
    for (size_t i = 0; i < n; ++i) {
        const bool matches = values[i] == keys[0] || values[i] == keys[1];
        ASSERT_EQ(in[i], valid[i] && matches) << i;
        ASSERT_EQ(not_in[i], valid[i] && !matches) << i;
        ASSERT_EQ(nulls[i], !valid[i]) << i;
        ASSERT_EQ(non_nulls[i], valid[i]) << i;
        ASSERT_EQ(closed[i],
                  valid[i] && values[i] >= lower && values[i] <= upper)
            << i;
        ASSERT_EQ(open[i], valid[i] && values[i] > lower && values[i] < upper)
            << i;
        const auto value = loaded.Reverse_Lookup(i);
        ASSERT_EQ(value.has_value(), valid[i]) << i;
        if (valid[i])
            ASSERT_EQ(*value, values[i]) << i;
    }
}

TYPED_TEST(DaxScalarMatrix, NullsExtremesAndOwnershipAcrossLoaders) {
    using T = TypeParam;
    constexpr size_t n = 4096;
    auto values = std::make_unique<T[]>(n);
    auto valid = std::make_unique<bool[]>(n);
    for (size_t i = 0; i < n; ++i) values[i] = Value<T>(i);
    storage::StorageConfig storage_config;
    storage_config.storage_type = "local";
    storage_config.root_path = TestLocalPath;
    auto cm = storage::CreateChunkManager(storage_config);
    auto fs = storage::InitArrowFileSystem(storage_config);
    storage::FieldDataMeta field{1, 2, 3, 101};
    field.field_schema.set_nullable(true);
    if constexpr (std::is_same_v<T, bool>)
        field.field_schema.set_data_type(proto::schema::Bool);
    else if constexpr (std::is_same_v<T, float>)
        field.field_schema.set_data_type(proto::schema::Float);
    else if constexpr (std::is_same_v<T, double>)
        field.field_schema.set_data_type(proto::schema::Double);
    else if constexpr (sizeof(T) == 1)
        field.field_schema.set_data_type(proto::schema::Int8);
    else if constexpr (sizeof(T) == 2)
        field.field_schema.set_data_type(proto::schema::Int16);
    else if constexpr (sizeof(T) == 4)
        field.field_schema.set_data_type(proto::schema::Int32);
    else
        field.field_schema.set_data_type(proto::schema::Int64);
    storage::IndexMeta meta{
        3,
        101,
        int64_t(getpid()) * 100 + int64_t(field.field_schema.data_type()),
        1};
    storage::FileManagerContext ctx(field, meta, cm, fs);
    for (int null_mode = 0; null_mode < 3; ++null_mode) {
        SCOPED_TRACE("null_mode=" + std::to_string(null_mode));
        for (size_t i = 0; i < n; ++i)
            valid[i] = null_mode == 0 || (null_mode == 1 && i % 7 != 0);
        ScalarIndexSort<T> built(ctx);
        built.Build(n, values.get(), valid.get());
        auto binary = built.Serialize({});
        auto stats = built.UploadUnified({});
        for (int loader = 0; loader < 3; ++loader) {
            ctx.use_async_load = loader == 2;
            for (int mode = 0; mode < 3; ++mode) {
                SCOPED_TRACE("loader=" + std::to_string(loader) +
                             ",mode=" + std::to_string(mode));
                test::DaxTestRegion region;
                Config config{{INDEX_FILES, stats->GetIndexFiles()},
                              {ENABLE_MMAP, mode != 2}};
                {
                    ScalarIndexSort<T> loaded(ctx);
                    loaded.SetMmapStorage(
                        std::make_shared<storage::IndexMmapStorage>(
                            mode == 0 ? nullptr : region.allocator));
                    const auto usage = ClassifyIndexLoadResource(
                        LoadResourceRequest{2048, 4096, 1024,
                                            mode == 2 ? 0UL : 4096UL, false},
                        mode != 0, mode != 2);
                    loaded.SetLoadResourceUsage(usage.resident,
                                                usage.file_bytes_if_retained);
                    if (loader == 0)
                        loaded.Load(binary, config);
                    else
                        loaded.LoadUnified(config);
                    CheckRows(loaded, n, values.get(), valid.get());
                    EXPECT_EQ(loaded.CellByteSize().memory_bytes, 1024);
                    EXPECT_EQ(loaded.CellByteSize().file_bytes,
                              mode == 0 ? 4096 : 0);
                    EXPECT_EQ(loaded.CellByteSize().dax_bytes,
                              loaded.DaxByteSize());
                    if (mode == 1) {
                        EXPECT_GT(region.allocator->Usage().allocated, 0);
                        EXPECT_TRUE(region.Contains(loaded.begin()));
                    } else {
                        EXPECT_EQ(region.allocator->Usage().allocated, 0);
                        EXPECT_FALSE(region.Contains(loaded.begin()));
                    }
                }
                EXPECT_EQ(region.allocator->Usage().allocated, 0);
                EXPECT_EQ(region.allocator->Usage().reserved, 0);
            }
            if (null_mode == 0) {
                SCOPED_TRACE("capacity loader=" + std::to_string(loader));
                test::DaxTestRegion small(8192);
                auto survivor = small.allocator->Allocate(4096);
                auto* bytes = static_cast<uint8_t*>(survivor.data());
                std::fill_n(bytes, 4096, uint8_t{0x5a});
                {
                    ScalarIndexSort<T> failed(ctx);
                    failed.SetMmapStorage(
                        std::make_shared<storage::IndexMmapStorage>(
                            small.allocator));
                    Config config{{INDEX_FILES, stats->GetIndexFiles()},
                                  {ENABLE_MMAP, true}};
                    try {
                        if (loader == 0)
                            failed.Load(binary, config);
                        else
                            failed.LoadUnified(config);
                        FAIL() << "expected typed capacity failure";
                    } catch (const SegcoreError& error) {
                        EXPECT_EQ(error.get_error_code(), InsufficientResource);
                    }
                }
                EXPECT_EQ(small.allocator->Usage().allocated, 4096);
                EXPECT_EQ(small.allocator->Usage().reserved, 0);
                EXPECT_TRUE(std::all_of(
                    bytes, bytes + 4096, [](uint8_t x) { return x == 0x5a; }));
                survivor = {};
                EXPECT_EQ(small.allocator->Usage().allocated, 0);
            }
        }
    }
}
}  // namespace
}  // namespace milvus::index
