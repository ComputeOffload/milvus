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
#include <arrow/api.h>
#include <cstring>

#include "common/ChunkWriter.h"
#include "storage/Util.h"
#include "test_utils/DaxTestUtils.h"

namespace milvus {
namespace {
void
CompareFormat(const FieldMeta& meta, const arrow::ArrayVector& arrays) {
    test::DaxTestRegion region;
    auto normalized = storage::NormalizeArrowForChunkWriter(arrays, meta);
    auto host = create_chunk_buffer(meta, normalized, false);
    {
        auto dax = create_chunk_buffer(meta,
                                       normalized,
                                       false,
                                       "",
                                       proto::common::LoadPriority::HIGH,
                                       MmapChunkWritebackMode::Disabled,
                                       region.allocator);
        ASSERT_EQ(dax.size, host.size);
        ASSERT_EQ(dax.row_nums, host.row_nums);
        size_t comparable_bytes = dax.size;
        if (meta.get_data_type() == DataType::VECTOR_ARRAY) {
            // Padding is unspecified and must not affect the comparison.
            ASSERT_GE(comparable_bytes, MMAP_ARRAY_PADDING);
            comparable_bytes -= MMAP_ARRAY_PADDING;
            std::memset(host.data + comparable_bytes, 0x11, MMAP_ARRAY_PADDING);
            std::memset(dax.data + comparable_bytes, 0x77, MMAP_ARRAY_PADDING);
        }
        if (dax.size) {
            ASSERT_TRUE(region.Contains(dax.data));
            ASSERT_GT(region.allocator->Usage().allocated, 0);
        }
        auto chunk = make_chunk_from_buffer(meta, dax, 0);
        EXPECT_EQ(chunk->RawData(), dax.data);
        EXPECT_EQ(chunk->RowNums(), host.row_nums);
        const auto allocated = region.allocator->Usage().allocated;
        dax = {};
        ASSERT_EQ(region.allocator->Usage().allocated, allocated);
        if (comparable_bytes) {
            EXPECT_EQ(memcmp(chunk->RawData(), host.data, comparable_bytes), 0);
        }
    }
    EXPECT_EQ(region.allocator->Usage().allocated, 0);
}

template <typename Builder, typename T>
void
ScalarFormat(DataType type, T value) {
    Builder builder;
    ASSERT_TRUE(builder.Append(value).ok());
    ASSERT_TRUE(builder.AppendNull().ok());
    ASSERT_TRUE(builder.Append(value).ok());
    auto data = builder.Finish().ValueOrDie();
    FieldMeta meta(FieldName("field"), FieldId(101), type, true, std::nullopt);
    CompareFormat(meta, {data->Slice(1, 2), data->Slice(0, 1)});
}

TEST(DaxFieldFormats, AllFixedScalarsAndTimestamp) {
    ScalarFormat<arrow::BooleanBuilder>(DataType::BOOL, true);
    ScalarFormat<arrow::Int8Builder>(DataType::INT8, int8_t{-127});
    ScalarFormat<arrow::Int16Builder>(DataType::INT16, int16_t{-32000});
    ScalarFormat<arrow::Int32Builder>(DataType::INT32, int32_t{-1234567});
    ScalarFormat<arrow::Int64Builder>(DataType::INT64, int64_t{-123456789123});
    ScalarFormat<arrow::FloatBuilder>(DataType::FLOAT, -1.25f);
    ScalarFormat<arrow::DoubleBuilder>(DataType::DOUBLE, 1.25e100);
    ScalarFormat<arrow::Int64Builder>(DataType::TIMESTAMPTZ,
                                      int64_t{123456789123});
}

TEST(DaxFieldFormats, BinaryHalfBfloatAndInt8Vectors) {
    for (auto type : {DataType::VECTOR_BINARY,
                      DataType::VECTOR_FLOAT16,
                      DataType::VECTOR_BFLOAT16,
                      DataType::VECTOR_INT8}) {
        const int64_t dim = 16;
        auto bytes = type == DataType::VECTOR_BINARY ? 2
                     : type == DataType::VECTOR_INT8 ? 16
                                                     : 32;
        arrow::FixedSizeBinaryBuilder builder(arrow::fixed_size_binary(bytes));
        std::vector<uint8_t> data(bytes, 0x39);
        ASSERT_TRUE(builder.Append(data.data()).ok());
        ASSERT_TRUE(builder.AppendNull().ok());
        ASSERT_TRUE(builder.Append(data.data()).ok());
        auto array = builder.Finish().ValueOrDie();
        FieldMeta meta(FieldName("vector"),
                       FieldId(102),
                       type,
                       dim,
                       std::nullopt,
                       true,
                       std::nullopt);
        CompareFormat(meta, {array->Slice(1, 2), array->Slice(0, 1)});
    }
}

TEST(DaxFieldFormats, SparseNullAndEmptyRows) {
    knowhere::sparse::SparseRow<float> row(2);
    row.set_at(0, 3, 1.25f);
    row.set_at(1, 100, -0.5f);
    arrow::BinaryBuilder builder;
    ASSERT_TRUE(builder
                    .Append(static_cast<const uint8_t*>(row.data()),
                            row.data_byte_size())
                    .ok());
    ASSERT_TRUE(builder.AppendNull().ok());
    ASSERT_TRUE(builder.Append("").ok());
    auto array = builder.Finish().ValueOrDie();
    FieldMeta meta(FieldName("sparse"),
                   FieldId(103),
                   DataType::VECTOR_SPARSE_U32_F32,
                   0,
                   std::nullopt,
                   true,
                   std::nullopt);
    CompareFormat(meta, {array->Slice(1, 2), array->Slice(0, 1)});
}

TEST(DaxFieldFormats, GeometryAndNumericArray) {
    arrow::BinaryBuilder geometry;
    // WKB POINT(1 2), little endian.
    const uint8_t point[] = {1,   1,  0, 0, 0, 0, 0, 0, 0, 0, 0,
                             240, 63, 0, 0, 0, 0, 0, 0, 0, 64};
    ASSERT_TRUE(geometry.Append(point, sizeof(point)).ok());
    ASSERT_TRUE(geometry.AppendNull().ok());
    CompareFormat(FieldMeta(FieldName("geo"),
                            FieldId(104),
                            DataType::GEOMETRY,
                            true,
                            std::nullopt),
                  {geometry.Finish().ValueOrDie()});
    proto::schema::ScalarField row;
    row.mutable_long_data()->add_data(-1);
    row.mutable_long_data()->add_data(42);
    arrow::BinaryBuilder arrays;
    ASSERT_TRUE(arrays.Append(row.SerializeAsString()).ok());
    ASSERT_TRUE(arrays.AppendNull().ok());
    row.mutable_long_data()->clear_data();
    ASSERT_TRUE(arrays.Append(row.SerializeAsString()).ok());
    CompareFormat(FieldMeta(FieldName("array"),
                            FieldId(105),
                            DataType::ARRAY,
                            DataType::INT64,
                            true,
                            false,
                            std::nullopt),
                  {arrays.Finish().ValueOrDie()});
}

TEST(DaxFieldFormats, VectorArraySlicesAndEmptyLists) {
    for (auto element : {DataType::VECTOR_FLOAT,
                         DataType::VECTOR_FLOAT16,
                         DataType::VECTOR_BFLOAT16,
                         DataType::VECTOR_INT8,
                         DataType::VECTOR_BINARY}) {
        const int64_t dim = 16;
        auto bytes = element == DataType::VECTOR_BINARY  ? 2
                     : element == DataType::VECTOR_INT8  ? 16
                     : element == DataType::VECTOR_FLOAT ? 64
                                                         : 32;
        auto values = std::make_shared<arrow::FixedSizeBinaryBuilder>(
            arrow::fixed_size_binary(bytes));
        arrow::ListBuilder lists(arrow::default_memory_pool(), values);
        std::vector<uint8_t> value(bytes, 0x31);
        for (int count : {3, 0, 2}) {
            ASSERT_TRUE(lists.Append().ok());
            for (int i = 0; i < count; ++i)
                ASSERT_TRUE(values->Append(value.data()).ok());
        }
        auto array = lists.Finish().ValueOrDie();
        FieldMeta meta(FieldName("embeddings"),
                       FieldId(106),
                       DataType::VECTOR_ARRAY,
                       element,
                       dim,
                       std::nullopt,
                       false,
                       false);
        CompareFormat(meta, {array->Slice(1, 2), array->Slice(0, 1)});
    }
}
}  // namespace
}  // namespace milvus
