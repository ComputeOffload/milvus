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

#include <arrow/api.h>
#include <gtest/gtest.h>
#include <cstdlib>
#include <cstring>
#include <future>
#include <filesystem>
#include <limits>
#include <type_traits>
#include <cerrno>

#include "common/ChunkWriter.h"
#include "storage/DeviceDaxProvider.h"
#include "storage/Util.h"

namespace milvus {
namespace {
using storage::DaxRegionManager;
using storage::MmapBackendKind;
using storage::MmapMemoryView;

static_assert(!std::is_copy_constructible_v<DaxChunkTarget>);
static_assert(!std::is_copy_assignable_v<DaxChunkTarget>);
static_assert(!std::is_move_constructible_v<DaxChunkTarget>);

std::shared_ptr<DaxRegionManager>
Allocator(size_t bytes = 65536) {
    auto* data = static_cast<uint8_t*>(std::aligned_alloc(4096, bytes));
    if (!data) {
        throw std::bad_alloc();
    }
    return std::make_shared<DaxRegionManager>(storage::MmapRegion{
        MmapMemoryView(std::shared_ptr<void>(data, std::free),
                       data,
                       bytes,
                       bytes,
                       MmapBackendKind::Dax),
        4096});
}

FieldMeta
ScalarMeta() {
    return {
        FieldName("value"), FieldId(100), DataType::INT64, true, std::nullopt};
}

arrow::ArrayVector
ScalarArray() {
    arrow::Int64Builder builder;
    EXPECT_TRUE(builder.AppendValues({999, 11, 22, 33, 44}).ok());
    EXPECT_TRUE(builder.AppendNull().ok());
    EXPECT_TRUE(builder.Append(66).ok());
    auto array = builder.Finish().ValueOrDie();
    return {array->Slice(1, 3), array->Slice(4, 3)};
}

ChunkBuffer
DaxBuffer(const FieldMeta& meta,
          const arrow::ArrayVector& arrays,
          const std::shared_ptr<DaxRegionManager>& allocator) {
    return create_chunk_buffer(meta,
                               arrays,
                               false,
                               "",
                               proto::common::LoadPriority::HIGH,
                               MmapChunkWritebackMode::Disabled,
                               allocator);
}

void
CheckScalarLifetime(const std::shared_ptr<DaxRegionManager>& allocator) {
    auto meta = ScalarMeta();
    auto arrays = ScalarArray();
    auto buffer = DaxBuffer(meta, arrays, allocator);
    auto original_address = buffer.data;
    ASSERT_TRUE(buffer.guard->is_dax_backed());
    ASSERT_FALSE(buffer.guard->is_file_backed());
    auto query = make_chunk_from_buffer(meta, buffer, 0);
    auto second_query = make_chunk_from_buffer(meta, buffer, 0);
    buffer = {};
    ASSERT_EQ(query->RowNums(), 6);
    ASSERT_EQ(allocator->Usage().allocated, 4096);
    for (int row = 0; row < 6; ++row) {
        ASSERT_EQ(query->isValid(row), row != 4);
        if (row != 4) {
            int64_t actual;
            std::memcpy(&actual, query->ValueAt(row), sizeof(actual));
            EXPECT_EQ(actual, (row + 1) * 11);
        }
    }
    auto replacement = DaxBuffer(meta, arrays, allocator);
    EXPECT_NE(replacement.data, original_address);
    query.reset();
    EXPECT_EQ(allocator->Usage().allocated, 8192);
    second_query.reset();
    EXPECT_EQ(allocator->Usage().allocated, 4096);
    auto reloaded = DaxBuffer(meta, arrays, allocator);
    EXPECT_EQ(reloaded.data, original_address);
    reloaded = {};
    replacement = {};
    EXPECT_EQ(allocator->Usage().allocated, 0);
    EXPECT_EQ(allocator->Usage().available, allocator->Usage().total);
}

TEST(DaxChunk, ScalarLoadReadReleaseAndReload) {
    CheckScalarLifetime(Allocator());
}

TEST(DaxChunk, TargetBoundariesAndPublication) {
    auto allocator = Allocator(4096);
    {
        DaxChunkTarget empty(*allocator, 0);
        empty.write(nullptr, 0);
        EXPECT_EQ(empty.release(), nullptr);
        EXPECT_EQ(empty.memory().size(), 0);
        EXPECT_EQ(allocator->Usage().allocated, 0);
        EXPECT_THROW(empty.write(nullptr, 0), SegcoreError);
    }
    std::shared_ptr<ChunkMmapGuard> query;
    {
        DaxChunkTarget target(*allocator, 4096);
        std::vector<uint8_t> payload(4096, 0x5a);
        target.write(payload.data(), payload.size());
        EXPECT_THROW(target.write(payload.data(), 1), SegcoreError);
        EXPECT_THROW(
            target.write(payload.data(), std::numeric_limits<size_t>::max()),
            SegcoreError);
        EXPECT_EQ(target.tell(), 4096);
        target.release();
        query = std::make_shared<ChunkMmapGuard>(target.memory());
        EXPECT_THROW(target.write(payload.data(), 1), SegcoreError);
    }
    EXPECT_EQ(query->get_ptr()[0], 0x5a);
    EXPECT_EQ(query->get_ptr()[4095], 0x5a);
    EXPECT_EQ(allocator->Usage().allocated, 4096);
    query.reset();
    EXPECT_EQ(allocator->Usage().available, 4096);
}

TEST(DaxChunk, GroupRowCountMismatchDoesNotAllocateOrPublish) {
    auto allocator = Allocator();
    auto meta = ScalarMeta();
    auto arrays = ScalarArray();
    auto build = [&](const std::vector<FieldId>& ids,
                     const std::vector<FieldMeta>& metas,
                     const std::vector<arrow::ArrayVector>& data) {
        return create_group_chunk(ids,
                                  metas,
                                  data,
                                  false,
                                  "",
                                  proto::common::LoadPriority::HIGH,
                                  MmapChunkWritebackMode::Disabled,
                                  allocator);
    };
    EXPECT_THROW(
        build(
            {FieldId(100), FieldId(101)}, {meta, meta}, {arrays, {arrays[0]}}),
        SegcoreError);
    EXPECT_EQ(allocator->Usage().allocated, 0);
    EXPECT_EQ(allocator->Usage().reserved, 0);
    EXPECT_EQ(allocator->Usage().available, allocator->Usage().total);
}

TEST(DaxChunk, DaxIgnoresFilePathAndHandlesNullBitmapBoundaries) {
    auto allocator = Allocator();
    for (int rows : {1, 7, 8, 9, 63, 64, 65}) {
        arrow::Int64Builder builder;
        ASSERT_TRUE(builder.Append(999).ok());
        for (int i = 0; i < rows; ++i) {
            ASSERT_TRUE(
                (i % 3 == 0 ? builder.AppendNull() : builder.Append(i)).ok());
        }
        auto array = builder.Finish().ValueOrDie()->Slice(1, rows);
        auto buffer =
            create_chunk_buffer(ScalarMeta(),
                                {array},
                                false,
                                "/proc/milvus-dax-must-not-create/chunk",
                                proto::common::LoadPriority::HIGH,
                                MmapChunkWritebackMode::Disabled,
                                allocator);
        auto chunk = make_chunk_from_buffer(ScalarMeta(), buffer, 0);
        EXPECT_TRUE(buffer.guard->is_dax_backed());
        for (int i = 0; i < rows; ++i) {
            EXPECT_EQ(chunk->isValid(i), i % 3 != 0);
            if (i % 3 != 0) {
                int64_t value;
                std::memcpy(&value, chunk->ValueAt(i), sizeof(value));
                EXPECT_EQ(value, i);
            }
        }
    }
    EXPECT_EQ(allocator->Usage().allocated, 0);
}

TEST(DaxChunk, GroupSubchunksPinAllocationAcrossReplacement) {
    auto allocator = Allocator();
    auto meta = ScalarMeta();
    auto arrays = ScalarArray();
    auto chunks = create_group_chunk({FieldId(100), FieldId(101)},
                                     {meta, meta},
                                     {arrays, arrays},
                                     false,
                                     "",
                                     proto::common::LoadPriority::HIGH,
                                     MmapChunkWritebackMode::Disabled,
                                     allocator);
    auto query = chunks.at(FieldId(101));
    chunks.clear();
    EXPECT_EQ(allocator->Usage().allocated, 8192);
    auto next = DaxBuffer(meta, arrays, allocator);
    EXPECT_NE(query->RawData(), next.data);
    EXPECT_TRUE(query->isValid(0));
    query.reset();
    EXPECT_EQ(allocator->Usage().allocated, 4096);
    next = {};
    EXPECT_EQ(allocator->Usage().allocated, 0);
}

TEST(DaxChunk, FailureDoesNotFallbackOrInvalidateLiveQuery) {
    auto allocator = Allocator(4096);
    auto live = DaxBuffer(ScalarMeta(), ScalarArray(), allocator);
    try {
        auto failed = DaxBuffer(ScalarMeta(), ScalarArray(), allocator);
        FAIL() << "capacity exhaustion must fail";
    } catch (const SegcoreError& error) {
        EXPECT_EQ(error.get_error_code(), InsufficientResource);
    }
    EXPECT_EQ(allocator->Usage().allocated, 4096);
    auto query = make_chunk_from_buffer(ScalarMeta(), live, 0);
    EXPECT_TRUE(query->isValid(0));
    query.reset();
    live = {};
    EXPECT_EQ(allocator->Usage().available, 4096);
    {
        DaxChunkTarget partial(*allocator, 4096);
        const int value = 7;
        partial.write(&value, sizeof(value));
        EXPECT_THROW(partial.write(&value, 4096), SegcoreError);
    }
    EXPECT_EQ(allocator->Usage().allocated, 0);
}

TEST(DaxChunk, BufferOwnerOutlivesAllocatorFacade) {
    auto allocator = Allocator();
    auto buffer = DaxBuffer(ScalarMeta(), ScalarArray(), allocator);
    auto query = make_chunk_from_buffer(ScalarMeta(), buffer, 0);
    buffer = {};
    allocator.reset();
    int64_t actual;
    std::memcpy(&actual, query->ValueAt(0), sizeof(actual));
    EXPECT_EQ(actual, 11);
}

TEST(DaxChunk, FileMemoryAndDaxPayloadsMatch) {
    auto allocator = Allocator();
    char directory[] = "/tmp/milvus-dax-chunk-XXXXXX";
    ASSERT_NE(mkdtemp(directory), nullptr);
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup() {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }
    } cleanup{directory};
    auto path = (cleanup.path / "chunk").string();

    auto compare = [&](const FieldMeta& meta,
                       const arrow::ArrayVector& arrays) {
        auto host = create_chunk_buffer(meta, arrays, false);
        auto file = create_chunk_buffer(meta, arrays, false, path);
        auto dax = DaxBuffer(meta, arrays, allocator);
        EXPECT_EQ(file.size, host.size);
        EXPECT_EQ(dax.size, host.size);
        EXPECT_EQ(std::memcmp(file.data, host.data, host.size), 0);
        EXPECT_EQ(std::memcmp(dax.data, host.data, host.size), 0);
        EXPECT_TRUE(file.guard->is_file_backed());
        EXPECT_TRUE(dax.guard->is_dax_backed());
        auto chunk = make_chunk_from_buffer(meta, dax, 0);
        EXPECT_EQ(chunk->RawData(), dax.data);
        EXPECT_EQ(chunk->RowNums(), host.row_nums);
    };
    compare(ScalarMeta(), ScalarArray());
    EXPECT_FALSE(std::filesystem::exists(path));

    arrow::BinaryBuilder strings;
    ASSERT_TRUE(strings.Append("hello").ok());
    ASSERT_TRUE(strings.AppendNull().ok());
    ASSERT_TRUE(strings.Append("").ok());
    auto string_array = strings.Finish().ValueOrDie();
    FieldMeta string_meta(FieldName("text"),
                          FieldId(101),
                          DataType::VARCHAR,
                          200,
                          true,
                          std::nullopt);
    compare(string_meta, {string_array});
    auto string_buffer = DaxBuffer(string_meta, {string_array}, allocator);
    auto string_chunk = make_chunk_from_buffer(string_meta, string_buffer, 0);
    auto [views, validity] =
        dynamic_cast<StringChunk&>(*string_chunk).StringViews(std::nullopt);
    EXPECT_EQ(views[0], "hello");
    EXPECT_FALSE(validity[1]);
    EXPECT_TRUE(views[2].empty());
    EXPECT_GE(views[0].data(), string_buffer.data);
    EXPECT_LT(views[0].data(), string_buffer.data + string_buffer.size);

    arrow::BinaryBuilder json;
    ASSERT_TRUE(json.Append(R"({"key":42})").ok());
    ASSERT_TRUE(json.AppendNull().ok());
    compare(FieldMeta(FieldName("json"),
                      FieldId(102),
                      DataType::JSON,
                      true,
                      std::nullopt),
            {json.Finish().ValueOrDie()});

    proto::schema::ScalarField values;
    values.mutable_string_data()->add_data("a");
    values.mutable_string_data()->add_data("longer");
    arrow::BinaryBuilder arrays;
    ASSERT_TRUE(arrays.Append(values.SerializeAsString()).ok());
    ASSERT_TRUE(arrays.AppendNull().ok());
    FieldMeta array_meta(FieldName("array"),
                         FieldId(103),
                         DataType::ARRAY,
                         DataType::STRING,
                         true,
                         false,
                         std::nullopt);
    auto array = arrays.Finish().ValueOrDie();
    compare(array_meta, {array});
    auto array_buffer = DaxBuffer(array_meta, {array}, allocator);
    auto array_chunk = make_chunk_from_buffer(array_meta, array_buffer, 0);
    auto view = dynamic_cast<ArrayChunk&>(*array_chunk).View(0);
    EXPECT_EQ(view.get_data_unchecked<std::string>(0), "a");
    EXPECT_EQ(view.get_data_unchecked<std::string>(1), "longer");

    auto type = arrow::fixed_size_binary(4 * sizeof(float));
    arrow::FixedSizeBinaryBuilder vectors(type);
    const float vector[] = {1, 2, 3, 4};
    ASSERT_TRUE(vectors.Append(reinterpret_cast<const uint8_t*>(vector)).ok());
    ASSERT_TRUE(vectors.AppendNull().ok());
    auto vector_array = vectors.Finish().ValueOrDie();
    FieldMeta vector_meta(FieldName("vector"),
                          FieldId(104),
                          DataType::VECTOR_FLOAT,
                          4,
                          std::nullopt,
                          true,
                          std::nullopt);
    auto normalized =
        storage::NormalizeArrowForChunkWriter({vector_array}, vector_meta);
    compare(vector_meta, normalized);
    auto vector_buffer = DaxBuffer(vector_meta, normalized, allocator);
    auto vector_chunk = make_chunk_from_buffer(vector_meta, vector_buffer, 0);
    EXPECT_EQ(std::memcmp(vector_chunk->ValueAt(0), vector, sizeof(vector)), 0);
    EXPECT_FALSE(vector_chunk->isValid(1));
}

TEST(DaxChunk, ConcurrentQueriesKeepRetiredChunksAlive) {
    auto allocator = Allocator();
    auto buffer = DaxBuffer(ScalarMeta(), ScalarArray(), allocator);
    std::shared_ptr<Chunk> query =
        make_chunk_from_buffer(ScalarMeta(), buffer, 0);
    buffer = {};
    std::promise<void> ready;
    auto ready_future = ready.get_future();
    std::promise<void> resume;
    auto resumed = resume.get_future();
    auto reader = std::async(
        std::launch::async,
        [pin = query, &ready, resumed = std::move(resumed)]() mutable {
            ready.set_value();
            resumed.wait();
            int64_t value;
            std::memcpy(&value, pin->ValueAt(0), sizeof(value));
            pin.reset();
            return value;
        });
    ready_future.wait();
    query.reset();
    EXPECT_EQ(allocator->Usage().allocated, 4096);
    auto replacement = DaxBuffer(ScalarMeta(), ScalarArray(), allocator);
    EXPECT_EQ(allocator->Usage().allocated, 8192);
    resume.set_value();
    EXPECT_EQ(reader.get(), 11);
    EXPECT_EQ(allocator->Usage().allocated, 4096);
}

TEST(DaxChunk, RealDeviceScalarLoadReadReleaseAndReload) {
    const auto* path = std::getenv("MILVUS_TEST_DAX_DEVICE");
    if (!path || !*path) {
        GTEST_SKIP()
            << "set MILVUS_TEST_DAX_DEVICE to an exclusive scratch device";
    }
    auto region = storage::DeviceDaxProvider().Open(path);
    const auto* mapped_begin = region.memory.data();
    struct Restore {
        MmapMemoryView memory;
        std::vector<uint8_t> bytes;
        ~Restore() {
            std::memcpy(memory.data(), bytes.data(), bytes.size());
        }
    } restore{region.memory, {mapped_begin, mapped_begin + 8192}};
    auto allocator = std::make_shared<DaxRegionManager>(std::move(region));
    CheckScalarLifetime(allocator);
    auto buffer = DaxBuffer(ScalarMeta(), ScalarArray(), allocator);
    EXPECT_EQ(reinterpret_cast<const uint8_t*>(buffer.data), mapped_begin);
}

TEST(DaxChunk, RealDeviceLastQueryOwnsMappingAndLock) {
    const auto* path = std::getenv("MILVUS_TEST_DAX_DEVICE");
    if (!path || !*path) {
        GTEST_SKIP() << "requires an exclusive scratch DAX device";
    }
    auto region = storage::DeviceDaxProvider().Open(path);
    std::vector<uint8_t> saved(region.memory.data(),
                               region.memory.data() + 4096);
    auto scenario = [&](storage::MmapRegion owned_region) {
        auto allocator =
            std::make_shared<DaxRegionManager>(std::move(owned_region));
        auto buffer = DaxBuffer(ScalarMeta(), ScalarArray(), allocator);
        auto query = make_chunk_from_buffer(ScalarMeta(), buffer, 0);
        auto* address = buffer.data;
        buffer = {};
        allocator.reset();
        bool lock_rejected = false;
        try {
            auto unexpected = storage::DeviceDaxProvider().Open(path);
        } catch (const SegcoreError& error) {
            lock_rejected = error.get_error_code() == FileOpenFailed;
        }
        ASSERT_TRUE(lock_rejected);
        int64_t value;
        std::memcpy(&value, query->ValueAt(0), sizeof(value));
        EXPECT_EQ(value, 11);
        query.reset();
        unsigned char resident;
        errno = 0;
        EXPECT_EQ(mincore(address, 4096, &resident), -1);
        EXPECT_EQ(errno, ENOMEM);
    };
    std::exception_ptr failure;
    try {
        scenario(std::move(region));
    } catch (...) {
        failure = std::current_exception();
    }
    auto reopened = storage::DeviceDaxProvider().Open(path);
    std::memcpy(reopened.memory.data(), saved.data(), saved.size());
    if (failure) {
        std::rethrow_exception(failure);
    }
}
}  // namespace
}  // namespace milvus
