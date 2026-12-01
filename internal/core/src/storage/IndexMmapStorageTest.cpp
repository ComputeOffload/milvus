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
#include <sys/mman.h>
#include <unistd.h>
#include <fcntl.h>
#include <array>
#include <cerrno>
#include <future>
#include <vector>

#include "common/EasyAssert.h"
#include "storage/IndexMmapStorage.h"
#include "storage/IndexPayloadWriter.h"
#include "test_utils/DaxTestUtils.h"

namespace milvus::storage {
namespace {
struct StagingFile {
    StagingFile() {
        char name[] = "/tmp/dax-index-test-XXXXXX";
        fd = mkstemp(name);
        if (fd < 0)
            throw std::runtime_error("mkstemp failed");
        path = name;
        bytes.resize(12288);
        for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = i % 251;
        if (write(fd, bytes.data(), bytes.size()) != bytes.size())
            throw std::runtime_error("staging write failed");
    }
    ~StagingFile() {
        close(fd);
        unlink(path.c_str());
    }
    int fd;
    std::string path;
    std::vector<uint8_t> bytes;
};

TEST(IndexMmapStorage, FilelessDestinationPublicationBoundsAndPin) {
    test::DaxTestRegion region;
    auto storage = std::make_shared<IndexMmapStorage>(region.allocator);
    const std::string path = "/proc/milvus-dax-fileless/entry";
    const std::array<uint8_t, 7> bytes{1, 3, 5, 7, 9, 11, 13};
    {
        IndexPayloadWriter writer(storage, path, bytes.size());
        writer.Write(bytes.data(), 3);
        writer.Write(bytes.data() + 3, 4);
        EXPECT_THROW(writer.Write(bytes.data(), 1), SegcoreError);
        writer.Finish();
    }
    EXPECT_FALSE(std::filesystem::exists(path));
    auto* mapped = static_cast<uint8_t*>(storage->MapPath(path, bytes.size()));
    ASSERT_TRUE(region.Contains(mapped));
    EXPECT_EQ(memcmp(mapped, bytes.data(), bytes.size()), 0);
    EXPECT_FALSE(storage->HasPayload(path));
    auto pin = storage->Pin(mapped);
    EXPECT_EQ(storage->Unmap(mapped, bytes.size()), 0);
    EXPECT_GT(region.allocator->Usage().allocated, 0);
    storage.reset();
    EXPECT_EQ(memcmp(pin.data(), bytes.data(), bytes.size()), 0);
    pin = {};
    EXPECT_EQ(region.allocator->Usage().allocated, 0);
}

TEST(IndexMmapStorage, FilelessFailureDoesNotPublishOrImportARealFile) {
    test::DaxTestRegion region;
    auto storage = std::make_shared<IndexMmapStorage>(region.allocator);
    const std::string path = "/proc/milvus-dax-fileless/partial";
    {
        IndexPayloadWriter writer(storage, path, 4096);
        const uint8_t byte = 42;
        writer.Write(&byte, 1);
        EXPECT_THROW(writer.Finish(), SegcoreError);
    }
    EXPECT_FALSE(storage->HasPayload(path));
    EXPECT_EQ(region.allocator->Usage().allocated, 0);
    StagingFile file;
    EXPECT_THROW(storage->MapFile(file.path), SegcoreError);
    EXPECT_EQ(region.allocator->Usage().allocated, 0);
    {
        IndexFileTarget target(path, 4096, true, storage);
        target.Prepare(io::Priority::HIGH);
        ASSERT_TRUE(region.Contains(target.Data()));
        const uint8_t byte = 99;
        target.WriteAt(4095, &byte, 1);
        EXPECT_THROW(target.WriteAt(4096, &byte, 1), SegcoreError);
        target.Finish();
        target.Cleanup();
        EXPECT_FALSE(storage->HasPayload(path));
    }
    EXPECT_EQ(region.allocator->Usage().allocated, 0);
    EXPECT_EQ(region.allocator->Usage().reserved, 0);
}

TEST(IndexMmapStorage, OffsetCopyIsDaxAndPinnedAfterUnmap) {
    test::DaxTestRegion region;
    IndexMmapStorage storage(region.allocator);
    StagingFile file;
    auto* mapped = static_cast<uint8_t*>(
        storage.Map(nullptr, 5000, PROT_READ, MAP_PRIVATE, file.fd, 4096));
    ASSERT_TRUE(region.Contains(mapped));
    EXPECT_EQ(memcmp(mapped, file.bytes.data() + 4096, 5000), 0);
    EXPECT_EQ(storage.MappedBytes(), 5000);
    auto pin = storage.Pin(mapped);
    EXPECT_EQ(storage.Unmap(mapped, 4999), -1);
    EXPECT_EQ(errno, EINVAL);
    EXPECT_EQ(storage.Unmap(mapped, 5000), 0);
    EXPECT_EQ(storage.Unmap(mapped, 5000), -1);
    EXPECT_EQ(region.allocator->Usage().allocated, 8192);
    EXPECT_EQ(memcmp(pin.data(), file.bytes.data() + 4096, 5000), 0);
    pin = {};
    EXPECT_EQ(region.allocator->Usage().allocated, 0);
}

TEST(IndexMmapStorage, DetachedViewOutlivesFileFacadeAndAllocator) {
    MmapMemoryView view;
    std::vector<uint8_t> expected;
    {
        test::DaxTestRegion region;
        IndexMmapStorage storage(region.allocator);
        StagingFile file;
        view = storage.MapFile(file.path);
        expected = file.bytes;
        EXPECT_TRUE(region.Contains(view.data()));
        EXPECT_TRUE(storage.HasMapped());
        EXPECT_EQ(storage.MappedBytes(), 0);
    }
    EXPECT_EQ(memcmp(view.data(), expected.data(), expected.size()), 0);
}

TEST(IndexMmapStorage, FailureDoesNotFallbackOrLeakReservation) {
    test::DaxTestRegion region(4096);
    IndexMmapStorage storage(region.allocator);
    StagingFile file;
    try {
        (void)storage.MapFile(file.path);
        FAIL() << "capacity failure expected";
    } catch (const SegcoreError& error) {
        EXPECT_EQ(error.get_error_code(), InsufficientResource);
    }
    EXPECT_EQ(region.allocator->Usage().allocated, 0);
    EXPECT_EQ(region.allocator->Usage().reserved, 0);
    EXPECT_THROW(
        storage.Map(nullptr, 4096, PROT_READ, MAP_PRIVATE, file.fd, 10000),
        SegcoreError);
    EXPECT_THROW(storage.Map(nullptr, 1, PROT_READ, MAP_PRIVATE, -1, 0),
                 SegcoreError);
    EXPECT_THROW(storage.Map(nullptr, 0, PROT_READ, MAP_PRIVATE, file.fd, 0),
                 SegcoreError);
    EXPECT_THROW(storage.Map(nullptr, 1, PROT_EXEC, MAP_PRIVATE, file.fd, 0),
                 SegcoreError);
    EXPECT_EQ(region.allocator->Usage().allocated, 0);
    auto good = storage.Allocate(4096);
    ASSERT_TRUE(region.Contains(good.data()));
    EXPECT_TRUE(std::all_of(good.data(),
                            good.data() + good.size(),
                            [](uint8_t v) { return v == 0; }));
}

TEST(IndexMmapStorage, ReadFailureAfterAllocationReclaims) {
#ifdef __linux__
    test::DaxTestRegion region;
    IndexMmapStorage storage(region.allocator);
    StagingFile file;
    // O_PATH passes fstat but cannot be read.
    auto fd = open(file.path.c_str(), O_PATH);
    ASSERT_GE(fd, 0);
    try {
        (void)storage.Map(nullptr, 4096, PROT_READ, MAP_PRIVATE, fd, 0);
        FAIL() << "pread must fail";
    } catch (const SegcoreError& error) {
        EXPECT_EQ(error.get_error_code(), FileReadFailed);
    }
    close(fd);
    EXPECT_EQ(region.allocator->Usage().allocated, 0);
    EXPECT_EQ(region.allocator->Usage().reserved, 0);
    // sysfs reports a page of size but returns a short payload followed by EOF.
    fd = open("/sys/devices/system/cpu/online", O_RDONLY);
    if (fd < 0)
        GTEST_SKIP() << "sysfs CPU file is unavailable";
    try {
        (void)storage.Map(nullptr, 4096, PROT_READ, MAP_PRIVATE, fd, 0);
        FAIL() << "short read must fail";
    } catch (const SegcoreError& error) {
        EXPECT_EQ(error.get_error_code(), DataFormatBroken);
    }
    close(fd);
    EXPECT_EQ(region.allocator->Usage().allocated, 0);
    EXPECT_EQ(storage.MappedBytes(), 0);
#endif
}

TEST(IndexMmapStorage, FileBackendPreservesFileMappingAndPinnedLifetime) {
    StagingFile file;
    MmapMemoryView view;
    {
        IndexMmapStorage storage(nullptr);
        EXPECT_EQ(storage.Map(nullptr, 4096, PROT_READ, MAP_PRIVATE, -1, 0),
                  MAP_FAILED);
        view = storage.MapFile(file.path);
        EXPECT_EQ(view.backend(), MmapBackendKind::File);
        const uint8_t updated = 77;
        ASSERT_EQ(pwrite(file.fd, &updated, 1, 42), 1);
        EXPECT_EQ(view.data()[42], updated);
    }
    EXPECT_EQ(view.data()[42], 77);
}

TEST(IndexMmapStorage, ConcurrentMapPinAndUnmapNeverReusesLiveViews) {
    test::DaxTestRegion region;
    StagingFile file;
    IndexMmapStorage storage(region.allocator);
    std::vector<std::future<bool>> workers;
    for (int i = 0; i < 8; ++i) {
        workers.push_back(std::async(std::launch::async, [&] {
            for (int iteration = 0; iteration < 100; ++iteration) {
                auto* pointer = storage.Map(
                    nullptr, 5000, PROT_READ, MAP_PRIVATE, file.fd, 4096);
                auto pin = storage.Pin(pointer);
                if (storage.Unmap(pointer, 5000) != 0 ||
                    std::memcmp(pin.data(), file.bytes.data() + 4096, 5000) !=
                        0)
                    return false;
            }
            return true;
        }));
    }
    for (auto& worker : workers) EXPECT_TRUE(worker.get());
    EXPECT_EQ(storage.MappedBytes(), 0);
    EXPECT_EQ(region.allocator->Usage().allocated, 0);
    EXPECT_EQ(region.allocator->Usage().reserved, 0);
}

TEST(IndexMmapStorage, ConcurrentPinsSurviveFacadeRelease) {
    test::DaxTestRegion region;
    StagingFile file;
    auto storage = std::make_unique<IndexMmapStorage>(region.allocator);
    auto* mapped =
        storage->Map(nullptr, 4096, PROT_READ, MAP_PRIVATE, file.fd, 0);
    auto pin = storage->Pin(mapped);
    std::promise<void> release;
    auto ready = release.get_future().share();
    std::vector<std::future<int>> readers;
    for (int i = 0; i < 8; ++i) {
        readers.push_back(std::async(std::launch::async, [pin, ready, &file] {
            ready.wait();
            return memcmp(pin.data(), file.bytes.data(), pin.size());
        }));
    }
    storage.reset();
    pin = {};
    EXPECT_EQ(region.allocator->Usage().allocated, 4096);
    release.set_value();
    for (auto& reader : readers) EXPECT_EQ(reader.get(), 0);
    readers.clear();
    EXPECT_EQ(region.allocator->Usage().allocated, 0);
}
}  // namespace
}  // namespace milvus::storage
