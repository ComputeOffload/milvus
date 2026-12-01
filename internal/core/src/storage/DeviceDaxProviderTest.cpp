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

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "common/CGoCatch.h"
#include "common/EasyAssert.h"
#include "storage/DeviceDaxProvider.h"
#include "storage/DaxRegionManager.h"

#ifdef __linux__
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace milvus::storage {
namespace {
class FakeDaxSystem : public dax_detail::System {
 public:
    enum Failure {
        None,
        OpenError,
        LockError,
        InspectError,
        ReserveError,
        MapError,
        Changed
    };
    Failure failure{None};
    dax_detail::DeviceInfo info{4096, 4096};
    int closes{0}, unmaps{0}, inspections{0};
    void* buffer{nullptr};
    int
    Open(const std::string&) override {
        if (failure == OpenError) {
            ThrowInfo(FileOpenFailed, "injected open");
        }
        return 42;
    }
    void
    Lock(int) override {
        if (failure == LockError) {
            ThrowInfo(FileOpenFailed, "injected lock");
        }
    }
    dax_detail::DeviceInfo
    Inspect(int) override {
        ++inspections;
        if (failure == InspectError) {
            ThrowInfo(FileReadFailed, "injected inspect");
        }
        return failure == Changed && inspections == 2
                   ? dax_detail::DeviceInfo{8192, 4096}
                   : info;
    }
    void*
    Reserve(size_t bytes) override {
        if (failure == ReserveError) {
            ThrowInfo(MmapError, "injected reserve");
        }
        buffer = std::malloc(bytes);
        if (!buffer) {
            throw std::bad_alloc();
        }
        return buffer;
    }
    void
    Map(void* address, size_t bytes, int fd) override {
        EXPECT_EQ(fd, 42);
        EXPECT_EQ(reinterpret_cast<uintptr_t>(address) % info.alignment, 0);
        EXPECT_EQ(bytes, info.size);
        if (failure == MapError) {
            ThrowInfo(MmapError, "injected map");
        }
    }
    void
    Unmap(void* address, size_t) noexcept override {
        EXPECT_EQ(address, buffer);
        ++unmaps;
        std::free(buffer);
        buffer = nullptr;
    }
    void
    Close(int fd) noexcept override {
        EXPECT_EQ(fd, 42);
        EXPECT_EQ(buffer, nullptr);
        ++closes;
    }
};

CStatus
OpenStatus(MmapRegionProvider& provider, const std::string& path) {
    try {
        auto region = provider.Open(path);
        return SuccessCStatus();
    }
    CGO_CATCH_AND_RETURN_CSTATUS
}

TEST(DeviceDaxProvider, RuntimeInspectionFailureLatchesAndRetainsMappingOwner) {
    for (bool changed_size : {false, true}) {
        auto system = std::make_shared<FakeDaxSystem>();
        {
            DeviceDaxProvider provider(system);
            DaxRegionManager allocator(provider.Open("/dev/test-dax"));
            auto live = allocator.Allocate(64);
            auto pending = allocator.Reserve(64);
            if (changed_size) {
                system->info.size *= 2;
            } else {
                system->failure = FakeDaxSystem::InspectError;
            }
            try {
                allocator.CheckHealthy(true);
                FAIL() << "Expected runtime provider error";
            } catch (const SegcoreError& error) {
                EXPECT_EQ(error.get_error_code(), MmapError);
            }
            EXPECT_FALSE(allocator.Usage().healthy);
            EXPECT_THROW(pending.Commit(), SegcoreError);
            EXPECT_EQ(allocator.Usage().reserved, 0);
            EXPECT_EQ(allocator.Usage().allocated, 64);
            EXPECT_EQ(system->closes, 0);
            live = {};
            EXPECT_EQ(allocator.Usage().allocated, 0);
            EXPECT_EQ(system->closes, 0);
        }
        EXPECT_EQ(system->unmaps, 1);
        EXPECT_EQ(system->closes, 1);
    }
}

TEST(DeviceDaxProvider, TypedFailuresCleanUpThroughCStatus) {
    for (const auto [failure, code] :
         std::vector<std::pair<FakeDaxSystem::Failure, ErrorCode>>{
             {FakeDaxSystem::OpenError, FileOpenFailed},
             {FakeDaxSystem::LockError, FileOpenFailed},
             {FakeDaxSystem::InspectError, FileReadFailed},
             {FakeDaxSystem::ReserveError, MmapError},
             {FakeDaxSystem::MapError, MmapError},
             {FakeDaxSystem::Changed, MmapError}}) {
        auto system = std::make_shared<FakeDaxSystem>();
        system->failure = failure;
        DeviceDaxProvider provider(system);
        auto status = OpenStatus(provider, "/dev/test-dax");
        EXPECT_EQ(status.error_code, code);
        std::free(const_cast<char*>(status.error_msg));
        EXPECT_EQ(system->closes, failure == FakeDaxSystem::OpenError ? 0 : 1);
        EXPECT_EQ(system->unmaps,
                  failure == FakeDaxSystem::MapError ||
                          failure == FakeDaxSystem::Changed
                      ? 1
                      : 0);
        EXPECT_EQ(system->buffer, nullptr);
    }
}

TEST(DeviceDaxProvider, InvalidMetadataNeverMaps) {
    for (const auto info : std::vector<dax_detail::DeviceInfo>{
             {0, 4096},
             {4096, 0},
             {4096, 3},
             {4097, 4096},
             {std::numeric_limits<size_t>::max() - 4095, 4096}}) {
        auto system = std::make_shared<FakeDaxSystem>();
        system->info = info;
        DeviceDaxProvider provider(system);
        auto status = OpenStatus(provider, "/dev/test-dax");
        EXPECT_EQ(status.error_code, ConfigInvalid);
        std::free(const_cast<char*>(status.error_msg));
        EXPECT_EQ(system->closes, 1);
        EXPECT_EQ(system->unmaps, 0);
    }
}

TEST(DeviceDaxProvider, RegionAndLockOutliveProviderAndAllocator) {
    auto system = std::make_shared<FakeDaxSystem>();
    MmapMemoryView retained;
    {
        DeviceDaxProvider provider(system);
        DaxRegionManager allocator(provider.Open("/dev/test-dax"));
        retained = allocator.Allocate(128);
        retained.data()[0] = 9;
    }
    EXPECT_EQ(system->closes, 0);
    EXPECT_EQ(retained.data()[0], 9);
    auto copy = retained;
    retained = {};
    EXPECT_EQ(system->closes, 0);
    copy = {};
    EXPECT_EQ(system->closes, 1);
    EXPECT_EQ(system->unmaps, 1);
}

#ifdef __linux__
TEST(DeviceDaxProvider, PermissionFailurePreservesOpenCode) {
    if (geteuid() == 0) {
        GTEST_SKIP() << "root can bypass mode-based access denial";
    }
    char path[] = "/tmp/milvus-dax-permission-XXXXXX";
    int fd = mkstemp(path);
    ASSERT_GE(fd, 0);
    EXPECT_EQ(fchmod(fd, 0), 0);
    close(fd);
    DeviceDaxProvider provider;
    auto status = OpenStatus(provider, path);
    unlink(path);
    EXPECT_EQ(status.error_code, FileOpenFailed);
    EXPECT_NE(std::string(status.error_msg).find("Permission denied"),
              std::string::npos);
    std::free(const_cast<char*>(status.error_msg));
}

TEST(DeviceDaxProvider, RejectsRegularFilesAndOtherCharacterDevices) {
    char path[] = "/tmp/milvus-dax-provider-XXXXXX";
    int fd = mkstemp(path);
    ASSERT_GE(fd, 0);
    close(fd);
    DeviceDaxProvider provider;
    const char* inputs[] = {path, "/dev/null"};
    for (const auto* input : inputs) {
        auto status = OpenStatus(provider, input);
        EXPECT_EQ(status.error_code, ConfigInvalid);
        std::free(const_cast<char*>(status.error_msg));
    }
    unlink(path);
}

// Requires an exclusive scratch DAX device.
TEST(DeviceDaxProvider, RealDeviceMappingOwnershipAndProcessExclusion) {
    const char* path = std::getenv("MILVUS_TEST_DAX_DEVICE");
    if (!path || !*path) {
        GTEST_SKIP()
            << "set MILVUS_TEST_DAX_DEVICE to an exclusive scratch device";
    }
    DeviceDaxProvider provider;
    auto region = provider.Open(path);
    const size_t capacity = region.memory.size();
    const size_t alignment = region.alignment;
    ASSERT_GE(capacity, 4096);
    auto* address = region.memory.data();
    struct RestoreBytes {
        MmapMemoryView memory;
        std::vector<uint8_t> saved;
        void
        Restore() {
            if (memory.has_owner()) {
                std::memcpy(memory.data(), saved.data(), saved.size());
                memory = {};
            }
        }
        ~RestoreBytes() {
            Restore();
        }
    } backup{region.memory, {address, address + 4096}};
    auto allocator = std::make_unique<DaxRegionManager>(std::move(region));
    auto allocation = allocator->Allocate(4096, 64);
    ASSERT_EQ(allocation.data(), address);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(address) % alignment, 0);
    EXPECT_EQ(allocator->Usage().allocated, 4096);
    EXPECT_EQ(allocator->Usage().available, capacity - 4096);
    std::memset(allocation.data(), 0x3c, 4096);
    EXPECT_EQ(allocation.data()[0], 0x3c);
    EXPECT_EQ(allocation.data()[4095], 0x3c);
    auto busy = OpenStatus(provider, path);
    EXPECT_EQ(busy.error_code, FileOpenFailed);
    std::free(const_cast<char*>(busy.error_msg));
    const pid_t pid = fork();
    ASSERT_GE(pid, 0);
    if (pid == 0) {
        const auto status = OpenStatus(provider, path);
        _exit(status.error_code == FileOpenFailed ? 0 : 1);
    }
    int child_status = 0;
    ASSERT_EQ(waitpid(pid, &child_status, 0), pid);
    ASSERT_TRUE(WIFEXITED(child_status));
    EXPECT_EQ(WEXITSTATUS(child_status), 0);
    allocator.reset();
    busy = OpenStatus(provider, path);
    EXPECT_EQ(busy.error_code, FileOpenFailed);
    std::free(const_cast<char*>(busy.error_msg));
    backup.Restore();
    allocation = {};
    unsigned char resident = 0;
    errno = 0;
    EXPECT_EQ(mincore(address, 4096, &resident), -1);
    EXPECT_EQ(errno, ENOMEM);
    auto reopened = provider.Open(path);
    EXPECT_EQ(
        std::memcmp(
            reopened.memory.data(), backup.saved.data(), backup.saved.size()),
        0);
    EXPECT_EQ(reopened.memory.size(), capacity);
    std::cout
        << "DAX actual capacity=" << capacity << " alignment=" << alignment
        << " touched/restored=4096 bytes; mapping/lock released and reopened"
        << std::endl;
}
#endif
}  // namespace
}  // namespace milvus::storage
