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
#include <atomic>
#include <barrier>
#include <cstdlib>
#include <future>
#include <sstream>
#include <thread>
#include <vector>
#include "common/EasyAssert.h"
#include "monitor/DaxMetrics.h"
#include "storage/DaxRegionManager.h"
#include "storage/IndexPayloadWriter.h"

#ifdef __linux__
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace milvus::storage {
namespace {
struct HealthRegion {
    std::atomic<bool> available{true};
    std::atomic<int> inspections{0};
    MmapRegion
    Make(size_t alignment = 64) {
        auto* ptr = static_cast<uint8_t*>(std::aligned_alloc(alignment, 4096));
        if (!ptr)
            throw std::bad_alloc();
        return {MmapMemoryView(std::shared_ptr<void>(ptr, std::free),
                               ptr,
                               4096,
                               4096,
                               MmapBackendKind::Dax),
                alignment,
                [this] {
                    ++inspections;
                    if (!available)
                        ThrowInfo(FileReadFailed, "test provider unavailable");
                }};
    }
};

template <typename F>
void
MappingFailure(F&& call) {
    try {
        call();
        FAIL() << "Expected MmapError";
    } catch (const SegcoreError& error) {
        EXPECT_EQ(error.get_error_code(), MmapError);
    }
}

TEST(DaxHealth, LatchesFailureRejectsCommitAndPreservesExistingOwners) {
    HealthRegion region;
    DaxRegionManager manager(region.Make());
    auto live = manager.Allocate(65, 64);
    live.data()[0] = 91;
    auto pending = manager.Reserve(129, 64);
    auto empty = manager.Reserve(0);
    EXPECT_EQ(manager.Usage().allocated_payload, 65);
    EXPECT_EQ(manager.Usage().reserved_payload, 129);
    EXPECT_EQ(region.inspections, 1);
    region.available = false;
    MappingFailure([&] { manager.CheckHealthy(true); });
    EXPECT_FALSE(manager.Usage().healthy);
    region.available = true;
    MappingFailure([&] { pending.Commit(); });
    EXPECT_EQ(manager.Usage().reserved, 0);
    EXPECT_EQ(manager.Usage().reserved_payload, 0);
    MappingFailure([&] { empty.Commit(); });
    MappingFailure([&] { manager.Allocate(0); });
    MappingFailure([&] { manager.Allocate(64); });
    MappingFailure([&] { manager.CheckHealthy(true); });
    EXPECT_EQ(region.inspections, 2);
    EXPECT_EQ(manager.Usage().allocation_failures, 4);
    EXPECT_EQ(live.data()[0], 91);
    EXPECT_EQ(manager.Usage().allocated, 128);
    live = {};
    EXPECT_EQ(manager.Usage().allocated_payload, 0);
    EXPECT_EQ(manager.Usage().available, 4096);
    EXPECT_EQ(manager.Usage().largest_free, 4096);
}

TEST(DaxHealth, FilelessWritersRejectUnhealthyPublicationAndReclaim) {
    for (bool positioned : {false, true}) {
        SCOPED_TRACE(positioned);
        HealthRegion region;
        auto allocator = std::make_shared<DaxRegionManager>(region.Make(4096));
        auto storage = std::make_shared<IndexMmapStorage>(allocator);
        const std::string path = "/proc/milvus-fileless-health/entry";
        const uint8_t value = 19;
        auto fail_provider = [&] {
            region.available = false;
            MappingFailure([&] { allocator->CheckHealthy(true); });
            region.available = true;
        };
        if (positioned) {
            IndexFileTarget writer(path, 1, true, storage);
            writer.Prepare(io::Priority::HIGH);
            writer.WriteAt(0, &value, 1);
            fail_provider();
            MappingFailure([&] { writer.Finish(); });
        } else {
            IndexPayloadWriter writer(storage, path, 1);
            writer.Write(&value, 1);
            fail_provider();
            MappingFailure([&] { writer.Finish(); });
        }
        EXPECT_FALSE(storage->HasPayload(path));
        EXPECT_EQ(storage->DaxBytes(), 0);
        EXPECT_EQ(allocator->Usage().allocated, 0);
        EXPECT_EQ(allocator->Usage().reserved, 0);
        EXPECT_FALSE(allocator->Usage().healthy);
        EXPECT_FALSE(std::filesystem::exists(path));
    }
}

TEST(DaxHealth, ConcurrentPendingReservationsRollBackAfterDetection) {
    HealthRegion region;
    DaxRegionManager manager(region.Make());
    std::barrier reserved(9), detected(9);
    std::vector<std::future<void>> workers;
    for (int i = 0; i < 8; ++i) {
        workers.push_back(std::async(std::launch::async, [&] {
            auto ticket = manager.Reserve(127, 64);
            reserved.arrive_and_wait();
            detected.arrive_and_wait();
            MappingFailure([&] { ticket.Commit(); });
        }));
    }
    reserved.arrive_and_wait();
    EXPECT_EQ(manager.Usage().reserved, 1024);
    region.available = false;
    MappingFailure([&] { manager.CheckHealthy(true); });
    detected.arrive_and_wait();
    for (auto& worker : workers) worker.get();
    EXPECT_EQ(manager.Usage().reserved, 0);
    EXPECT_EQ(manager.Usage().reserved_payload, 0);
    EXPECT_EQ(manager.Usage().allocated, 0);
    EXPECT_EQ(manager.Usage().available, 4096);
    EXPECT_EQ(manager.Usage().allocation_failures, 8);
}

TEST(DaxHealth, ExportsCoherentSnapshotAndMonotonicFailureCounter) {
    HealthRegion region;
    DaxRegionManager manager(region.Make());
    auto live = manager.Allocate(65, 64);
    auto pending = manager.Reserve(129, 64);
    EXPECT_THROW(manager.Allocate(4096), SegcoreError);
    auto snapshot = manager.Usage();
    auto metrics = monitor::SerializeDaxMetrics(snapshot);
    auto value = [&](const std::string& name) {
        const auto start = metrics.find("\ninternal_mmap_dax_" + name + " ");
        EXPECT_NE(start, std::string::npos);
        if (start == std::string::npos)
            return -1.0;
        std::istringstream input(metrics.substr(start + 1));
        std::string key;
        double result = -1;
        input >> key >> result;
        return result;
    };
    EXPECT_EQ(value("capacity_bytes"), 4096);
    EXPECT_EQ(value("allocated_bytes"), 128);
    EXPECT_EQ(value("reserved_bytes"), 192);
    EXPECT_EQ(value("available_bytes"), 3776);
    EXPECT_EQ(value("allocated_payload_bytes"), 65);
    EXPECT_EQ(value("reserved_payload_bytes"), 129);
    EXPECT_EQ(value("alignment_waste_bytes"), 126);
    EXPECT_EQ(value("allocation_failures_total"), 1);
    EXPECT_EQ(value("healthy"), 1);
    EXPECT_NE(metrics.find(
                  "# TYPE internal_mmap_dax_allocation_failures_total counter"),
              std::string::npos);
    region.available = false;
    MappingFailure([&] { manager.CheckHealthy(true); });
    pending.Cancel();
    live = {};
    metrics = monitor::SerializeDaxMetrics(manager.Usage());
    EXPECT_EQ(value("healthy"), 0);
    EXPECT_EQ(value("available_bytes"), 4096);
    EXPECT_EQ(value("alignment_waste_bytes"), 0);
    EXPECT_EQ(value("allocation_failures_total"),
              1);
}

#ifdef __linux__
TEST(DaxHealth, MappedAccessFaultIsProcessFatal) {
    const auto child = fork();
    ASSERT_GE(child, 0);
    if (child == 0) {
        struct rlimit limit {
            0, 0
        };
        setrlimit(RLIMIT_CORE, &limit);
        char path[] = "/tmp/milvus-dax-sigbus-XXXXXX";
        int fd = mkstemp(path);
        if (fd < 0)
            _exit(20);
        unlink(path);
        if (ftruncate(fd, 4096) != 0)
            _exit(21);
        auto* ptr = static_cast<uint8_t*>(
            mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0));
        if (ptr == MAP_FAILED)
            _exit(22);
        DaxRegionManager manager(
            {MmapMemoryView(
                 std::shared_ptr<void>(ptr, [](void* p) { munmap(p, 4096); }),
                 ptr,
                 4096,
                 4096,
                 MmapBackendKind::Dax),
             4096});
        auto view = manager.Allocate(64);
        if (ftruncate(fd, 0) != 0)
            _exit(23);
        volatile uint8_t result = view.data()[0];
        (void)result;
        _exit(24);
    }
    int status = 0;
    ASSERT_EQ(waitpid(child, &status, 0), child);
    ASSERT_TRUE(WIFSIGNALED(status));
    EXPECT_EQ(WTERMSIG(status), SIGBUS);
}
#endif
}  // namespace
}  // namespace milvus::storage
