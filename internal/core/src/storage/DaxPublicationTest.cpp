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
#include "storage/IndexMmapStorage.h"
#include "storage/MmapManager.h"
#include "storage/storage_c.h"
#include "storage/IndexPayloadWriter.h"
#include "storage/IndexEntryTarget.h"
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <functional>
#include <future>
#include <thread>
#include "cachinglayer/CacheSlot.h"
#include "storage/DaxRegionManager.h"

namespace milvus::storage {
// Tests temporarily replace the allocator only after all previous tasks join.
class DaxPublicationTestPeer {
 public:
    explicit DaxPublicationTestPeer(std::shared_ptr<DaxRegionManager> allocator)
        : manager_(MmapManager::GetInstance()),
          previous_(std::exchange(manager_.dax_allocator_, std::move(allocator))),
          initialized_(manager_.init_flag_.exchange(true)) {}
    ~DaxPublicationTestPeer() {
        manager_.dax_allocator_ = std::move(previous_);
        manager_.init_flag_ = initialized_;
    }
 private:
    MmapManager& manager_;
    std::shared_ptr<DaxRegionManager> previous_;
    bool initialized_;
};
namespace {
using namespace cachinglayer;
using namespace std::chrono_literals;

struct Region {
    std::atomic<bool> available{true};
    std::shared_ptr<DaxRegionManager> allocator;
    Region() {
        constexpr size_t bytes = 64 * 4096;
        auto* data = static_cast<uint8_t*>(std::aligned_alloc(4096, bytes));
        if (!data) {
            throw std::bad_alloc();
        }
        allocator = std::make_shared<DaxRegionManager>(MmapRegion{
            MmapMemoryView(std::shared_ptr<void>(data, std::free),
                           data,
                           bytes,
                           bytes,
                           MmapBackendKind::Dax),
            4096,
            [this] {
                if (!available) {
                    ThrowInfo(FileReadFailed, "publication test unavailable");
                }
            }});
    }
};

template <typename Fn>
int
ErrorCodeOf(Fn&& fn) {
    try {
        fn();
        return 0;
    } catch (const SegcoreError& error) {
        auto status = FailureCStatus(&error);
        EXPECT_EQ(status.error_code, error.get_error_code());
        std::free(const_cast<char*>(status.error_msg));
        return error.get_error_code();
    }
}

void
Fail(Region& region) {
    region.available = false;
    EXPECT_EQ(ErrorCodeOf([&] { region.allocator->CheckHealthy(true); }),
              MmapError);
}

struct Cell {
    cid_t id;
    MmapMemoryView view;
    std::function<void(cid_t)> prepare;
    ResourceUsage
    CellByteSize() const {
        if (prepare) {
            prepare(id);
        }
        return {0, 0, static_cast<int64_t>(view.reserved_bytes())};
    }
};

class TestTranslator : public Translator<Cell> {
 public:
    explicit TestTranslator(Region& region, bool guarded = true)
        : region_(region),
          meta_(cachinglayer::StorageType::MIXED,
                CellIdMappingMode::IDENTICAL,
                CellDataType::SCALAR_FIELD,
                CacheWarmupPolicy_Disable,
                true) {
        if (guarded) {
            meta_.publication_gate = region.allocator->GetPublicationGate();
        }
    }
    size_t
    num_cells() const override {
        return 3;
    }
    cid_t
    cell_id_of(cachinglayer::uid_t id) const override {
        return id;
    }
    std::pair<ResourceUsage, ResourceUsage>
    estimated_byte_size_of_cell(cid_t) const override {
        return {{0, 0, 4096}, {16, 0}};
    }
    int64_t
    cells_storage_bytes(const std::vector<cid_t>&) const override {
        return 0;
    }
    const std::string&
    key() const override {
        return key_;
    }
    Meta*
    meta() override {
        return &meta_;
    }
    std::vector<std::pair<cid_t, std::unique_ptr<Cell>>>
    get_cells(OpContext*, const std::vector<cid_t>& ids) override {
        std::vector<cid_t> sorted = ids;
        sorted.insert(sorted.end(), bonus.begin(), bonus.end());
        std::sort(sorted.begin(), sorted.end());
        std::vector<std::pair<cid_t, std::unique_ptr<Cell>>> result;
        for (auto id : sorted) {
            result.emplace_back(
                id,
                std::make_unique<Cell>(Cell{
                    id, region_.allocator->Allocate(4096, 4096), prepare}));
        }
        region_.allocator->CheckHealthy(true);
        if (after_check) {
            after_check(ids);
        }
        return result;
    }
    std::vector<cid_t> bonus;
    std::function<void(cid_t)> prepare;
    std::function<void(const std::vector<cid_t>&)> after_check;

 private:
    Region& region_;
    Meta meta_;
    std::string key_ = "dax-publication";
};

class DaxPublication : public testing::Test {
 protected:
    Region region;
    EvictionConfig config;
    internal::DList list{true, {1024, 0}, {512, 0}, {768, 0}, config};

    auto
    MakeSlot(std::unique_ptr<TestTranslator> translator) {
        return std::make_shared<CacheSlot<Cell>>(
            std::move(translator), &list, true, true, true, 0ms, 0ms);
    }
    void
    ExpectRefunded() {
        EXPECT_EQ(region.allocator->Usage().reserved, 0);
        EXPECT_TRUE(SemiInlineGet(
            list.ReserveLoadingResourceWithTimeout({1024, 0}, 0ms)));
        list.ReleaseLoadingResource({1024, 0});
    }
};

TEST_F(DaxPublication, FailureAfterTranslatorCheckRejectsActualCacheInstall) {
    auto translator = std::make_unique<TestTranslator>(region);
    std::promise<void> checked, resume;
    auto ready = checked.get_future();
    auto resumed = resume.get_future().share();
    translator->after_check = [&](const auto&) {
        checked.set_value();
        resumed.wait();
    };
    auto slot = MakeSlot(std::move(translator));
    auto pending = std::async(std::launch::async, [&] {
        return ErrorCodeOf([&] { slot->PinOneCellDirect(nullptr, 0); });
    });
    auto status = ready.wait_for(5s);
    if (status == std::future_status::ready) {
        Fail(region);
    }
    resume.set_value();
    EXPECT_EQ(pending.get(), MmapError);
    ASSERT_EQ(status, std::future_status::ready);
    EXPECT_FALSE(region.allocator->Usage().healthy);
    EXPECT_EQ(region.allocator->Usage().allocated, 0);
    ExpectRefunded();
    region.available = true;
    EXPECT_EQ(ErrorCodeOf([&] { slot->PinOneCellDirect(nullptr, 0); }),
              MmapError);
}

TEST_F(DaxPublication, SizePreparationCanProbeAndFailureDoesNotRetainOwner) {
    auto translator = std::make_unique<TestTranslator>(region);
    translator->prepare = [&](cid_t) { Fail(region); };
    auto slot = MakeSlot(std::move(translator));
    EXPECT_EQ(ErrorCodeOf([&] { slot->PinOneCellDirect(nullptr, 0); }),
              MmapError);
    EXPECT_EQ(region.allocator->Usage().allocated, 0);
    ExpectRefunded();
}

TEST_F(DaxPublication, PreparationExceptionLeavesCellRetryable) {
    auto translator = std::make_unique<TestTranslator>(region);
    auto* control = translator.get();
    control->prepare = [](cid_t) {
        ThrowInfo(FileReadFailed, "size preparation failed");
    };
    auto slot = MakeSlot(std::move(translator));
    EXPECT_EQ(ErrorCodeOf([&] { slot->PinOneCellDirect(nullptr, 0); }),
              FileReadFailed);
    EXPECT_EQ(region.allocator->Usage().allocated, 0);
    ExpectRefunded();
    control->prepare = {};
    auto pin = slot->PinOneCellDirect(nullptr, 0);
    ASSERT_NE(pin->get_cell_of(0), nullptr);
    pin.reset();
    EXPECT_TRUE(slot->ManualEvict(0));
    EXPECT_EQ(region.allocator->Usage().allocated, 0);
}

TEST_F(DaxPublication, PartialBatchPreservesOnlyEarlierCommittedCell) {
    auto translator = std::make_unique<TestTranslator>(region);
    translator->prepare = [&](cid_t id) {
        if (id == 1) {
            Fail(region);
        }
    };
    auto slot = MakeSlot(std::move(translator));
    EXPECT_EQ(
        ErrorCodeOf([&] { SemiInlineGet(slot->PinCells(nullptr, {0, 1})); }),
        MmapError);
    EXPECT_EQ(region.allocator->Usage().allocated, 4096);
    ExpectRefunded();
    auto existing = slot->PinOneCellDirect(nullptr, 0);
    EXPECT_EQ(existing->get_cell_of(0)->id, 0);
    existing.reset();
    EXPECT_TRUE(slot->ManualEvict(0));
    EXPECT_EQ(region.allocator->Usage().allocated, 0);
}

TEST_F(DaxPublication, BonusCellCannotPublishAfterFailure) {
    auto translator = std::make_unique<TestTranslator>(region);
    translator->bonus = {1};
    translator->prepare = [&](cid_t id) {
        if (id == 1) {
            Fail(region);
        }
    };
    auto slot = MakeSlot(std::move(translator));
    auto pin = slot->PinOneCellDirect(nullptr, 0);
    EXPECT_EQ(pin->get_cell_of(0)->id, 0);
    EXPECT_EQ(region.allocator->Usage().allocated, 4096);
    EXPECT_EQ(ErrorCodeOf([&] { slot->PinOneCellDirect(nullptr, 1); }),
              MmapError);
    pin.reset();
    EXPECT_TRUE(slot->ManualEvict(0));
    EXPECT_EQ(region.allocator->Usage().allocated, 0);
    ExpectRefunded();
}

TEST_F(DaxPublication, DuplicateResultUsesExistingCellAfterGateCloses) {
    auto translator = std::make_unique<TestTranslator>(region);
    auto* control = translator.get();
    auto slot = MakeSlot(std::move(translator));
    auto existing = slot->PinOneCellDirect(nullptr, 0);
    auto* original = existing->get_cell_of(0);
    control->bonus = {0};
    control->prepare = [&](cid_t id) {
        if (id == 0) {
            Fail(region);
        }
    };
    EXPECT_EQ(ErrorCodeOf([&] { slot->PinOneCellDirect(nullptr, 1); }),
              MmapError);
    EXPECT_EQ(existing->get_cell_of(0), original);
    EXPECT_EQ(region.allocator->Usage().allocated, 4096);
    existing.reset();
    EXPECT_TRUE(slot->ManualEvict(0));
    EXPECT_EQ(region.allocator->Usage().allocated, 0);
    ExpectRefunded();
}

TEST_F(DaxPublication, OptionalGateDoesNotAffectOtherFailureDomains) {
    auto translator = std::make_unique<TestTranslator>(region, false);
    translator->after_check = [&](const auto&) { Fail(region); };
    auto slot = MakeSlot(std::move(translator));
    auto pin = slot->PinOneCellDirect(nullptr, 0);
    EXPECT_NE(pin->get_cell_of(0), nullptr);
    pin.reset();
    EXPECT_TRUE(slot->ManualEvict(0));
    EXPECT_EQ(region.allocator->Usage().allocated, 0);
}

TEST_F(DaxPublication, HealthTransitionDrainsCommitAndClosesAdmission) {
    auto gate = region.allocator->GetPublicationGate();
    auto earlier = gate->Lock();
    region.available = false;
    auto health = std::async(std::launch::async, [&] {
        return ErrorCodeOf([&] { region.allocator->CheckHealthy(true); });
    });
    // A separate thread avoids recursively acquiring the same shared mutex.
    auto later = std::async(std::launch::async, [&] {
        const auto deadline = std::chrono::steady_clock::now() + 5s;
        while (std::chrono::steady_clock::now() < deadline) {
            auto code = ErrorCodeOf([&] { auto guard = gate->Lock(); });
            if (code != 0) {
                return code;
            }
            std::this_thread::yield();
        }
        return 0;
    });
    EXPECT_EQ(later.get(), MmapError);
    EXPECT_EQ(health.wait_for(0ms), std::future_status::timeout);
    earlier.unlock();
    EXPECT_EQ(health.get(), MmapError);
    EXPECT_FALSE(region.allocator->Usage().healthy);
    EXPECT_EQ(ErrorCodeOf([&] { auto guard = gate->Lock(); }), MmapError);
}

class PublicationNode : public internal::ListNode {
 public:
    using ListNode::mark_loaded;
    PublicationNode() : ListNode(nullptr, false) {
    }
    ~PublicationNode() override {
        mark_unload([] {});
    }
    std::string
    key() const override {
        return "publication-node";
    }
};

TEST_F(DaxPublication, InlineWaiterCanLatchFailureAfterSuccessfulCommit) {
    PublicationNode node;
    auto [needs_load, waiting] = node.pin();
    ASSERT_TRUE(needs_load);
    auto future =
        std::move(
            std::get<folly::SemiFuture<internal::ListNode::NodePin>>(waiting))
            .via(&folly::InlineExecutor::instance())
            .thenValue([&](auto pin) {
                Fail(region);
                EXPECT_TRUE(node.is_loaded_or_cached());
            });
    node.mark_loaded([] {}, true, region.allocator->GetPublicationGate().get());
    std::move(future).get();
    EXPECT_FALSE(region.allocator->Usage().healthy);
}

TEST_F(DaxPublication, BonusCanWinLoadingCellBeforeHealthFailure) {
    PublicationNode node;
    auto [needs_load, waiting] = node.pin();
    ASSERT_TRUE(needs_load);
    auto gate = region.allocator->GetPublicationGate();
    int installs = 0;
    node.mark_loaded([&] { ++installs; }, false, gate.get());
    Fail(region);
    node.mark_loaded([&] { ++installs; }, true, gate.get());
    auto pin = SemiInlineGet(std::move(
        std::get<folly::SemiFuture<internal::ListNode::NodePin>>(waiting)));
    EXPECT_EQ(installs, 1);
}
TEST_F(DaxPublication, CrossThreadLeaseDrainsAlongsideCacheGuard) {
    auto gate = region.allocator->GetPublicationGate();
    auto lease = gate->AcquireLease();
    auto guard = gate->Lock();
    region.available = false;
    auto health = std::async(std::launch::async, [&] {
        return ErrorCodeOf([&] { region.allocator->CheckHealthy(true); });
    });
    auto deadline = std::chrono::steady_clock::now() + 5s;
    int code = 0;
    while (code == 0 && std::chrono::steady_clock::now() < deadline) {
        code = ErrorCodeOf([&] { auto later = gate->AcquireLease(); });
        std::this_thread::yield();
    }
    EXPECT_EQ(code, MmapError);
    guard.unlock();
    EXPECT_EQ(health.wait_for(0ms), std::future_status::timeout);
    std::thread release([lease = std::move(lease)]() mutable { lease.unlock(); });
    release.join();
    EXPECT_EQ(health.get(), MmapError);
    EXPECT_FALSE(region.allocator->Usage().healthy);
}

TEST_F(DaxPublication, IndexRegistryRejectsClosedAdmissionAndAllowsCleanup) {
    auto storage = std::make_shared<IndexMmapStorage>(region.allocator);
    auto prior = storage->CreatePayload("prior", 4096);
    auto* mapped = storage->MapPath("prior", 4096);
    prior = {};
    auto pending = storage->CreatePayload("pending", 4096);
    pending = {};
    region.allocator->GetPublicationGate()->Close(std::make_exception_ptr(
        SegcoreError(MmapError, "publication rejected")));
    EXPECT_EQ(ErrorCodeOf([&] { storage->MapPath("pending", 4096); }), MmapError);
    EXPECT_EQ(ErrorCodeOf([&] { storage->GetPayload("pending"); }), MmapError);
    EXPECT_EQ(ErrorCodeOf([&] { storage->MapFile("pending"); }), MmapError);
    EXPECT_EQ(ErrorCodeOf([&] { storage->Allocate(4096); }), MmapError);
    EXPECT_EQ(ErrorCodeOf([&] { storage->CreatePayload("late", 4096); }), MmapError);
    EXPECT_EQ(storage->MappedBytes(), 4096);
    EXPECT_TRUE(storage->HasPayload("pending"));
    EXPECT_FALSE(storage->HasPayload("late"));
    auto pin = storage->Pin(mapped);
    EXPECT_EQ(storage->Unmap(mapped, 4096), 0);
    storage->ClearPayloads();
    EXPECT_EQ(region.allocator->Usage().allocated, 4096);
    pin = {};
    EXPECT_EQ(region.allocator->Usage().allocated, 0);
}

TEST_F(DaxPublication, FailedPayloadFinishRetainsCleanupOwnership) {
    auto storage = std::make_shared<IndexMmapStorage>(region.allocator);
    {
        IndexPayloadWriter writer(storage, "pending", 1);
        uint8_t byte = 1;
        writer.Write(&byte, 1);
        region.allocator->GetPublicationGate()->Close(std::make_exception_ptr(
            SegcoreError(MmapError, "post-probe publication failure")));
        EXPECT_EQ(ErrorCodeOf([&] { writer.Finish(); }), MmapError);
    }
    EXPECT_FALSE(storage->HasPayload("pending"));
    EXPECT_EQ(region.allocator->Usage().allocated, 0);
}

TEST_F(DaxPublication, FailedTargetCommitRetainsCleanupOwnership) {
    auto storage = std::make_shared<IndexMmapStorage>(region.allocator);
    IndexFileTarget target("pending", 1, true, storage);
    target.Prepare(io::Priority::MIDDLE);
    uint8_t byte = 1;
    target.WriteAt(0, &byte, 1);
    target.Finish();
    region.allocator->GetPublicationGate()->Close(std::make_exception_ptr(
        SegcoreError(MmapError, "post-finish publication failure")));
    EXPECT_EQ(ErrorCodeOf([&] { target.Commit(); }), MmapError);
    EXPECT_FALSE(target.Committed());
    target.Cleanup();
    EXPECT_FALSE(storage->HasPayload("pending"));
    EXPECT_EQ(region.allocator->Usage().allocated, 0);
}

TEST_F(DaxPublication, CLeaseSurvivesThreadMigrationAndPreservesFailureCode) {
    DaxPublicationTestPeer override(region.allocator);
    void* lease = nullptr;
    auto acquired = AcquireMmapPublication(&lease);
    ASSERT_EQ(acquired.error_code, 0);
    ASSERT_NE(lease, nullptr);
    region.available = false;
    auto health = std::async(std::launch::async, [&] {
        return ErrorCodeOf([&] { region.allocator->CheckHealthy(true); });
    });
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    int code = 0;
    while (code == 0 && std::chrono::steady_clock::now() < deadline) {
        code = ErrorCodeOf([&] { auto guard = region.allocator->GetPublicationGate()->AcquireLease(); });
        std::this_thread::yield();
    }
    EXPECT_EQ(code, MmapError);
    EXPECT_EQ(health.wait_for(0ms), std::future_status::timeout);
    std::thread release([&] { ReleaseMmapPublication(lease); });
    release.join();
    EXPECT_EQ(health.get(), MmapError);
    auto rejected = AcquireMmapPublication(&lease);
    EXPECT_EQ(rejected.error_code, MmapError);
    EXPECT_EQ(lease, nullptr);
    std::free(const_cast<char*>(rejected.error_msg));
    ReleaseMmapPublication(nullptr);
}

}  // namespace
}  // namespace milvus::storage
