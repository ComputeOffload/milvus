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
#include <barrier>
#include <future>
#include "cachinglayer/CacheSlot.h"
#include "common/Chunk.h"
#include "common/type_c.h"
#include "storage/IndexMmapStorage.h"
#include "test_utils/DaxTestUtils.h"

namespace milvus::storage {
namespace {
using namespace cachinglayer;
using namespace std::chrono_literals;

class DaxTranslator : public Translator<Chunk> {
 public:
    DaxTranslator(std::shared_ptr<DaxRegionManager> allocator,
                  CacheWarmupPolicy policy,
                  bool cancel)
        : allocator_(std::move(allocator)),
          cancel_(cancel),
          meta_(StorageType::MIXED,
                CellIdMappingMode::IDENTICAL,
                CellDataType::SCALAR_FIELD,
                policy,
                true) {
        meta_.publication_gate = allocator_->GetPublicationGate();
    }
    size_t
    num_cells() const override {
        return 3;
    }
    cid_t
    cell_id_of(cachinglayer::uid_t uid) const override {
        return uid;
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
    std::vector<std::pair<cid_t, std::unique_ptr<Chunk>>>
    get_cells(OpContext*, const std::vector<cid_t>& ids) override {
        std::vector<std::pair<cid_t, std::unique_ptr<Chunk>>> result;
        for (auto id : ids) {
            auto view = allocator_->Allocate(4096, 4096);
            *reinterpret_cast<int64_t*>(view.data()) = id + 10;
            auto guard = std::make_shared<ChunkMmapGuard>(view);
            result.emplace_back(id,
                                std::make_unique<FixedWidthChunk>(
                                    1,
                                    1,
                                    reinterpret_cast<char*>(view.data()),
                                    4096,
                                    sizeof(int64_t),
                                    false,
                                    std::move(guard)));
            if (cancel_)
                ThrowInfo(FollyCancel, "cancel after allocating DAX cell");
        }
        return result;
    }

 private:
    std::shared_ptr<DaxRegionManager> allocator_;
    bool cancel_;
    Meta meta_;
    std::string key_ = "dax-lifecycle";
};

auto
MakeSlot(test::DaxTestRegion& region,
         internal::DList* list,
         CacheWarmupPolicy policy = CacheWarmupPolicy_Disable,
         bool cancel = false) {
    return std::make_shared<CacheSlot<Chunk>>(
        std::make_unique<DaxTranslator>(region.allocator, policy, cancel),
        list,
        true,
        true,
        true,
        0ms,
        0ms);
}

TEST(DaxCacheLifecycle, ResourceArithmeticAndDetachedIndexOwners) {
    static_assert(sizeof(CResourceUsage) == 2 * sizeof(int64_t));
    ResourceUsage a{3, 5, 7}, b{2, 4, 6};
    EXPECT_EQ(a + b, (ResourceUsage{5, 9, 13}));
    EXPECT_EQ(a - b, (ResourceUsage{1, 1, 1}));
    EXPECT_EQ(b * 2, (ResourceUsage{4, 8, 12}));
    EXPECT_FALSE((ResourceUsage{99, 99, 5}).CanHold(b));
    EXPECT_TRUE((ResourceUsage{0, 0, 7}).AnyGTZero());
    EXPECT_FALSE((ResourceUsage{0, 0, -1}).AllGEZero());
    std::atomic<ResourceUsage> counter{};
    counter += a;
    counter -= b;
    EXPECT_EQ(counter.load(), (ResourceUsage{1, 1, 1}));
    test::DaxTestRegion region;
    IndexMmapStorage storage(region.allocator);
    auto first = storage.Allocate(123);
    auto pin = first;
    EXPECT_EQ(storage.DaxBytes(), 123);
    first = {};
    EXPECT_EQ(storage.DaxBytes(), 123);
    pin = {};
    EXPECT_EQ(storage.DaxBytes(), 0);
    EXPECT_EQ(region.allocator->Usage().allocated, 0);
}

TEST(DaxCacheLifecycle, LazyPinEvictionReloadAndReplacement) {
    test::DaxTestRegion region;
    EvictionConfig config;
    config.overloaded_memory_threshold_percentage = 1.0;
    internal::DList list(true, {64, 0}, {32, 0}, {48, 0}, config);
    auto slot = MakeSlot(region, &list);
    slot->Warmup(nullptr);
    EXPECT_EQ(region.allocator->Usage().allocated, 0);
    auto pin = SemiInlineGet(slot->PinCells(nullptr, {0}));
    EXPECT_EQ(region.allocator->Usage().allocated, 4096);
    EXPECT_FALSE(slot->ManualEvict(0));
    pin.reset();
    EXPECT_TRUE(slot->ManualEvict(0));
    EXPECT_EQ(region.allocator->Usage().allocated, 0);
    pin = SemiInlineGet(slot->PinCells(nullptr, {0}));
    auto old = std::weak_ptr(slot);
    slot = MakeSlot(region, &list);
    EXPECT_FALSE(old.expired());
    EXPECT_EQ(region.allocator->Usage().allocated, 4096);
    pin.reset();
    EXPECT_TRUE(old.expired());
    EXPECT_EQ(region.allocator->Usage().allocated, 0);
}

class CancelAfterLoadTranslator : public DaxTranslator {
 public:
    CancelAfterLoadTranslator(std::shared_ptr<DaxRegionManager> allocator,
                              folly::CancellationSource& source)
        : DaxTranslator(std::move(allocator), CacheWarmupPolicy_Disable, false),
          source_(source) {
    }
    std::vector<std::pair<cid_t, std::unique_ptr<Chunk>>>
    get_cells(OpContext* ctx, const std::vector<cid_t>& ids) override {
        auto result = DaxTranslator::get_cells(ctx, ids);
        source_.requestCancellation();
        return result;
    }
 private:
    folly::CancellationSource& source_;
};

TEST(DaxCacheLifecycle, CancellationDuringLoadDoesNotPublishOrRetainCell) {
    test::DaxTestRegion region;
    EvictionConfig config;
    config.overloaded_memory_threshold_percentage = 1.0;
    internal::DList list(true, {64, 0}, {32, 0}, {48, 0}, config);
    folly::CancellationSource source;
    OpContext ctx(source.getToken());
    auto slot = std::make_shared<CacheSlot<Chunk>>(
        std::make_unique<CancelAfterLoadTranslator>(region.allocator, source),
        &list, true, true, true, 0ms, 0ms);
    try {
        SemiInlineGet(slot->PinCells(&ctx, {0}));
        FAIL() << "expected cancellation after loading";
    } catch (const SegcoreError& error) {
        EXPECT_EQ(error.get_error_code(), FollyCancel);
    }
    EXPECT_EQ(region.allocator->Usage().allocated, 0);
    EXPECT_EQ(region.allocator->Usage().reserved, 0);
    EXPECT_TRUE(SemiInlineGet(list.ReserveLoadingResourceWithTimeout({64, 0}, 0ms)));
    list.ReleaseLoadingResource({64, 0});
    auto pin = SemiInlineGet(slot->PinCells(nullptr, {0}));
    EXPECT_EQ(region.allocator->Usage().allocated, 4096);
    pin.reset();
    EXPECT_TRUE(slot->ManualEvict(0));
    EXPECT_EQ(region.allocator->Usage().allocated, 0);
}

TEST(DaxCacheLifecycle, FailedWarmupAndCancellationRefundAllOwners) {
    for (bool cancel : {false, true}) {
        SCOPED_TRACE(cancel);
        test::DaxTestRegion region(8192);
        EvictionConfig config;
        config.overloaded_memory_threshold_percentage = 1.0;
        internal::DList list(true, {64, 0}, {32, 0}, {48, 0}, config);
        auto slot = MakeSlot(region, &list, CacheWarmupPolicy_Sync, cancel);
        try {
            slot->Warmup(nullptr);
            FAIL() << "expected capacity or cancellation failure";
        } catch (const SegcoreError& e) {
            EXPECT_EQ(e.get_error_code(),
                      cancel ? FollyCancel : InsufficientResource);
        }
        slot.reset();
        EXPECT_EQ(region.allocator->Usage().allocated, 0);
        EXPECT_EQ(region.allocator->Usage().reserved, 0);
        EXPECT_TRUE(SemiInlineGet(
            list.ReserveLoadingResourceWithTimeout({64, 0}, 0ms)));
        list.ReleaseLoadingResource({64, 0});
    }
}

TEST(DaxCacheLifecycle, AsyncWarmupCapacityFailureCanRetryOneCell) {
    test::DaxTestRegion region(8192);
    EvictionConfig config;
    config.overloaded_memory_threshold_percentage = 1.0;
    internal::DList list(true, {1024, 0}, {512, 0}, {768, 0}, config);
    auto slot = MakeSlot(region, &list, CacheWarmupPolicy_Async);
    auto pool = std::make_shared<folly::CPUThreadPoolExecutor>(1);
    slot->Warmup(nullptr, pool);
    pool->join();
    EXPECT_EQ(region.allocator->Usage().allocation_failures, 1);
    EXPECT_EQ(region.allocator->Usage().allocated, 0);
    EXPECT_EQ(region.allocator->Usage().reserved, 0);
    auto pin = SemiInlineGet(slot->PinCells(nullptr, {0}));
    EXPECT_EQ(region.allocator->Usage().allocated, 4096);
    pin.reset();
    EXPECT_TRUE(slot->ManualEvict(0));
    EXPECT_EQ(region.allocator->Usage().allocated, 0);
    EXPECT_TRUE(SemiInlineGet(
        list.ReserveLoadingResourceWithTimeout({1024, 0}, 0ms)));
    list.ReleaseLoadingResource({1024, 0});
}

class PausedTranslator : public DaxTranslator {
 public:
    PausedTranslator(std::shared_ptr<DaxRegionManager> allocator,
                     std::promise<void>& entered,
                     std::shared_future<void> resume)
        : DaxTranslator(std::move(allocator), CacheWarmupPolicy_Async, false),
          entered_(entered),
          resume_(std::move(resume)) {
    }
    std::vector<std::pair<cid_t, std::unique_ptr<Chunk>>>
    get_cells(OpContext* ctx, const std::vector<cid_t>& ids) override {
        auto result = DaxTranslator::get_cells(ctx, ids);
        entered_.set_value();
        resume_.wait();
        return result;
    }

 private:
    std::promise<void>& entered_;
    std::shared_future<void> resume_;
};

TEST(DaxCacheLifecycle, CancelAsyncWarmupPreservesUnrelatedOwner) {
    test::DaxTestRegion region(16384);
    auto old = region.allocator->Allocate(4096, 4096);
    old.data()[0] = 81;
    EvictionConfig config;
    config.overloaded_memory_threshold_percentage = 1.0;
    internal::DList list(true, {1024, 0}, {512, 0}, {768, 0}, config);
    std::promise<void> entered, resume;
    auto ready = entered.get_future();
    auto slot = std::make_shared<CacheSlot<Chunk>>(
        std::make_unique<PausedTranslator>(
            region.allocator, entered, resume.get_future().share()),
        &list, true, true, true, 0ms, 0ms);
    auto pool = std::make_shared<folly::CPUThreadPoolExecutor>(1);
    slot->Warmup(nullptr, pool);
    auto status = ready.wait_for(5s);
    if (status == std::future_status::ready) {
        EXPECT_EQ(region.allocator->Usage().allocated, 16384);
        slot->CancelWarmup();
    }
    resume.set_value();
    pool->join();
    ASSERT_EQ(status, std::future_status::ready);
    EXPECT_EQ(region.allocator->Usage().allocated, 4096);
    EXPECT_EQ(region.allocator->Usage().reserved, 0);
    EXPECT_EQ(old.data()[0], 81);
    EXPECT_TRUE(SemiInlineGet(
        list.ReserveLoadingResourceWithTimeout({1024, 0}, 0ms)));
    list.ReleaseLoadingResource({1024, 0});
    old = {};
    EXPECT_EQ(region.allocator->Usage().available, 16384);
}

class ConcurrentTranslator : public DaxTranslator {
 public:
    ConcurrentTranslator(std::shared_ptr<DaxRegionManager> allocator,
                         std::barrier<>& first_cell)
        : DaxTranslator(std::move(allocator), CacheWarmupPolicy_Disable, false),
          first_cell_(first_cell) {
    }
    std::vector<std::pair<cid_t, std::unique_ptr<Chunk>>>
    get_cells(OpContext* ctx, const std::vector<cid_t>& ids) override {
        auto result = DaxTranslator::get_cells(ctx, {ids.at(0)});
        first_cell_.arrive_and_wait();
        auto rest = DaxTranslator::get_cells(
            ctx, std::vector<cid_t>(ids.begin() + 1, ids.end()));
        for (auto& cell : rest) {
            result.push_back(std::move(cell));
        }
        return result;
    }

 private:
    std::barrier<>& first_cell_;
};

TEST(DaxCacheLifecycle, ConcurrentLoadsFailOnlyTheLosingLoad) {
    test::DaxTestRegion region(16384);
    auto old = region.allocator->Allocate(4096, 4096);
    old.data()[0] = 37;
    EvictionConfig config;
    config.overloaded_memory_threshold_percentage = 1.0;
    internal::DList list(true, {1024, 0}, {512, 0}, {768, 0}, config);
    std::barrier first_cell(2);
    auto make = [&] {
        return std::make_shared<CacheSlot<Chunk>>(
            std::make_unique<ConcurrentTranslator>(region.allocator, first_cell),
            &list, true, true, true, 0ms, 0ms);
    };
    auto a = make(), b = make();
    auto load = [](auto slot) -> std::shared_ptr<CellAccessor<Chunk>> {
        try {
            return SemiInlineGet(slot->PinCells(nullptr, {0, 1}));
        } catch (const SegcoreError& error) {
            EXPECT_EQ(error.get_error_code(), InsufficientResource);
            return nullptr;
        }
    };
    auto first = std::async(std::launch::async, load, a);
    auto second = std::async(std::launch::async, load, b);
    auto first_pin = first.get(), second_pin = second.get();
    EXPECT_NE(bool(first_pin), bool(second_pin));
    EXPECT_EQ(region.allocator->Usage().allocation_failures, 1);
    EXPECT_EQ(region.allocator->Usage().allocated, 3 * 4096);
    EXPECT_EQ(region.allocator->Usage().reserved, 0);
    EXPECT_EQ(old.data()[0], 37);
    a.reset();
    b.reset();
    EXPECT_EQ(region.allocator->Usage().allocated, 3 * 4096);
    first_pin.reset();
    second_pin.reset();
    EXPECT_EQ(region.allocator->Usage().allocated, 4096);
    old = {};
    EXPECT_EQ(region.allocator->Usage().available, 16384);
    EXPECT_TRUE(SemiInlineGet(
        list.ReserveLoadingResourceWithTimeout({1024, 0}, 0ms)));
    list.ReleaseLoadingResource({1024, 0});
}

class SharedLoadTranslator : public DaxTranslator {
 public:
    SharedLoadTranslator(std::shared_ptr<DaxRegionManager> allocator,
                         std::promise<void>& entered,
                         std::shared_future<void> resume,
                         std::promise<void>& readers_registered,
                         int readers)
        : DaxTranslator(std::move(allocator), CacheWarmupPolicy_Disable, false),
          entered_(entered),
          resume_(std::move(resume)),
          readers_registered_(readers_registered),
          readers_(readers) {
    }

    int64_t
    cells_storage_bytes(const std::vector<cid_t>&) const override {
        // Arm after construction; Count() is also called by CacheCell's constructor.
        if (observe_readers.load() &&
            registered_.fetch_add(1) + 1 == readers_) {
            readers_registered_.set_value();
        }
        return 0;
    }

    std::vector<std::pair<cid_t, std::unique_ptr<Chunk>>>
    get_cells(OpContext* ctx, const std::vector<cid_t>& ids) override {
        auto result = DaxTranslator::get_cells(ctx, ids);
        if (loads.fetch_add(1) == 0) {
            entered_.set_value();
            resume_.wait();
        }
        return result;
    }

    std::atomic<bool> observe_readers{false};
    std::atomic<int> loads{0};

 private:
    std::promise<void>& entered_;
    std::shared_future<void> resume_;
    std::promise<void>& readers_registered_;
    const int readers_;
    mutable std::atomic<int> registered_{0};
};

void
CheckSharedLoad(bool cancel) {
    constexpr int readers = 16;
    test::DaxTestRegion region(16384);
    auto unrelated = region.allocator->Allocate(4096, 4096);
    unrelated.data()[0] = 59;
    EvictionConfig config;
    config.overloaded_memory_threshold_percentage = 1.0;
    internal::DList list(true, {1024, 0}, {512, 0}, {768, 0}, config);
    std::promise<void> entered, resume, readers_registered;
    auto entered_future = entered.get_future();
    auto readers_future = readers_registered.get_future();
    auto translator =
        std::make_unique<SharedLoadTranslator>(region.allocator,
                                               entered,
                                               resume.get_future().share(),
                                               readers_registered,
                                               readers);
    auto* observed = translator.get();
    auto slot = std::make_shared<CacheSlot<Chunk>>(
        std::move(translator), &list, true, true, true, 0ms, 0ms);
    observed->observe_readers = true;
    folly::CancellationSource source;
    OpContext ctx(source.getToken());
    using Pin = std::shared_ptr<CellAccessor<Chunk>>;
    using Result = std::pair<int, Pin>;
    auto read = [&slot](OpContext* context) -> Result {
        try {
            return {0, slot->PinOneCellDirect(context, 0)};
        } catch (const SegcoreError& error) {
            return {error.get_error_code(), nullptr};
        }
    };
    std::vector<std::future<Result>> results;
    results.push_back(std::async(std::launch::async, read, &ctx));
    auto entered_status = entered_future.wait_for(10s);
    for (int i = 1; i < readers; ++i) {
        results.push_back(std::async(std::launch::async, read, nullptr));
    }
    auto readers_status = readers_future.wait_for(10s);
    EXPECT_EQ(observed->loads.load(), 1);
    EXPECT_EQ(region.allocator->Usage().allocated, 8192);
    if (cancel) {
        source.requestCancellation();
    }
    resume.set_value();
    std::vector<Pin> pins;
    for (auto& result : results) {
        auto [code, pin] = result.get();
        EXPECT_EQ(code, cancel ? FollyCancel : 0);
        EXPECT_EQ(bool(pin), !cancel);
        if (pin) {
            pins.push_back(std::move(pin));
        }
    }
    ASSERT_EQ(entered_status, std::future_status::ready);
    ASSERT_EQ(readers_status, std::future_status::ready);
    EXPECT_EQ(observed->loads.load(), 1);
    EXPECT_EQ(region.allocator->Usage().allocated, cancel ? 4096 : 8192);
    EXPECT_EQ(region.allocator->Usage().reserved, 0);
    EXPECT_EQ(unrelated.data()[0], 59);
    EXPECT_TRUE(
        SemiInlineGet(list.ReserveLoadingResourceWithTimeout({1024, 0}, 0ms)));
    list.ReleaseLoadingResource({1024, 0});

    if (cancel) {
        pins.push_back(slot->PinOneCellDirect(nullptr, 0));
        EXPECT_EQ(observed->loads.load(), 2);
    }
    ASSERT_FALSE(pins.empty());
    auto* cell = pins.front()->get_cell_of(0);
    for (const auto& pin : pins) {
        EXPECT_EQ(pin->get_cell_of(0), cell);
        EXPECT_EQ(*reinterpret_cast<const int64_t*>(cell->ValueAt(0)), 10);
        EXPECT_TRUE(region.Contains(cell->ValueAt(0)));
    }
    EXPECT_FALSE(slot->ManualEvict(0));
    pins.resize(1);
    EXPECT_FALSE(slot->ManualEvict(0));
    auto weak_slot = std::weak_ptr(slot);
    slot.reset();
    EXPECT_FALSE(weak_slot.expired());
    EXPECT_EQ(region.allocator->Usage().allocated, 8192);
    pins.clear();
    EXPECT_TRUE(weak_slot.expired());
    EXPECT_EQ(region.allocator->Usage().allocated, 4096);
    unrelated = {};
    EXPECT_EQ(region.allocator->Usage().available, 16384);
}

TEST(DaxCacheLifecycle, SameCellReadersShareOneLoadAndRetainLastPin) {
    CheckSharedLoad(false);
}

TEST(DaxCacheLifecycle, SharedLoadCancellationReachesAllWaitersAndCanRetry) {
    CheckSharedLoad(true);
}
}  // namespace
}  // namespace milvus::storage
