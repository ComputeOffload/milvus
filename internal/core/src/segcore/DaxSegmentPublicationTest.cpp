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
#include <future>
#include <thread>
#include "segcore/ChunkedSegmentSealedImpl.h"
#include "segcore/SegmentGrowingImpl.h"
#include "storage/DaxRegionManager.h"
#include "test_utils/DaxTestUtils.h"

namespace milvus::segcore {
using namespace std::chrono_literals;

class DaxSegmentPublicationTestPeer {
 public:
    static void
    Gate(ChunkedSegmentSealedImpl& segment,
         std::shared_ptr<cachinglayer::PublicationGate> gate) {
        segment.publication_gate_ = std::move(gate);
    }
    static void
    Gate(SegmentGrowingImpl& segment,
         std::shared_ptr<cachinglayer::PublicationGate> gate) {
        segment.publication_gate_ = std::move(gate);
    }
    static void
    Publish(ChunkedSegmentSealedImpl& segment, Timestamp ts) {
        auto next =
            segment.ClonePublishedState(segment.CapturePublishedState());
        next->commit_ts = ts;
        segment.PublishStateOnline(std::move(next));
    }
    static void
    Clear(ChunkedSegmentSealedImpl& segment) {
        segment.ClearPublishedStateLocked();
    }
    static auto
    Read(ChunkedSegmentSealedImpl& segment) {
        return segment.operation_gate_.AcquireRead({}, segment.id_);
    }
    static bool
    Pending(ChunkedSegmentSealedImpl& segment) {
        return segment.operation_gate_.WriterPending();
    }
    static auto
    Generation(ChunkedSegmentSealedImpl& segment) {
        return segment.operation_gate_.PublishedGeneration();
    }
    static void
    OnRetire(ChunkedSegmentSealedImpl& segment, std::function<void()> fn) {
        auto state = segment.CapturePublishedState();
        auto* ptr = state.get();
        std::shared_ptr<const ChunkedSegmentSealedImpl::PublishedSegmentState>
            wrapped(ptr,
                    [state = std::move(state),
                     fn = std::move(fn)](const auto*) { fn(); });
        std::atomic_store(&segment.published_state_, std::move(wrapped));
    }
};

namespace {
using Peer = DaxSegmentPublicationTestPeer;
auto
SchemaForTest() {
    auto schema = std::make_shared<Schema>();
    auto pk = schema->AddDebugField("pk", DataType::INT64);
    schema->set_primary_field_id(pk);
    return schema;
}
void
Close(const std::shared_ptr<cachinglayer::PublicationGate>& gate) {
    gate->Close(std::make_exception_ptr(
        SegcoreError(MmapError, "test device unavailable")));
}
template <typename Fn>
int
Code(Fn&& fn) {
    try {
        fn();
        return 0;
    } catch (const SegcoreError& error) {
        return error.get_error_code();
    }
}

TEST(DaxSegmentPublication, FailedInstallPreservesSnapshotAndAllowsRetirement) {
    ChunkedSegmentSealedImpl segment(
        SchemaForTest(), nullptr, SegcoreConfig::default_config(), 100);
    auto gate = std::make_shared<cachinglayer::PublicationGate>();
    Peer::Gate(segment, gate);
    Peer::Publish(segment, 10);
    auto generation = Peer::Generation(segment);
    Close(gate);
    EXPECT_EQ(Code([&] { Peer::Publish(segment, 20); }), MmapError);
    EXPECT_EQ(segment.GetCommitTimestamp(), 10);
    EXPECT_EQ(Peer::Generation(segment), generation);
    EXPECT_NO_THROW(Peer::Clear(segment));
    EXPECT_EQ(Peer::Generation(segment), generation + 1);
}

TEST(DaxSegmentPublication, ReadDrainDoesNotHoldDaxPublicationGuard) {
    ChunkedSegmentSealedImpl segment(
        SchemaForTest(), nullptr, SegcoreConfig::default_config(), 101);
    auto gate = std::make_shared<cachinglayer::PublicationGate>();
    Peer::Gate(segment, gate);
    auto reader = Peer::Read(segment);
    auto publish = std::async(std::launch::async, [&] {
        return Code([&] { Peer::Publish(segment, 20); });
    });
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    while (!Peer::Pending(segment) &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::yield();
    }
    EXPECT_TRUE(Peer::Pending(segment));
    Close(gate);
    reader.reset();
    EXPECT_EQ(publish.get(), MmapError);
    EXPECT_EQ(Peer::Generation(segment), 0);
}

TEST(DaxSegmentPublication, ReplacedOwnerIsDestroyedOutsideDaxGuard) {
    ChunkedSegmentSealedImpl segment(
        SchemaForTest(), nullptr, SegcoreConfig::default_config(), 102);
    auto gate = std::make_shared<cachinglayer::PublicationGate>();
    Peer::Gate(segment, gate);
    bool retired = false;
    Peer::OnRetire(segment, [&] {
        Close(
            gate);
        retired = true;
    });
    Peer::Publish(segment, 20);
    EXPECT_TRUE(retired);
    EXPECT_EQ(segment.GetCommitTimestamp(), 20);
    EXPECT_EQ(Code([&] { Peer::Publish(segment, 30); }), MmapError);
}

TEST(DaxSegmentPublication, FailedGrowingAppendDoesNotAdvanceQueryPrefix) {
    auto schema = SchemaForTest();
    SegmentGrowingImpl segment(
        schema, nullptr, SegcoreConfig::default_config(), 103);
    auto gate = std::make_shared<cachinglayer::PublicationGate>();
    Peer::Gate(segment, gate);
    auto append = [&](int64_t pk) {
        InsertRecordProto rows;
        rows.set_num_rows(1);
        auto* field = rows.add_fields_data();
        field->set_field_id(schema->get_primary_field_id()->get());
        field->set_type(proto::schema::DataType::Int64);
        field->mutable_scalars()->mutable_long_data()->add_data(pk);
        Timestamp ts = pk;
        auto offset = segment.PreInsert(1);
        segment.Insert(offset, 1, &pk, &ts, &rows);
    };
    append(1);
    Close(gate);
    EXPECT_EQ(Code([&] { append(2); }), MmapError);
    EXPECT_EQ(segment.get_row_count(), 1);
    EXPECT_EQ(segment.get_active_count(100), 1);
    EXPECT_TRUE(segment.get_insert_record().contain(PkType(int64_t(2))));
    IdArray ids;
    ids.mutable_int_id()->add_data(2);
    BitsetType bits(segment.get_active_count(100), false);
    segment.search_ids(bits, ids);
    EXPECT_EQ(bits.count(), 0);
}
}  // namespace
}  // namespace milvus::segcore
