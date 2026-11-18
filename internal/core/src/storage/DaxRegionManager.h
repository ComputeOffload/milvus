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

#pragma once

#include <memory>
#include "cachinglayer/PublicationGate.h"
#include "storage/MmapBackend.h"

namespace milvus::storage {
namespace dax_detail {
struct AllocatorState;
struct AllocationLease;
}  // namespace dax_detail

struct DaxUsage {
    size_t total{0};
    size_t allocated{0};
    size_t reserved{0};
    size_t available{0};
    size_t largest_free{0};
    uint64_t allocation_failures{0};
    size_t allocated_payload{0};
    size_t reserved_payload{0};
    bool healthy{true};
};

class DaxReservation {
 public:
    DaxReservation() = default;
    DaxReservation(const DaxReservation&) = delete;
    DaxReservation&
    operator=(const DaxReservation&) = delete;
    DaxReservation(DaxReservation&& other) noexcept;
    DaxReservation&
    operator=(DaxReservation&& other) noexcept;
    ~DaxReservation() = default;
    MmapMemoryView
    Commit();
    void
    Cancel() noexcept;

 private:
    friend class DaxRegionManager;
    explicit DaxReservation(std::shared_ptr<dax_detail::AllocationLease> lease);
    std::shared_ptr<dax_detail::AllocationLease> lease_;
};

class DaxRegionManager {
 public:
    explicit DaxRegionManager(MmapRegion region);
    DaxRegionManager(const DaxRegionManager&) = delete;
    DaxRegionManager&
    operator=(const DaxRegionManager&) = delete;
    DaxReservation
    Reserve(size_t payload_bytes, size_t alignment = alignof(std::max_align_t));
    MmapMemoryView
    Allocate(size_t payload_bytes,
             size_t alignment = alignof(std::max_align_t));
    DaxUsage
    Usage() const;
    // Failures remain latched until restart.
    void
    CheckHealthy(bool force = false) const;

    std::shared_ptr<cachinglayer::PublicationGate>
    GetPublicationGate() const;

 private:
    std::shared_ptr<dax_detail::AllocatorState> state_;
};
}  // namespace milvus::storage
