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

#include <sys/types.h>
#include <atomic>
#include <memory>
#include <mutex>
#include <unordered_map>

#include "storage/DaxRegionManager.h"

namespace milvus::storage {

// Views retain their allocations after this object is destroyed.
class IndexMmapStorage {
 public:
    IndexMmapStorage();
    explicit IndexMmapStorage(std::shared_ptr<DaxRegionManager> allocator);
    IndexMmapStorage(const IndexMmapStorage&) = delete;
    IndexMmapStorage&
    operator=(const IndexMmapStorage&) = delete;

    // File mappings use MAP_FAILED/errno; DAX failures throw SegcoreError.
    void*
    Map(void* address, size_t bytes, int prot, int flags, int fd, off_t offset);
    int
    Unmap(void* address, size_t bytes) noexcept;

    MmapMemoryView
    Pin(const void* address) const;
    MmapMemoryView
    MapFile(const std::string& path);
    MmapMemoryView
    Allocate(size_t bytes);
    MmapMemoryView
    CreatePayload(const std::string& name, size_t bytes);
    MmapMemoryView
    GetPayload(const std::string& name) const;
    bool
    HasPayload(const std::string& name) const;
    bool
    FilelessLoad() const;
    void
    ClearPayloads() noexcept;
    void
    RemovePayload(const std::string& name) noexcept;
    void
    CheckHealthy() const;
    // Do not probe health, allocate, or release DAX owners while holding this guard.
    cachinglayer::PublicationGate::Guard
    LockPublication() const {
        return allocator_ ? allocator_->GetPublicationGate()->Lock()
                          : cachinglayer::PublicationGate::Guard{};
    }
    void*
    MapPath(const std::string& path, size_t bytes);
    bool
    HasMapped() const;
    size_t
    MappedBytes() const;
    size_t
    DaxBytes() const {
        return dax_bytes_->load(std::memory_order_relaxed);
    }
    bool
    IsDax() const {
        return allocator_ != nullptr;
    }

 private:
    MmapMemoryView
    Track(MmapMemoryView view);
    std::shared_ptr<DaxRegionManager> allocator_;
    std::shared_ptr<std::atomic<size_t>> dax_bytes_ =
        std::make_shared<std::atomic<size_t>>(0);
    mutable std::mutex mutex_;
    std::unordered_map<const void*, MmapMemoryView> mappings_;
    std::unordered_map<std::string, MmapMemoryView> payloads_;
    bool has_mapped_ = false;
    bool fileless_load_ = false;
};
}  // namespace milvus::storage
