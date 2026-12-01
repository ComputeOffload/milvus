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

#include <cstdlib>
#include <cstdint>
#include <memory>

#include "storage/DaxRegionManager.h"

namespace milvus::test {
struct DaxTestRegion {
    explicit DaxTestRegion(size_t bytes = 16 * 1024 * 1024) : size(bytes) {
        base = static_cast<uint8_t*>(std::aligned_alloc(4096, bytes));
        if (!base)
            throw std::bad_alloc();
        storage::MmapMemoryView region(std::shared_ptr<void>(base, std::free),
                                       base,
                                       bytes,
                                       bytes,
                                       storage::MmapBackendKind::Dax);
        allocator = std::make_shared<storage::DaxRegionManager>(
            storage::MmapRegion{std::move(region), 4096});
    }
    bool
    Contains(const void* address) const {
        auto value = reinterpret_cast<uintptr_t>(address);
        auto begin = reinterpret_cast<uintptr_t>(base);
        return value >= begin && value - begin < size;
    }
    uint8_t* base;
    size_t size;
    std::shared_ptr<storage::DaxRegionManager> allocator;
};
}  // namespace milvus::test
