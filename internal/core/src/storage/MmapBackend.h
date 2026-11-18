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

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>

namespace milvus::storage {

struct MmapConfig;

enum class MmapBackendKind { File, Dax };

// Release through the owner; never munmap a DAX suballocation.
class MmapMemoryView {
 public:
    MmapMemoryView() = default;
    MmapMemoryView(std::shared_ptr<void> owner,
                   uint8_t* data,
                   size_t payload_bytes,
                   size_t reserved_bytes,
                   MmapBackendKind backend)
        : owner_(std::move(owner)),
          data_(data),
          payload_bytes_(payload_bytes),
          reserved_bytes_(reserved_bytes),
          backend_(backend) {
    }

    uint8_t*
    data() {
        return data_;
    }
    const uint8_t*
    data() const {
        return data_;
    }
    size_t
    size() const {
        return payload_bytes_;
    }
    size_t
    reserved_bytes() const {
        return reserved_bytes_;
    }
    MmapBackendKind
    backend() const {
        return backend_;
    }
    bool
    has_owner() const {
        return owner_ != nullptr;
    }

 private:
    std::shared_ptr<void> owner_;
    uint8_t* data_{nullptr};
    size_t payload_bytes_{0};
    size_t reserved_bytes_{0};
    MmapBackendKind backend_{MmapBackendKind::File};
};

struct MmapRegion {
    MmapMemoryView memory;
    size_t alignment{0};
    // Probe availability without accessing the mapped payload.
    // Throw on failure; the allocator latches it until restart.
    std::function<void()> check_available;
};

class MmapRegionProvider {
 public:
    virtual ~MmapRegionProvider() = default;
    // Return an owned mapping or throw SegcoreError.
    virtual MmapRegion
    Open(const std::string& path) = 0;
};

struct MmapBackend {
    MmapBackendKind kind{MmapBackendKind::File};
    MmapRegion region;
};

#ifdef __linux__
inline constexpr bool kDeviceDaxPlatformSupported = true;
#else
inline constexpr bool kDeviceDaxPlatformSupported = false;
#endif

MmapBackendKind
ValidateMmapBackendConfig(
    const MmapConfig& config,
    bool device_dax_supported = kDeviceDaxPlatformSupported);

MmapBackend
CreateMmapBackend(const MmapConfig& config,
                  MmapRegionProvider* dax_provider = nullptr);

}  // namespace milvus::storage
