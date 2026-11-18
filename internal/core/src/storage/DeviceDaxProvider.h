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

#include "storage/MmapBackend.h"

namespace milvus::storage {
namespace dax_detail {
struct DeviceInfo {
    size_t size;
    size_t alignment;
};
class System {
 public:
    virtual ~System() = default;
    virtual int
    Open(const std::string& path) = 0;
    virtual DeviceInfo
    Inspect(int fd) = 0;
    virtual void
    Lock(int fd) = 0;
    virtual void*
    Reserve(size_t bytes) = 0;
    virtual void
    Map(void* address, size_t bytes, int fd) = 0;
    virtual void
    Unmap(void* address, size_t bytes) noexcept = 0;
    virtual void
    Close(int fd) noexcept = 0;
};
}  // namespace dax_detail

class DeviceDaxProvider final : public MmapRegionProvider {
 public:
    DeviceDaxProvider();
    explicit DeviceDaxProvider(std::shared_ptr<dax_detail::System> system);
    MmapRegion
    Open(const std::string& path) override;

 private:
    std::shared_ptr<dax_detail::System> system_;
};
}  // namespace milvus::storage
