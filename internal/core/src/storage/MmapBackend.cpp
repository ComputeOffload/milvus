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

#include "storage/MmapBackend.h"

#include <filesystem>

#include "common/EasyAssert.h"
#include "storage/DeviceDaxProvider.h"
#include "storage/Types.h"

namespace milvus::storage {

MmapBackendKind
ValidateMmapBackendConfig(const MmapConfig& config, bool device_dax_supported) {
    if (config.backend == "file") {
        return MmapBackendKind::File;
    }
    if (config.backend != "dax") {
        ThrowInfo(ConfigInvalid,
                  "queryNode.mmap.backend must be file or dax, got: {}",
                  config.backend);
    }
    if (config.dax_path.empty() ||
        config.dax_path.find('\0') != std::string::npos ||
        !std::filesystem::path(config.dax_path).is_absolute()) {
        ThrowInfo(
            ConfigInvalid,
            "queryNode.mmap.dax.path must be an absolute device-DAX path");
    }
    if (!device_dax_supported) {
        ThrowInfo(NotImplemented,
                  "queryNode.mmap.backend=dax requires Linux device-DAX");
    }
    return MmapBackendKind::Dax;
}

MmapBackend
CreateMmapBackend(const MmapConfig& config, MmapRegionProvider* dax_provider) {
    const auto kind = ValidateMmapBackendConfig(config);
    if (kind == MmapBackendKind::File) {
        return {};
    }
    DeviceDaxProvider device_provider;
    if (dax_provider == nullptr) {
        dax_provider = &device_provider;
    }
    auto region = dax_provider->Open(config.dax_path);
    const auto& memory = region.memory;
    AssertInfo(
        memory.has_owner() && memory.data() != nullptr &&
            memory.backend() == MmapBackendKind::Dax && memory.size() != 0 &&
            memory.reserved_bytes() == memory.size() && region.alignment != 0 &&
            memory.size() % region.alignment == 0 &&
            reinterpret_cast<uintptr_t>(memory.data()) % region.alignment == 0,
        "DAX provider returned an invalid region");
    return {kind, std::move(region)};
}

}  // namespace milvus::storage
