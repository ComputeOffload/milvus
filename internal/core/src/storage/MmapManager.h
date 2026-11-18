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

#include <atomic>
#include <cstddef>
#include <mutex>

#include "log/Log.h"
#include "storage/MmapBackend.h"
#include "storage/DaxRegionManager.h"
#include "storage/MmapChunkManager.h"
#include "storage/Types.h"

namespace milvus::storage {
/**
 * @brief MmapManager(singleton)
 */
class MmapManager {
 private:
    MmapManager() = default;

 public:
    MmapManager(const MmapManager&) = delete;
    MmapManager&
    operator=(const MmapManager&) = delete;

    static MmapManager&
    GetInstance() {
        static MmapManager instance;
        return instance;
    }
    ~MmapManager() {
        // delete mmap chunk manager at last
        if (mcm_ != nullptr) {
            mcm_ = nullptr;
        }
    }
    void
    Init(const MmapConfig& config) {
        ValidateMmapBackendConfig(config);
        std::lock_guard<std::mutex> lock(init_mutex_);
        if (init_flag_) {
            if (config.backend != mmap_config_.backend ||
                (config.backend == "dax" &&
                 config.dax_path != mmap_config_.dax_path)) {
                ThrowInfo(ConfigInvalid,
                          "mmap backend/path cannot change without a process "
                          "restart");
            }
            LOG_WARN("mmap manager has been inited.");
            return;
        }
        auto backend = CreateMmapBackend(config);
        std::shared_ptr<DaxRegionManager> dax_allocator;
        MmapChunkManagerPtr mcm;
        if (backend.kind == MmapBackendKind::Dax) {
            dax_allocator =
                std::make_shared<DaxRegionManager>(std::move(backend.region));
            mcm = std::make_shared<MmapChunkManager>(dax_allocator);
        } else {
            mcm = std::make_shared<MmapChunkManager>(
                config.mmap_path, config.disk_limit, config.fix_file_size);
        }
        mmap_config_ = config;
        backend_ = std::move(backend);
        mcm_ = std::move(mcm);
        dax_allocator_ = std::move(dax_allocator);
        LOG_INFO("Init MmapConfig with MmapConfig: {}",
                 mmap_config_.ToString());
        init_flag_ = true;
    }

    MmapChunkManagerPtr
    GetMmapChunkManager() {
        AssertInfo(init_flag_ == true, "Mmap manager has not been init.");
        return mcm_;
    }

    MmapConfig&
    GetMmapConfig() {
        AssertInfo(init_flag_ == true, "Mmap manager has not been init.");
        return mmap_config_;
    }

    std::shared_ptr<DaxRegionManager>
    GetDaxAllocator() const {
        if (!init_flag_) {
            return nullptr;
        }
        return dax_allocator_;
    }

    void
    CheckHealthy(bool force = false) const {
        if (auto allocator = GetDaxAllocator()) {
            allocator->CheckHealthy(force);
        }
    }

    std::shared_ptr<cachinglayer::PublicationGate>
    GetPublicationGate() const {
        if (auto allocator = GetDaxAllocator()) {
            return allocator->GetPublicationGate();
        }
        return nullptr;
    }

 private:
    friend class DaxPublicationTestPeer;
    mutable std::mutex init_mutex_;
    MmapConfig mmap_config_;
    MmapBackend backend_;
    MmapChunkManagerPtr mcm_ = nullptr;
    std::shared_ptr<DaxRegionManager> dax_allocator_;
    std::atomic<bool> init_flag_ = false;
};

}  // namespace milvus::storage
