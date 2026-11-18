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

#include <exception>
#include <filesystem>
#include <memory>
#include <mutex>

#include "storage/IndexMmapStorage.h"
#include "tantivy-binding.h"

namespace milvus::tantivy {

class TantivyMmapProvider {
 public:
    explicit TantivyMmapProvider(
        std::shared_ptr<storage::IndexMmapStorage> storage)
        : storage_(std::move(storage)) {
    }

    static ExternalMappingProvider
    TransferContext(std::shared_ptr<TantivyMmapProvider> provider) {
        return {new std::shared_ptr<TantivyMmapProvider>(std::move(provider)),
                Map,
                ReleaseContext,
                Exists};
    }

    void
    RethrowFailure() {
        std::exception_ptr failure;
        {
            std::lock_guard lock(mutex_);
            failure.swap(failure_);
        }
        if (failure)
            std::rethrow_exception(failure);
    }

 private:
    static bool
    Map(void* context,
        const uint8_t* path,
        uintptr_t size,
        ExternalMapping* out) noexcept {
        auto& provider =
            **static_cast<std::shared_ptr<TantivyMmapProvider>*>(context);
        try {
            auto view = std::make_unique<storage::MmapMemoryView>(
                provider.storage_->MapFile(
                    std::string(reinterpret_cast<const char*>(path), size)));
            *out = {view->data(), view->size(), view.get(), ReleaseView};
            view.release();
            return true;
        } catch (...) {
            std::lock_guard lock(provider.mutex_);
            if (!provider.failure_)
                provider.failure_ = std::current_exception();
            return false;
        }
    }

    static bool
    Exists(void* context, const uint8_t* path, uintptr_t size) noexcept {
        auto& provider =
            **static_cast<std::shared_ptr<TantivyMmapProvider>*>(context);
        try {
            const std::string name(reinterpret_cast<const char*>(path), size);
            if (provider.storage_->FilelessLoad())
                return provider.storage_->HasPayload(name);
            std::error_code error;
            return std::filesystem::exists(name, error);
        } catch (...) {
            std::lock_guard lock(provider.mutex_);
            if (!provider.failure_)
                provider.failure_ = std::current_exception();
            return false;
        }
    }

    static void
    ReleaseView(void* view) noexcept {
        delete static_cast<storage::MmapMemoryView*>(view);
    }
    static void
    ReleaseContext(void* context) noexcept {
        delete static_cast<std::shared_ptr<TantivyMmapProvider>*>(context);
    }

    std::shared_ptr<storage::IndexMmapStorage> storage_;
    std::mutex mutex_;
    std::exception_ptr failure_;
};
}  // namespace milvus::tantivy
