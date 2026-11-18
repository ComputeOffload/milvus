// Licensed to the LF AI & Data foundation under one
// or more contributor license agreements. See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership. The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <exception>
#include <mutex>
#include "knowhere/mmap_provider.h"
#include "storage/IndexMmapStorage.h"

namespace milvus::index {

// Preserve the original exception across Knowhere's noexcept boundary.
class KnowhereMmapProvider final : public knowhere::MmapProvider {
 public:
    explicit KnowhereMmapProvider(
        std::shared_ptr<storage::IndexMmapStorage> storage)
        : storage_(std::move(storage)) {
    }

    knowhere::MappedMemory
    MapFile(const std::string& filename) override {
        return Capture([&] { return storage_->MapFile(filename); });
    }

    knowhere::MappedMemory
    Allocate(size_t bytes) override {
        return Capture([&] { return storage_->Allocate(bytes); });
    }

    void
    RethrowFailure() const {
        std::exception_ptr failure;
        {
            std::lock_guard lock(mutex_);
            failure = failure_;
        }
        if (failure)
            std::rethrow_exception(failure);
    }

 private:
    template <typename F>
    knowhere::MappedMemory
    Capture(F&& allocate) {
        try {
            auto view = std::make_shared<storage::MmapMemoryView>(allocate());
            return {view, view->data(), view->size()};
        } catch (...) {
            std::lock_guard lock(mutex_);
            if (!failure_)
                failure_ = std::current_exception();
            throw;
        }
    }

    std::shared_ptr<storage::IndexMmapStorage> storage_;
    mutable std::mutex mutex_;
    std::exception_ptr failure_;
};

inline std::shared_ptr<KnowhereMmapProvider>
MakeKnowhereMmapProvider(std::shared_ptr<storage::IndexMmapStorage> storage =
                             std::make_shared<storage::IndexMmapStorage>()) {
    return storage->IsDax()
               ? std::make_shared<KnowhereMmapProvider>(std::move(storage))
               : nullptr;
}

}  // namespace milvus::index
