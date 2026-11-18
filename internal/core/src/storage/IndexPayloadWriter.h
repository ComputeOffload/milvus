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

#include <filesystem>
#include "storage/IndexEntryTarget.h"

namespace milvus::storage {

class IndexPayloadWriter {
 public:
    IndexPayloadWriter(std::shared_ptr<IndexMmapStorage> storage,
                       std::string path,
                       size_t bytes,
                       io::Priority priority = io::Priority::MIDDLE)
        : storage_(std::move(storage)), path_(std::move(path)), bytes_(bytes) {
        if (IsDax()) {
            memory_ = storage_->CreatePayload(path_, bytes_);
        } else {
            auto parent = std::filesystem::path(path_).parent_path();
            if (!parent.empty())
                std::filesystem::create_directories(parent);
            file_ = std::make_unique<FileWriter>(path_, priority);
        }
    }
    IndexPayloadWriter(const IndexPayloadWriter&) = delete;
    IndexPayloadWriter&
    operator=(const IndexPayloadWriter&) = delete;
    ~IndexPayloadWriter() {
        if (IsDax() && !finished_)
            storage_->RemovePayload(path_);
    }
    void
    Write(const void* data, size_t bytes) {
        AssertInfo(!finished_, "index payload is sealed: {}", path_);
        if (offset_ > bytes_ || bytes > bytes_ - offset_) {
            ThrowInfo(DataFormatBroken,
                      "index payload exceeds declared size: {}",
                      path_);
        }
        if (IsDax()) {
            if (bytes)
                memcpy(memory_.data() + offset_, data, bytes);
        } else {
            file_->Write(data, bytes);
        }
        offset_ += bytes;
    }
    size_t
    Finish() {
        if (bytes_ != std::numeric_limits<size_t>::max() && offset_ != bytes_) {
            ThrowInfo(DataFormatBroken,
                      "incomplete index payload: {}, got {}, expected {}",
                      path_,
                      offset_,
                      bytes_);
        }
        if (storage_)
            storage_->CheckHealthy();
        if (file_)
            file_->Finish();
        auto guard = storage_ ? storage_->LockPublication()
                              : cachinglayer::PublicationGate::Guard{};
        finished_ = true;
        return offset_;
    }

 private:
    bool
    IsDax() const {
        return storage_ && storage_->IsDax();
    }
    std::shared_ptr<IndexMmapStorage> storage_;
    std::string path_;
    size_t bytes_;
    size_t offset_{0};
    MmapMemoryView memory_;
    std::unique_ptr<FileWriter> file_;
    bool finished_{false};
};
}  // namespace milvus::storage
