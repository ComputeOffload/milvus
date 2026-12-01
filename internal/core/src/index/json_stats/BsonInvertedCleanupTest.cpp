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

#include <gtest/gtest.h>
#include <filesystem>
#include <fstream>
#include <sys/stat.h>
#include <unistd.h>
#include "index/json_stats/bson_inverted.h"
#include "storage/LocalChunkManagerSingleton.h"

namespace milvus::index {
namespace {
class BsonInvertedCleanup : public testing::Test {
 protected:
    std::string path;
    void
    SetUp() override {
        char scratch[] = "/tmp/milvus-bson-cleanup-XXXXXX";
        auto* created = mkdtemp(scratch);
        ASSERT_NE(created, nullptr);
        path = created;
        storage::LocalChunkManagerSingleton::GetInstance().Init(path);
    }
    void
    TearDown() override {
        chmod(path.c_str(), 0700);
        std::filesystem::remove_all(path);
    }
    auto
    MakeIndex() {
        storage::FileManagerContext context;
        context.fieldDataMeta = storage::FieldDataMeta{1, 2, 3, 4, {}};
        context.indexMeta = storage::IndexMeta{};
        return std::make_unique<BsonInvertedIndex>(path, 4, context, 7);
    }
};

TEST_F(BsonInvertedCleanup, RemovesOwnedDirectoryAfterIndexCleanup) {
    auto index = MakeIndex();
    index->AddRecord("key", 0, 0);
    index->BuildIndex();
    index.reset();
    EXPECT_FALSE(std::filesystem::exists(path));
}

TEST_F(BsonInvertedCleanup, DeleteFailureDoesNotTerminateNormalDestruction) {
    if (geteuid() == 0) {
        GTEST_SKIP() << "permission denial requires an unprivileged user";
    }
    auto index = MakeIndex();
    std::ofstream(path + "/payload") << "test";
    ASSERT_EQ(chmod(path.c_str(), 0500), 0);
    index.reset();
    EXPECT_TRUE(std::filesystem::exists(path + "/payload"));
}

TEST_F(BsonInvertedCleanup, DeleteFailurePreservesOriginalLoadError) {
    if (geteuid() == 0) {
        GTEST_SKIP() << "permission denial requires an unprivileged user";
    }
    try {
        auto index = MakeIndex();
        index->AddRecord("key", 0, 0);
        index->BuildIndex();
        ASSERT_EQ(chmod(path.c_str(), 0500), 0);
        ThrowInfo(MmapError, "load failed while owning BSON index");
    } catch (const SegcoreError& error) {
        EXPECT_EQ(error.get_error_code(), MmapError);
        EXPECT_NE(std::string(error.what()).find("load failed"),
                  std::string::npos);
        return;
    }
    FAIL() << "original MmapError was lost";
}
}  // namespace
}  // namespace milvus::index
