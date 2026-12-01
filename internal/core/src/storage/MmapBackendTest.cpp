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

#include <functional>
#include <memory>
#include <type_traits>

#include "common/EasyAssert.h"
#include "storage/MmapBackend.h"
#include "storage/Types.h"

namespace milvus::storage {
namespace {

void
ExpectCode(const std::function<void()>& operation, ErrorCode code) {
    try {
        operation();
        FAIL() << "expected SegcoreError";
    } catch (const SegcoreError& error) {
        EXPECT_EQ(error.get_error_code(), code);
    }
}

struct FakeDaxProvider : MmapRegionProvider {
    struct alignas(64) Buffer {
        uint8_t data[128]{};
    };
    std::weak_ptr<Buffer> allocation;
    bool fail{false};
    bool invalid{false};
    int calls{0};
    std::string path;

    MmapRegion
    Open(const std::string& requested_path) override {
        ++calls;
        path = requested_path;
        auto buffer = std::make_shared<Buffer>();
        allocation = buffer;
        if (fail) {
            ThrowInfo(MmapError, "injected provider mapping failure");
        }
        return {MmapMemoryView(buffer,
                               buffer->data,
                               sizeof(Buffer),
                               sizeof(Buffer),
                               MmapBackendKind::Dax),
                invalid ? 0UL : alignof(Buffer)};
    }
};

MmapConfig
DaxConfig() {
    MmapConfig config{};
    config.backend = "dax";
    config.dax_path = "/dev/dax1.0";
    return config;
}

TEST(MmapBackend, ValidatesBeforeOpeningProvider) {
    FakeDaxProvider provider;
    for (const auto& name : {"", "invalid", "DAX"}) {
        auto config = DaxConfig();
        config.backend = name;
        ExpectCode([&] { CreateMmapBackend(config, &provider); },
                   ConfigInvalid);
    }
    for (const auto& path : {"", "relative/dax1.0"}) {
        auto config = DaxConfig();
        config.dax_path = path;
        ExpectCode([&] { CreateMmapBackend(config, &provider); },
                   ConfigInvalid);
    }
    EXPECT_EQ(provider.calls, 0);
    ExpectCode([&] { ValidateMmapBackendConfig(DaxConfig(), false); },
               NotImplemented);
}

TEST(MmapBackend, FileDoesNotOpenDaxOrChangeEligibility) {
    FakeDaxProvider provider;
    provider.fail = true;
    MmapConfig config{};
    config.dax_path = "ignored";
    config.vector_field_enable_mmap = true;
    const auto backend = CreateMmapBackend(config, &provider);
    EXPECT_EQ(backend.kind, MmapBackendKind::File);
    EXPECT_FALSE(backend.region.memory.has_owner());
    EXPECT_EQ(provider.calls, 0);
    EXPECT_TRUE(config.vector_field_enable_mmap);
    EXPECT_FALSE(config.scalar_field_enable_mmap);
}

TEST(MmapBackend, ExplicitDaxHasNoDefaultFallback) {
    auto config = DaxConfig();
    config.dax_path = "/dev/milvus-nonexistent-dax-test-device";
    ExpectCode([&] { CreateMmapBackend(config); },
               kDeviceDaxPlatformSupported ? FileOpenFailed : NotImplemented);
}

TEST(MmapBackend, ProviderFailurePreservesCodeAndReleasesPartialResources) {
    if (!kDeviceDaxPlatformSupported) {
        GTEST_SKIP() << "device-DAX requires Linux";
    }
    FakeDaxProvider provider;
    provider.fail = true;
    ExpectCode([&] { CreateMmapBackend(DaxConfig(), &provider); }, MmapError);
    EXPECT_EQ(provider.calls, 1);
    EXPECT_TRUE(provider.allocation.expired());

    provider.fail = false;
    provider.invalid = true;
    ExpectCode([&] { CreateMmapBackend(DaxConfig(), &provider); },
               UnexpectedError);
    EXPECT_TRUE(provider.allocation.expired());
}

TEST(MmapBackend, PublishedViewKeepsRegionAlive) {
    if (!kDeviceDaxPlatformSupported) {
        GTEST_SKIP() << "device-DAX requires Linux";
    }
    FakeDaxProvider provider;
    MmapMemoryView retained;
    {
        auto backend = CreateMmapBackend(DaxConfig(), &provider);
        EXPECT_EQ(backend.kind, MmapBackendKind::Dax);
        EXPECT_EQ(provider.path, "/dev/dax1.0");
        retained = backend.region.memory;
        retained.data()[0] = 42;
    }
    EXPECT_FALSE(provider.allocation.expired());
    const auto& published = retained;
    static_assert(std::is_same_v<decltype(published.data()), const uint8_t*>);
    EXPECT_EQ(published.data()[0], 42);
    EXPECT_EQ(published.size(), sizeof(FakeDaxProvider::Buffer));
    EXPECT_EQ(published.reserved_bytes(), published.size());
    retained = {};
    EXPECT_TRUE(provider.allocation.expired());
}

}  // namespace
}  // namespace milvus::storage
