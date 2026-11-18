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

#include "storage/DeviceDaxProvider.h"

#include <cerrno>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <limits>
#include <system_error>

#include "common/EasyAssert.h"
#include "log/Log.h"

#ifdef __linux__
#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>
#endif

namespace milvus::storage {
namespace {
#ifdef __linux__
size_t
ReadSize(const std::filesystem::path& path) {
    std::ifstream stream(path);
    std::string value;
    if (!(stream >> value)) {
        ThrowInfo(FileReadFailed,
                  "Cannot read DAX sysfs attribute {}",
                  path.string());
    }
    size_t result = 0;
    const auto parsed =
        std::from_chars(value.data(), value.data() + value.size(), result);
    if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size()) {
        ThrowInfo(ConfigInvalid,
                  "Invalid DAX sysfs attribute {}: {}",
                  path.string(),
                  value);
    }
    return result;
}

class LinuxSystem final : public dax_detail::System {
 public:
    int
    Open(const std::string& path) override {
        const int fd = open(path.c_str(), O_RDWR | O_CLOEXEC);
        if (fd < 0) {
            const int error = errno;
            ThrowInfo(
                FileOpenFailed,
                "Cannot open DAX device {}: {}",
                path,
                std::error_code(error, std::generic_category()).message());
        }
        return fd;
    }
    dax_detail::DeviceInfo
    Inspect(int fd) override {
        struct stat info {};
        if (fstat(fd, &info) != 0) {
            ThrowInfo(FileReadFailed, "Cannot stat DAX fd: errno {}", errno);
        }
        if (!S_ISCHR(info.st_mode)) {
            ThrowInfo(ConfigInvalid,
                      "DAX path must refer to a device-DAX character device");
        }
        const auto sysfs = std::filesystem::path("/sys/dev/char") /
                           (std::to_string(major(info.st_rdev)) + ":" +
                            std::to_string(minor(info.st_rdev)));
        std::error_code error;
        const auto subsystem =
            std::filesystem::canonical(sysfs / "subsystem", error);
        if (error || subsystem != "/sys/bus/dax") {
            ThrowInfo(ConfigInvalid,
                      "Character device is not in the Linux DAX subsystem: {}",
                      sysfs.string());
        }
        const auto driver = std::filesystem::canonical(sysfs / "driver", error);
        if (error || driver != "/sys/bus/dax/drivers/device_dax") {
            ThrowInfo(ConfigInvalid,
                      "DAX device is not bound to device_dax: {}",
                      sysfs.string());
        }
        return {ReadSize(sysfs / "size"), ReadSize(sysfs / "align")};
    }
    void
    Lock(int fd) override {
        if (flock(fd, LOCK_EX | LOCK_NB) != 0) {
            const int error = errno;
            ThrowInfo(
                FileOpenFailed,
                "Cannot exclusively lock DAX device: {}",
                std::error_code(error, std::generic_category()).message());
        }
    }
    void*
    Reserve(size_t bytes) override {
        void* address =
            mmap(nullptr, bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (address == MAP_FAILED) {
            ThrowInfo(MmapError,
                      "Cannot reserve DAX virtual address range: errno {}",
                      errno);
        }
        return address;
    }
    void
    Map(void* address, size_t bytes, int fd) override {
        // MAP_FIXED only replaces the caller's own PROT_NONE reservation.
        if (mmap(address,
                 bytes,
                 PROT_READ | PROT_WRITE,
                 MAP_SHARED | MAP_FIXED,
                 fd,
                 0) == MAP_FAILED) {
            ThrowInfo(MmapError, "Cannot map DAX region: errno {}", errno);
        }
    }
    void
    Unmap(void* address, size_t bytes) noexcept override {
        if (munmap(address, bytes) != 0) {
            LOG_ERROR("Failed to unmap DAX address reservation: errno {}",
                      errno);
        }
    }
    void
    Close(int fd) noexcept override {
        if (close(fd) != 0) {
            LOG_ERROR("Failed to close DAX device: errno {}", errno);
        }
    }
};
#endif

struct MappingOwner {
    std::shared_ptr<dax_detail::System> system;
    int fd{-1};
    void* reservation{nullptr};
    size_t reservation_size{0};
    ~MappingOwner() {
        if (reservation != nullptr) {
            system->Unmap(reservation, reservation_size);
        }
        if (fd >= 0) {
            system->Close(fd);
        }
    }
};
}  // namespace

DeviceDaxProvider::DeviceDaxProvider() {
#ifdef __linux__
    system_ = std::make_shared<LinuxSystem>();
#endif
}

DeviceDaxProvider::DeviceDaxProvider(std::shared_ptr<dax_detail::System> system)
    : system_(std::move(system)) {
    AssertInfo(system_ != nullptr, "DAX provider system is null");
}

MmapRegion
DeviceDaxProvider::Open(const std::string& path) {
    if (!system_) {
        ThrowInfo(NotImplemented, "device-DAX requires Linux");
    }
    if (path.empty() || path.find('\0') != std::string::npos ||
        !std::filesystem::path(path).is_absolute()) {
        ThrowInfo(ConfigInvalid,
                  "DAX path must be absolute and contain no NUL bytes");
    }
    auto owner = std::make_shared<MappingOwner>();
    owner->system = system_;
    owner->fd = system_->Open(path);
    system_->Lock(owner->fd);
    const auto info = system_->Inspect(owner->fd);
    if (info.size == 0 || info.alignment == 0 ||
        (info.alignment & (info.alignment - 1)) != 0 ||
        info.size % info.alignment != 0 ||
        info.size > std::numeric_limits<size_t>::max() - info.alignment) {
        ThrowInfo(ConfigInvalid,
                  "Invalid DAX region size/alignment: {}/{}",
                  info.size,
                  info.alignment);
    }
    owner->reservation_size = info.size + info.alignment;
    owner->reservation = system_->Reserve(owner->reservation_size);
    const auto base = reinterpret_cast<uintptr_t>(owner->reservation);
    AssertInfo(base <= std::numeric_limits<uintptr_t>::max() - info.alignment,
               "DAX mapping address overflow");
    const auto aligned = (base + info.alignment - 1) & ~(info.alignment - 1);
    auto* data = reinterpret_cast<uint8_t*>(aligned);
    system_->Map(data, info.size, owner->fd);
    // Detect a cooperating reconfiguration between inspection and mapping.
    const auto after = system_->Inspect(owner->fd);
    if (after.size != info.size || after.alignment != info.alignment) {
        ThrowInfo(MmapError, "DAX region changed during initialization");
    }
    return {
        MmapMemoryView(owner, data, info.size, info.size, MmapBackendKind::Dax),
        info.alignment,
        [owner, info] {
            const auto current = owner->system->Inspect(owner->fd);
            if (current.size != info.size ||
                current.alignment != info.alignment) {
                ThrowInfo(MmapError,
                          "DAX region size/alignment changed after mapping");
            }
        }};
}
}  // namespace milvus::storage
