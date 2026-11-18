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

#include <algorithm>
#include "cachinglayer/Utils.h"
#include "common/Utils.h"
#include "common/resource_c.h"
#include "index/Utils.h"

namespace milvus::index {

inline uint64_t
IdMapMmapDiskCost(const Config& config, int64_t num_rows) {
    if (num_rows <= 0) {
        return 0;
    }

    const auto enable_mmap_o2i =
        GetValueFromConfig<bool>(config, ENABLE_MMAP_O2I_MAP).value_or(false);
    const auto enable_mmap_i2o =
        GetValueFromConfig<bool>(config, ENABLE_MMAP_I2O_MAP).value_or(false);
    if (!enable_mmap_o2i && !enable_mmap_i2o) {
        return 0;
    }

    return milvus::SaturatingMultiply(static_cast<uint64_t>(num_rows),
                                      uint64_t{sizeof(int32_t)});
}

struct IndexLoadResourceUsage {
    cachinglayer::ResourceUsage resident;
    cachinglayer::ResourceUsage overhead;
    // Retain file costs until the serialized header determines placement.
    int64_t file_bytes_if_retained;
};

inline IndexLoadResourceUsage
ClassifyIndexLoadResource(const LoadResourceRequest& request,
                          bool dax,
                          bool mmap_payload,
                          uint64_t id_map_bytes = 0) {
    const auto final_disk = request.final_disk_cost;
    const auto disk_overhead = request.max_disk_cost * 2 - final_disk;
    const auto dax_ids = dax ? std::min(id_map_bytes, final_disk) : 0;
    const auto dax_payload = dax && mmap_payload ? final_disk - dax_ids : 0;
    const auto dax_final = dax_ids + dax_payload;
    const auto dax_overhead =
        dax && mmap_payload ? disk_overhead : std::min(dax_ids, disk_overhead);
    return {{static_cast<int64_t>(request.final_memory_cost),
             static_cast<int64_t>(final_disk - dax_final),
             static_cast<int64_t>(dax_final)},
            {static_cast<int64_t>(request.max_memory_cost -
                                  request.final_memory_cost),
             static_cast<int64_t>(disk_overhead - dax_overhead),
             static_cast<int64_t>(dax_overhead)},
            static_cast<int64_t>(final_disk - dax_ids)};
}
}  // namespace milvus::index
