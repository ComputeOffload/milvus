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

#include "monitor/DaxMetrics.h"

#include <sstream>
#include <vector>
#include <prometheus/metric_family.h>
#include <prometheus/text_serializer.h>

#include "common/EasyAssert.h"
#include "storage/MmapManager.h"

namespace milvus::monitor {
std::string
SerializeDaxMetrics(const storage::DaxUsage& usage) {
    std::vector<prometheus::MetricFamily> metrics;
    auto add = [&](const char* name,
                   const char* help,
                   double value,
                   bool counter = false) {
        prometheus::MetricFamily family;
        family.name = name;
        family.help = help;
        family.type = counter ? prometheus::MetricType::Counter
                              : prometheus::MetricType::Gauge;
        prometheus::ClientMetric metric;
        if (counter) {
            metric.counter.value = value;
        } else {
            metric.gauge.value = value;
        }
        family.metric.push_back(std::move(metric));
        metrics.push_back(std::move(family));
    };
    add("internal_mmap_dax_capacity_bytes",
        "[cpp]DAX mapped region capacity",
        usage.total);
    add("internal_mmap_dax_allocated_bytes",
        "[cpp]DAX committed bytes including alignment tails",
        usage.allocated);
    add("internal_mmap_dax_reserved_bytes",
        "[cpp]DAX pending reservation bytes including alignment tails",
        usage.reserved);
    add("internal_mmap_dax_available_bytes",
        "[cpp]DAX unoccupied bytes; not a health or contiguity guarantee",
        usage.available);
    add("internal_mmap_dax_largest_free_bytes",
        "[cpp]DAX largest free span before object alignment",
        usage.largest_free);
    add("internal_mmap_dax_allocated_payload_bytes",
        "[cpp]DAX committed requested payload bytes",
        usage.allocated_payload);
    add("internal_mmap_dax_reserved_payload_bytes",
        "[cpp]DAX pending requested payload bytes",
        usage.reserved_payload);
    add("internal_mmap_dax_alignment_waste_bytes",
        "[cpp]DAX occupied alignment tails; excludes free alignment gaps",
        usage.allocated + usage.reserved - usage.allocated_payload -
            usage.reserved_payload);
    add("internal_mmap_dax_allocation_failures_total",
        "[cpp]DAX failed reserve or valid-ticket commit attempts",
        usage.allocation_failures,
        true);
    add("internal_mmap_dax_healthy",
        "[cpp]DAX provider healthy; zero requires process restart",
        usage.healthy ? 1 : 0);
    std::ostringstream output;
    prometheus::TextSerializer{}.Serialize(output, metrics);
    return output.str();
}

std::string
GetDaxMetrics() {
    auto allocator = storage::MmapManager::GetInstance().GetDaxAllocator();
    if (!allocator) {
        return {};
    }
    try {
        allocator->CheckHealthy(true);
    } catch (const SegcoreError&) {
    }
    return SerializeDaxMetrics(allocator->Usage());
}
}  // namespace milvus::monitor
