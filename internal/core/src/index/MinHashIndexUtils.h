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

#include "index/Utils.h"

namespace milvus::index {

// MINHASH selects mmap independently of feature::MMAP.
inline bool
MinHashUsesMmap(const Config& config) {
    return GetValueFromConfig<std::string>(config, "index_type").value_or("") ==
               "MINHASH_LSH" &&
           (!GetValueFromConfig<bool>(config, "mh_lsh_code_in_mem")
                 .value_or(true) ||
            GetValueFromConfig<bool>(config, "with_raw_data").value_or(false));
}

}  // namespace milvus::index
