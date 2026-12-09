// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ATen/ATen.h>

#include <cstdint>
#include <string>

namespace lightop::communication {

std::string prefill_pair_unique_id();
int64_t prefill_pair_open(const std::string& encoded_id, int64_t node, int64_t device);
void prefill_pair_close(int64_t communicator);
void prefill_two_node_gather(const at::Tensor& output, const at::Tensor& shard,
                             const at::Tensor& peers, const at::Tensor& flags,
                             int64_t communicator, int64_t staging_address,
                             int64_t flag_address, int64_t slot_bytes,
                             int64_t local_rank, bool interleave);

} // namespace lightop::communication
