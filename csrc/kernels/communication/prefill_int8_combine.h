// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ATen/ATen.h>
#include <cstdint>
#include <optional>

namespace lightop::communication {

void prefill_int8_combine_send(const at::Tensor& peers, const at::Tensor& inverse,
                                const at::Tensor& weights, const at::Tensor& down,
                                int64_t cap, int64_t hidden, int64_t rank, int64_t topk,
                                int64_t groups_per_cta, int64_t waves);
void prefill_int8_combine_receive(int64_t local_address, const at::Tensor& ids,
                                   const at::Tensor& output,
                                   const std::optional<at::Tensor>& shared_output,
                                   double routed_scaling_factor, int64_t cap,
                                   int64_t experts_per_rank, int64_t topk,
                                   int64_t receive_block);

} // namespace lightop::communication
