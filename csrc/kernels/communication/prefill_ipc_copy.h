// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ATen/ATen.h>
#include <cstdint>

namespace lightop::communication {

void prefill_ipc_stage(const at::Tensor& input, int64_t local_address,
                       int64_t slot_words, int64_t block);
void prefill_ipc_pull(const at::Tensor& peers, const at::Tensor& output,
                      int64_t slot_words, int64_t words, int64_t block,
                      int64_t local_rank, int64_t row_words, bool expand_bf16);
void prefill_ipc_copy_local(int64_t local_address, const at::Tensor& output);

} // namespace lightop::communication
