// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ATen/ATen.h>
#include <cstdint>

namespace lightop::communication {

void prefill_vocab_scatter(const at::Tensor& ids, const at::Tensor& weight,
                           const at::Tensor& peers, int64_t vocab_start, int64_t vocab_end,
                           int64_t vocab_size, int64_t rank, int64_t waves);

} // namespace lightop::communication
