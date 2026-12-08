// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ATen/ATen.h>

namespace lightop::activation {

void prefill_swiglu_build_table(const at::Tensor& table, double limit);
void prefill_swiglu_d2304(const at::Tensor& input, const at::Tensor& valid_rows,
                          const at::Tensor& output, const at::Tensor& scales,
                          const at::Tensor& table, double limit);

} // namespace lightop::activation
