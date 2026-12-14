// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/core/Tensor.h>

namespace lightop::w8_linear {
at::Tensor gemm_w8a8_packed(const at::Tensor& x, const at::Tensor& weight,
                            const at::Tensor& scale_x, const at::Tensor& scale_w);
}  // namespace lightop::w8_linear
