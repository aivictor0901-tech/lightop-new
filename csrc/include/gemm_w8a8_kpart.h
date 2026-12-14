// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <ATen/core/Tensor.h>
namespace lightop::w8_kpart {
at::Tensor gemm_w8a8_kpart(const at::Tensor& x, const at::Tensor& packed, const at::Tensor& scale_x,
                           const at::Tensor& scale_w, int64_t policy);
}
