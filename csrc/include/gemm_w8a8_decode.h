// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <ATen/core/Tensor.h>
namespace lightop::w8_linear {
at::Tensor gemm_w8a8_decode(const at::Tensor& x, const at::Tensor& packed,
                            const at::Tensor& scale_x, const at::Tensor& scale_w);
}
