// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <ATen/core/Tensor.h>
#include <optional>
namespace lightop::nn_linear {
std::optional<at::Tensor> project(const at::Tensor& x, const at::Tensor& weight, int64_t solution);
std::optional<at::Tensor> project_head(const at::Tensor& x, const at::Tensor& weight,
                                       int64_t solution, bool trans);
std::optional<at::Tensor> project_ordered(const at::Tensor& x, const at::Tensor& weight,
                                          int64_t solution, int64_t partitions, int64_t reorder);
}  // namespace lightop::nn_linear
