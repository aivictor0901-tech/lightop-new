// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/core/Tensor.h>
#include <cstdint>
#include <optional>
#include <tuple>

namespace lightop::ihc {
using Outputs = std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>;

Outputs mega_ihc(const at::Tensor& x, const at::Tensor& residual,
                 const at::Tensor& post, const at::Tensor& weight,
                 const at::Tensor& scale, const at::Tensor& base,
                 const at::Tensor& rms_weight, const std::optional<at::Tensor>& shared,
                 double alpha, bool soft_clamp, double rms_eps, double hc_eps,
                 double post_mult, double norm_eps);
}  // namespace lightop::ihc
