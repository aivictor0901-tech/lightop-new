// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ATen/ATen.h>
#include <cstdint>

namespace lightop::communication {

void prefill_peer_epoch(const at::Tensor& peers, int64_t local_address, int64_t rank);

} // namespace lightop::communication
