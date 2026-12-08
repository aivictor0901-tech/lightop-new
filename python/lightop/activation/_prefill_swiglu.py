# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Wave64 specialization for flat, BF16 Prefill expert rows."""

from functools import lru_cache
import math

import torch

from .. import op


@lru_cache(maxsize=None)
def _supports_device(device):
    return bool(torch.version.hip) and torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] == "gfx936"


def supports(input, mask, output, scales, limit):
    return (
        input.is_cuda and input.dtype == torch.bfloat16 and input.shape[0] == 1
        and input.shape[1] > 0 and input.shape[2] == 4608 and input.data_ptr() % 8 == 0
        and mask.device == input.device and mask.dtype == torch.int32
        and mask.shape == (1,) and mask.is_contiguous()
        and output.device == input.device and output.dtype == torch.int8
        and output.shape == (1, input.shape[1], 2304) and output.is_contiguous()
        and output.data_ptr() % 4 == 0
        and scales.device == input.device and scales.dtype == torch.float32
        and scales.shape == (1, input.shape[1], 1) and scales.is_contiguous()
        and math.isfinite(limit) and _supports_device(input.device)
        and input.device.index == torch.cuda.current_device()
        and not torch.cuda.is_current_stream_capturing()
    )


@lru_cache(maxsize=16)
def _silu_table(device, limit):
    table = torch.empty(65536, device=device, dtype=torch.int16)
    stream = torch.cuda.current_stream(device)
    op.prefill_swiglu_build_table(table, limit)
    return table, stream, stream.record_event()


def launch(input, mask, output, scales, limit):
    table, table_stream, ready = _silu_table(input.device, limit)
    stream = torch.cuda.current_stream(input.device)
    if stream != table_stream:
        stream.wait_event(ready)
        table.record_stream(stream)
    op.prefill_swiglu_d2304(input.view(-1, 4608), mask, output.view(-1, 2304), scales, table, limit)
