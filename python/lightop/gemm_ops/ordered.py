# SPDX-License-Identifier: Apache-2.0
"""Opt-in rocBLAS projections on the original contiguous weights.

Set LIGHTOP_GEMM_ORDERED=1 alongside LIGHTOP_GEMM_FROZEN=1 before import.
Warm up on each graph stream. A missing solution or cold stream during capture
returns None so the caller can keep the regular projection.
"""

import os

import torch

from . import frozen

_ENABLED = os.getenv("LIGHTOP_GEMM_ORDERED") == "1"

# (M, N, K, groups, FP32) -> (solution, output partitions, reorder).
# Zero partitions uses the eight-group TN layout. Only M=80 uses the
# dedicated bit-preserving tile transpose (reorder 3).
_CHOICES = {
    (3, 1792, 4096, 1, 0): (21316, 8, 0),
    (5, 512, 4096, 1, 0): (21147, 8, 0),
    (11, 4096, 4096, 1, 0): (21357, 4, 0),
    (12, 4096, 4096, 1, 0): (21357, 4, 0),
    (20, 1024, 4096, 1, 1): (14969, 2, 0),
    (35, 4096, 4096, 1, 0): (21157, 2, 0),
    (50, 4096, 8192, 1, 0): (21358, 8, 0),
    (60, 4096, 8192, 1, 0): (21358, 8, 0),
    (65, 1024, 4096, 1, 1): (14840, 2, 0),
    (65, 1024, 4096, 8, 0): (21293, 0, 0),
    (70, 1024, 4096, 8, 0): (21292, 0, 0),
    (75, 1024, 4096, 8, 0): (21293, 0, 0),
    (80, 1024, 4096, 8, 0): (21293, 0, 3),
}


def try_ordered(x, weight, fp32=False):
    """Return the projection for a measured shape, otherwise None."""
    if (
        not _ENABLED
        or x.ndim not in (2, 3)
        or x.ndim != weight.ndim
        or x.size(-1) != weight.size(-1)
    ):
        return None
    if x.ndim == 3 and (x.size(1) != 8 or weight.size(0) != 8):
        return None
    key = (x.size(0), weight.size(-2), x.size(-1), 8 if x.ndim == 3 else 1, int(fp32))
    choice = _CHOICES.get(key)
    if choice is None or not frozen._eligible(x, weight):
        return None
    if (
        x.is_neg()
        or weight.is_neg()
        or (torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad))
    ):
        return None
    if fp32:
        if (
            x.dtype not in (torch.bfloat16, torch.float32)
            or weight.dtype not in (torch.bfloat16, torch.float32)
            or torch.backends.cuda.matmul.allow_tf32
        ):
            return None
    elif x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return None

    from lightop import op

    fn = getattr(op, "_gemm_nn_ordered", None)
    if fn is None:
        return None
    if fp32:
        x, weight = x.float(), weight.float()
    return fn(x, weight, *choice)
