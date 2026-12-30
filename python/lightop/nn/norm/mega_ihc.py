# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Four-stream XT iHC with block-scaled FP8 output."""

from typing import Optional, Tuple

import torch


def _check_projection(projection: str) -> None:
    if projection != "bf16x2":
        raise ValueError("mega_ihc requires BF16x2 gate projection")


@torch.no_grad()
def prepare_mega_ihc_weight(
    weight: torch.Tensor, *, projection: str = "bf16x2"
) -> torch.Tensor:
    """Pack the eight active FP32 projection rows once after loading weights.

    bf16x2 returns BF16 [7168, 16, 4]. Columns 0..7 contain the high
    parts and 8..15 the rounded remainders. Each K fragment contains
    four consecutive BF16 values. Repack after a weight update.
    """
    _check_projection(projection)
    if (
        not isinstance(weight, torch.Tensor)
        or weight.dtype != torch.float32
        or weight.shape != (24, 28672)
        or not weight.is_contiguous()
    ):
        raise ValueError("weight must be contiguous FP32 [24, 28672]")
    active = weight[:8]
    hi = active.bfloat16()
    lo = (active - hi.float()).bfloat16()
    return torch.cat((hi, lo)).view(16, 7168, 4).transpose(0, 1).contiguous()


def mega_ihc(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    rms_weight: torch.Tensor,
    *,
    shared: Optional[torch.Tensor] = None,
    alpha: float = 1.0,
    soft_clamp: bool = False,
    rms_eps: float = 1e-6,
    hc_eps: float = 1e-6,
    post_mult: float = 2.0,
    norm_eps: float = 1e-6,
    projection: str = "bf16x2",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run single-device XT iHC for M local tokens, without communication.

    x[M,7168], residual[M,28672], rms_weight[7168] and optional shared
    are contiguous BF16. post[M,4], scale[3] and base[24] are FP32.
    weight is raw FP32 [24,28672] or the output of prepare_mega_ihc_weight.
    Both paths use BF16x2 with FP32 accumulation for all eight gates.
    Pack weights before inference to enable the vectorized Decode kernels.
    Pass local rows only (4096 for a full 32768-token chunk at CP8).

    For Attention -> FFN use the defaults. For FFN -> Attention enable
    soft_clamp and pass shared[M,7168] if the shared expert is still separate.
    Only with shared present, x is replaced by BF16(shared + alpha * x).
    rms_eps applies to the gate projection and norm_eps to the final RMSNorm.

    Returns (updated, y, gate, q, s). updated and y match residual and x.
    gate[M,4] is the FP32 Post gate for the next residual write. q[M,7168]
    is float8_e4m3fn, quantized from BF16 y. s[M,224] holds unsigned E8M0
    bytes, one per 32 consecutive features. Decode each block as
    q.float() * 2**(s.int() - 127) with the scale broadcast over its block.
    """
    from ... import op

    _check_projection(projection)
    return op.mega_ihc(
        x, residual, post, weight, scale, base, rms_weight, shared,
        alpha, soft_clamp, rms_eps, hc_eps, post_mult, norm_eps,
    )
