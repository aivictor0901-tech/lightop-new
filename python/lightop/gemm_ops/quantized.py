# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Quantized GEMM and weight-preparation API exports."""

from ..gemmopt import (
    awq_gemm_marlin_weight_repack,
    awq_marlin_repack,
    awq_marlin_repack_w4a8,
    gemm_awq_w4a16_marlin,
    gemm_awq_w4a16_marlin_dequant,
    gemm_w4a16,
    gemm_w8a16_fp8,
    gemm_w8a8_asm,
    gemm_w8a8_smooth,
    gemm_w8a8_wgrad_asm,
    gemm_w8a8_xgrad_asm,
)

__all__ = [
    "awq_gemm_marlin_weight_repack",
    "awq_marlin_repack",
    "awq_marlin_repack_w4a8",
    "gemm_awq_w4a16_marlin",
    "gemm_awq_w4a16_marlin_dequant",
    "gemm_w4a16",
    "gemm_w8a16_fp8",
    "gemm_w8a8_asm",
    "gemm_w8a8_decode",
    "pack_w8a8_decode_weight",
    "gemm_w8a8_smooth",
    "gemm_w8a8_wgrad_asm",
    "gemm_w8a8_xgrad_asm",
]


def pack_w8a8_decode_weight(weight):
    """Prepare frozen [32768, 1280] INT8 projection weights once, outside a graph."""
    import torch

    if (not weight.is_cuda or weight.dtype != torch.int8
            or weight.shape != (32768, 1280) or not weight.is_contiguous()):
        raise ValueError("expected contiguous GPU INT8 projection [32768,1280]")
    return weight.view(2048, 16, 20, 4, 16).permute(0, 2, 3, 1, 4).contiguous()


def gemm_w8a8_decode(x, packed, scale_x, scale_w):
    """gfx936 small-M INT8 linear using a frozen packed WQ_B weight, returning BF16.

    The scales are contiguous FP32 row and channel vectors. The integer dot
    product is multiplied once by the product of the two scales. Use the
    ordinary GEMM for unsupported shapes and for non-frozen weights.
    """
    from .. import op

    return op.gemm_w8a8_decode(x, packed, scale_x, scale_w)
