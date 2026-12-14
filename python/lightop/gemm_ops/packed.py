# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in per-token and per-channel INT8 projections on 80-CU gfx936."""

import torch

_ROWS = {
    (32768, 1280): (13, 14, 15, 16, *range(20, 81, 5)),
    (4096, 4096): (*range(1, 17), 20, 25),
    (4096, 2048): (9, 12, 14, 15, 20),
}


def supports_gemm_w8a8_packed(m: int, n: int, k: int) -> bool:
    """Check the shape only. Device and layout checks run at dispatch."""
    return m in _ROWS.get((n, k), ())


def gemm_w8a8_packed(x, weight, scale_x, scale_w):
    """Compute INT8 [M,K] x [N,K].T with FP32 scales and BF16 output.

    For K=1280, K=4096 or (M,K)=(14,2048), pack once outside capture via
    weight.view(N//16,16,K//64,4,16).permute(0,2,3,1,4).contiguous().
    All other K=2048 shapes use row-major weights. Both scales must be
    contiguous with M and N elements respectively. The integer dot product
    is multiplied by the product of the scales before rounding to BF16.
    """
    from .. import op

    return op.gemm_w8a8_packed(x, weight, scale_x, scale_w)


def try_gemm_w8a8_packed(x, weight, scale_x, scale_w, existing=None):
    """Allow budgeted K=1280 warmup. Shared and external packs are read-only."""
    if x.ndim != 2 or weight.ndim != 2 or not x.is_cuda:
        return None
    m, k = x.shape
    n = weight.shape[0]
    if not supports_gemm_w8a8_packed(m, n, k) or weight.shape[1] != k:
        return None
    from .. import op
    from .frozen import _CACHE, _cached, _eligible

    if (
        not hasattr(op, "gemm_w8a8_packed")
        or x.dtype != torch.int8
        or weight.dtype != torch.int8
        or not _eligible(x, weight)
        or scale_x.numel() != m
        or scale_w.numel() != n
        or any(
            t.device != x.device
            or t.dtype != torch.float32
            or t.requires_grad
            or t.is_neg()
            or not t.is_contiguous()
            or t.data_ptr() % 16
            for t in (scale_x, scale_w)
        )
    ):
        return None

    key = (weight.device, weight.data_ptr())
    if k == 2048 and m != 14:
        if key + (tuple(weight.shape), weight.dtype, "int8") in _CACHE:
            return None
        return gemm_w8a8_packed(x, weight, scale_x, scale_w)
    if k == 1280:
        # _cached checks capture, device headroom and the shared budget.
        try:
            packed = _cached(weight, "int8", existing)
        except torch.cuda.OutOfMemoryError:
            return None
    else:
        if k == 2048:
            entry = _CACHE.get(key + (tuple(weight.shape), weight.dtype, "int8"))
        else:
            from .tuned import _FFN

            entry = _FFN.get(key + (n, k))
        version = None if weight.is_inference() else weight._version
        if entry is None or entry[1] != version:
            return None
        source, _, packed = entry
        if (
            source.shape != weight.shape
            or source.dtype != weight.dtype
            or source.device != weight.device
            or source.data_ptr() != weight.data_ptr()
        ):
            return None
    if (
        packed is None
        or packed.device != x.device
        or packed.dtype != torch.int8
        or packed.shape != (n // 16, k // 64, 4, 16, 16)
        or not packed.is_contiguous()
        or packed.is_neg()
        or packed.data_ptr() % 16
    ):
        return None
    return gemm_w8a8_packed(x, packed, scale_x, scale_w)
