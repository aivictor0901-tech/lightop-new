# SPDX-License-Identifier: Apache-2.0
"""Optional projections for frozen inference weights on the tuned gfx936 build.

Set LIGHTOP_GEMM_FROZEN=1 before import. Warm up each stream before graph
capture. Weights must remain immutable until every graph is destroyed. The
per-device packing budget defaults to 2048 MiB, with 128 MiB reserved for
the vocabulary projection. Set LIGHTOP_GEMM_CACHE_MIB=0 for no new packs.
An unsupported shape, layout or library build returns None for caller fallback.
"""

import os
from functools import lru_cache

import torch

_ENABLED = os.environ.get("LIGHTOP_GEMM_FROZEN") == "1"
_CACHE = {}
_LIMIT = max(0, int(os.environ.get("LIGHTOP_GEMM_CACHE_MIB", "2048"))) << 20 if _ENABLED else 0
_NN = {
    (1, 1024, 4096, 1, 1): 33807,
    (2, 1024, 4096, 1, 1): 33808,
    (3, 1024, 4096, 1, 1): 33808,
    (4, 1024, 4096, 1, 1): 33808,
    (5, 1024, 4096, 1, 1): 33808,
    (6, 1024, 4096, 1, 1): 33808,
    (7, 1024, 4096, 1, 1): 33808,
    (8, 1024, 4096, 1, 1): 33808,
    (9, 1024, 4096, 1, 1): 33808,
    (10, 1024, 4096, 1, 1): 33807,
    (11, 1024, 4096, 1, 1): 33809,
    (12, 1024, 4096, 1, 1): 33808,
    (13, 1024, 4096, 1, 1): 33810,
    (14, 1024, 4096, 1, 1): 33978,
    (15, 1024, 4096, 1, 1): 33978,
    (16, 1024, 4096, 1, 1): 33809,
    (20, 1024, 4096, 1, 1): 33980,
    (25, 1024, 4096, 1, 1): 33501,
    (35, 1024, 4096, 1, 1): 33501,
    (40, 1024, 4096, 1, 1): 33501,
    (60, 1024, 4096, 1, 1): 34068,
    (65, 1024, 4096, 1, 1): 33694,
    (70, 1024, 4096, 1, 1): 33694,
    (75, 1024, 4096, 1, 1): 34065,
    (80, 1024, 4096, 1, 1): 0,
    (1, 1024, 4096, 8, 0): 2266,
    (20, 1024, 4096, 8, 0): 3242,
    (25, 1024, 4096, 8, 0): 3242,
    (35, 1024, 4096, 8, 0): 3245,
    (40, 1024, 4096, 8, 0): 3245,
    (50, 1024, 4096, 8, 0): 3245,
    (55, 1024, 4096, 8, 0): 3040,
    (60, 1024, 4096, 8, 0): 3245,
    (65, 1024, 4096, 8, 0): 3256,
    (70, 1024, 4096, 8, 0): 3225,
    (75, 1024, 4096, 8, 0): 3225,
    (80, 1024, 4096, 8, 0): 3256,
    (40, 4096, 1280, 1, 0): 3243,
    (50, 4096, 1280, 1, 0): 3243,
    (55, 4096, 1280, 1, 0): 3243,
    (60, 4096, 1280, 1, 0): 3243,
    (65, 4096, 1280, 1, 0): 3245,
    (70, 4096, 1280, 1, 0): 3040,
    (75, 4096, 1280, 1, 0): 3040,
    (80, 4096, 1280, 1, 0): 3245,
    (35, 4096, 4096, 1, 0): 3243,
    (40, 4096, 4096, 1, 0): 3243,
    (45, 4096, 4096, 1, 0): 3243,
    (50, 4096, 4096, 1, 0): 3243,
    (55, 4096, 4096, 1, 0): 3243,
    (60, 4096, 4096, 1, 0): 3243,
    (65, 4096, 4096, 1, 0): 3245,
    (70, 4096, 4096, 1, 0): 3245,
    (75, 4096, 4096, 1, 0): 3245,
    (80, 4096, 4096, 1, 0): 3245,
    (65, 4096, 8192, 1, 0): 3245,
    (70, 4096, 8192, 1, 0): 3245,
    (75, 4096, 8192, 1, 0): 3245,
    (80, 4096, 8192, 1, 0): 3245,
    (1, 16384, 4096, 1, 0): 2690,
    (1, 20480, 6144, 1, 0): 2744,
    (20, 20480, 6144, 1, 0): 3118,
}
_W8 = {
    (1, 4096, 2048): 11411,
    (2, 4096, 2048): 11411,
    (3, 4096, 2048): 11411,
    (4, 4096, 2048): 11411,
    (5, 4096, 2048): 11411,
    (6, 4096, 2048): 11411,
    (7, 4096, 2048): 11411,
    (8, 4096, 2048): 11411,
    (12, 4096, 2048): 11411,
    (45, 4096, 2048): 200009,
    (50, 4096, 2048): 200009,
    (55, 4096, 2048): 200009,
    (35, 4096, 4096): 200009,
    (5, 4096, 14336): 11411,
    (7, 4096, 14336): 11411,
    (8, 4096, 14336): 11411,
    (1, 32768, 1280): 11411,
    (2, 32768, 1280): 11411,
    (3, 32768, 1280): 11411,
    (4, 32768, 1280): 11411,
    (5, 32768, 1280): 11411,
    (7, 32768, 1280): 11411,
    (30, 32768, 1280): 22221,
}

if _ENABLED:
    _W8.update(
        {
            (6, 32768, 1280): 80006,
            (8, 32768, 1280): 80006,
            (9, 32768, 1280): 80006,
            (10, 32768, 1280): 80006,
            (11, 32768, 1280): 80006,
            (12, 32768, 1280): 80006,
            (13, 32768, 1280): 80006,
            (14, 32768, 1280): 80006,
            (15, 32768, 1280): 80006,
            (16, 32768, 1280): 80006,
            (20, 32768, 1280): 80006,
            (25, 32768, 1280): 80006,
            (30, 32768, 1280): 80006,
            (35, 32768, 1280): 80014,
            (40, 32768, 1280): 80019,
            (50, 32768, 1280): 80011,
        }
    )


def _eligible(x, weight):
    if (
        not _ENABLED
        or not x.is_cuda
        or torch.compiler.is_compiling()
        or (torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad))
        or x.is_neg()
        or weight.is_neg()
        or x.device != weight.device
        or not weight.is_contiguous()
        or not x.is_contiguous()
        or (x.data_ptr() | weight.data_ptr()) & 15
        or torch.version.hip != "6.3.26113"
        or torch.__version__.split("+")[0] != "2.11.0"
        or x.device.index != torch.cuda.current_device()
    ):
        return False
    prop = torch.cuda.get_device_properties(x.device)
    return prop.multi_processor_count == 80 and prop.gcnArchName.split(":")[0] == "gfx936"


@lru_cache(maxsize=4)
def _has_slide9_modules(directory):
    # The native loader eagerly opens both objects, even for BF16 output.
    # Mirror its literal directory + filename concatenation.
    if not directory or not directory.endswith(os.sep):
        return False
    for dtype in ("FP16", "BF16"):
        path = directory + f"gemm_w8a8_smooth_64x64x128_WGM1_TN_{dtype}_WARPM1_WARPK1_WARPN4.co"
        if not os.path.isfile(path) or not os.access(path, os.R_OK):
            return False
    return True


def _fits_budget(w, needed, *, head=False):
    from .tuned import _FFN

    used = 0
    reserve = 0 if head else 128 << 20
    for bank in (_CACHE, _FFN):
        for weight, _, packed in bank.values():
            if packed.device != w.device:
                continue
            used += packed.numel() * packed.element_size()
            if weight.shape == (16384, 4096) and packed.dtype == torch.bfloat16:
                reserve = 0
    return used + needed + reserve <= _LIMIT


def _cached(w, kind, existing=None):
    from_cache = existing is not None
    bank = existing if from_cache else _CACHE
    key = (w.device, w.data_ptr())
    if not from_cache:
        key += (tuple(w.shape), w.dtype, kind)
    item = bank.get(key)
    version = None if w.is_inference() else w._version
    if item is not None and item[1] == version:
        if from_cache:
            # External caches key by pointer only. A view with a different
            # shape or a different packing convention can share that key.
            source, _, packed = item
            n, k = w.shape
            if (
                kind != "int8"
                or source.shape != w.shape
                or source.device != w.device
                or source.data_ptr() != w.data_ptr()
                or source.dtype != w.dtype
                or not source.is_contiguous()
                or packed.shape != (n // 16, k // 64, 4, 16, 16)
                or packed.dtype != torch.int8
                or packed.device != w.device
                or not packed.is_contiguous()
                or packed.is_neg()
                or packed.data_ptr() % 16
            ):
                return None
        return item[2]
    if from_cache:
        return None
    if torch.cuda.is_current_stream_capturing():
        return None
    needed = w.numel() * (4 if kind == "fp32" else w.element_size())
    if not _fits_budget(w, needed, head=kind == "bf16" and w.shape == (16384, 4096)):
        return None
    if torch.cuda.mem_get_info(w.device)[0] < needed + (512 << 20):
        return None
    if kind == "int8":
        n, k = w.shape
        t = w.view(n // 16, 16, k // 64, 4, 16).permute(0, 2, 3, 1, 4).contiguous()
    else:
        t = w.transpose(-1, -2).to(
            dtype=torch.float32 if kind == "fp32" else w.dtype,
            memory_format=torch.contiguous_format,
            copy=True,
        )
    torch.cuda.current_stream().synchronize()
    bank[key] = (w, version, t)
    return t


def try_projection(x, weight, *, fp32=False):
    """Return None for misses. Use fp32 only where both inputs were cast to float."""
    if (
        not _ENABLED
        or x.ndim not in (2, 3)
        or x.ndim != weight.ndim
        or x.shape[-1] != weight.shape[-1]
        or not _eligible(x, weight)
    ):
        return None
    if fp32:
        if (
            x.dtype not in (torch.float32, torch.bfloat16)
            or weight.dtype not in (torch.float32, torch.bfloat16)
            or torch.backends.cuda.matmul.allow_tf32
        ):
            return None
    elif x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return None
    if x.ndim == 3 and (x.size(1) != 8 or weight.size(0) != 8):
        return None
    key = (x.size(0), weight.size(-2), x.size(-1), 8 if x.ndim == 3 else 1, int(fp32))
    idx = _NN.get(key)
    from .ordered import try_ordered

    if idx is None:
        return try_ordered(x, weight, fp32)
    from lightop import op as native

    fn = getattr(native, "_gemm_nn_indexed", None)
    if fn is None:
        return None
    wt = _cached(weight, "fp32" if fp32 else "bf16")
    if wt is None:
        return try_ordered(x, weight, fp32)
    return fn(x.float() if fp32 else x, wt, idx)


def try_w8(x, w, sx, sw, existing=None):
    """Method 3 only, contiguous row-major INT8, per-row and per-channel scales."""
    if not _ENABLED or x.ndim != 2 or w.ndim != 2:
        return None
    from .packed import try_gemm_w8a8_packed

    if sx.requires_grad or sw.requires_grad or sx.is_neg() or sw.is_neg():
        return None
    packed = try_gemm_w8a8_packed(x, w, sx, sw, existing)
    if packed is not None:
        return packed
    m, k = x.shape
    n = w.size(0)
    i = _W8.get((m, n, k))
    if (
        i is None
        or w.shape[1] != k
        or x.dtype != torch.int8
        or w.dtype != torch.int8
        or sx.numel() != m
        or sw.numel() != n
        or not _eligible(x, w)
        or any(
            t.device != x.device
            or t.dtype != torch.float32
            or not t.is_contiguous()
            or t.data_ptr() % 16
            for t in (sx, sw)
        )
    ):
        return None
    from lightop import op

    if i >= 200000:
        if (
            i != 200009
            or not hasattr(op, "gemm_w8a8_smooth_asm")
            or not _has_slide9_modules(os.getenv("LIGHTOP_ASM_DIR"))
        ):
            return None
        return op.gemm_w8a8_smooth_asm(
            x, w.T, sx.view(m, 1), sw.view(n, 1), None, torch.bfloat16, m, n, k, True, i - 200000
        )
    if i >= 100000:
        if not hasattr(op, "_lmslimquant_blaslt_w8a8_bf16_gemm_cached"):
            return None
        return op._lmslimquant_blaslt_w8a8_bf16_gemm_cached(
            x, w.T, sx.view(m, 1), sw.view(n, 1), i - 100000
        )
    fn = getattr(op, "_gemm_w8a8_kpart", None)
    if fn is None:
        return None
    t = _cached(w, "int8", existing if (n, k) == (32768, 1280) else None)
    return None if t is None else fn(x, t, sx, sw, i)
