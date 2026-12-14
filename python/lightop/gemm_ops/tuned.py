# SPDX-License-Identifier: Apache-2.0
"""Optional measured gfx936 INT8 x INT8 -> BF16 paths for frozen projections."""

import torch

_SOLUTIONS = {
    (65, 4096, 2048): 11766,
    (70, 4096, 2048): 11766,
    (75, 4096, 2048): 11766,
    (80, 4096, 2048): 11766,
    (1, 4096, 4096): -1,
    (2, 4096, 4096): -1,
    (3, 4096, 4096): -1,
    (4, 4096, 4096): -1,
    (5, 4096, 4096): -1,
    (6, 4096, 4096): -1,
    (7, 4096, 4096): -1,
    (8, 4096, 4096): -1,
    (9, 4096, 4096): -1,
    (10, 4096, 4096): -1,
    (11, 4096, 4096): -1,
    (12, 4096, 4096): -1,
    (13, 4096, 4096): -1,
    (70, 4096, 4096): 11765,
    (75, 4096, 4096): 11765,
    (80, 4096, 4096): 11765,
    (70, 4096, 14336): 11717,
    (75, 4096, 14336): 11717,
    (1, 28672, 4096): 11749,
    (2, 28672, 4096): 11762,
    (3, 28672, 4096): -1,
    (4, 28672, 4096): -1,
    (5, 28672, 4096): -1,
    (6, 28672, 4096): -1,
    (7, 28672, 4096): -1,
    (8, 28672, 4096): -1,
    (9, 28672, 4096): -1,
    (10, 28672, 4096): -1,
    (11, 28672, 4096): -1,
    (12, 28672, 4096): -1,
    (13, 28672, 4096): -1,
    (14, 28672, 4096): -1,
    (15, 28672, 4096): -1,
    (16, 28672, 4096): -1,
    (25, 28672, 4096): 11765,
    (35, 28672, 4096): 11765,
    (30, 32768, 1280): 11807,
    (35, 32768, 1280): 11807,
    (45, 32768, 1280): 11807,
}


def try_gemm_w8a8_tuned(x, weight, scale_x, scale_w):
    """Run a measured row-major W8A8 projection, or return None for other layouts.

    Input is [M,K], weight is [N,K], and scales are contiguous FP32 vectors
    with one element per token and per output respectively. No bias or epilogue.
    Only intended for matching DTK 26.04.1 on the 80 CU gfx936 build.
    """
    if (
        not x.is_cuda
        or x.ndim != 2
        or weight.ndim != 2
        or torch.compiler.is_compiling()
        or any(t.requires_grad or t.is_neg() for t in (x, weight, scale_x, scale_w))
        or torch.version.hip != "6.3.26113"
        or torch.__version__.split("+")[0] != "2.11.0"
    ):
        return None
    m, k = x.shape
    n = weight.shape[0]
    solution = _SOLUTIONS.get((m, n, k))
    if (
        solution is None
        or weight.shape[1] != k
        or x.dtype != torch.int8
        or weight.dtype != torch.int8
        or scale_x.dtype != torch.float32
        or scale_w.dtype != torch.float32
        or scale_x.numel() != m
        or scale_w.numel() != n
        or x.device != torch.device("cuda", torch.cuda.current_device())
        or any(
            t.device != x.device or not t.is_contiguous() or t.data_ptr() % 16
            for t in (x, weight, scale_x, scale_w)
        )
    ):
        return None
    props = torch.cuda.get_device_properties(x.device)
    if props.gcnArchName.split(":")[0] != "gfx936" or props.multi_processor_count != 80:
        return None
    if solution == -1:
        return _ffn(x, weight, scale_x, scale_w)
    from lightop import op

    fn = getattr(op, "_lmslimquant_blaslt_w8a8_bf16_gemm_cached", None)
    if fn is None:
        return None
    return fn(x, weight.T, scale_x.view(m, 1), scale_w.view(n, 1), solution)


# Keep a reference to the original storage to prevent recycling its address.
# Inference tensors have no version counter and must be immutable. The cache
# is private to the model process and bounded to 1 GiB across all FFN layers.
_FFN = {}
_LIMIT = 1 << 30


def _ffn(x, weight, sx, sw):
    from lightop import op as native

    fn = getattr(native, "gemm_w8a8_ffn", None)
    if fn is None or weight.requires_grad:
        return None
    n, k = weight.shape
    key = (weight.device, weight.data_ptr(), n, k)
    version = None if weight.is_inference() else weight._version
    current = _FFN.get(key)
    if current is None or current[1] != version:
        if torch.cuda.is_current_stream_capturing():
            return None
        from .frozen import _ENABLED, _fits_budget

        taken = sum(v[2].numel() for v in _FFN.values() if v[2].device == weight.device)
        if (
            (_ENABLED and not _fits_budget(weight, n * k))
            or taken + n * k > _LIMIT
            or torch.cuda.mem_get_info(x.device)[0] < n * k + (512 << 20)
        ):
            return None
        packed = weight.view(n // 16, 16, k // 64, 4, 16).permute(0, 2, 3, 1, 4).contiguous()
        torch.cuda.current_stream().synchronize()
        current = (weight, version, packed)
        _FFN[key] = current
    return fn(x, current[2], sx, sw)
