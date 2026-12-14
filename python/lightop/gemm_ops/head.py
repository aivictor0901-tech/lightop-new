# SPDX-License-Identifier: Apache-2.0
"""Optional vocabulary projection with frozen GEMM version and layout guards."""

import torch

from .frozen import _cached, _eligible

_HEAD = {
    24: (21150, True),
    48: (21315, True),
    72: (21154, True),
    88: (21315, True),
    96: (3225, False),
    104: (3034, False),
    112: (3034, False),
    120: (3091, False),
    128: (3091, False),
    160: (3240, False),
    200: (3240, False),
    240: (3240, False),
    280: (21383, True),
    320: (21383, True),
    360: (21374, True),
    400: (3240, False),
    440: (3240, False),
    480: (3240, False),
    520: (21374, True),
    560: (21374, True),
    600: (3240, False),
    640: (3240, False),
}


def try_lm_head(x, w):
    if (
        x.ndim != 2
        or w.shape != (16384, 4096)
        or x.shape[1] != 4096
        or x.dtype != torch.bfloat16
        or w.dtype != x.dtype
    ):
        return None
    sel = _HEAD.get(x.shape[0])
    if sel is None or not _eligible(x, w):
        return None
    from lightop import op as native

    fn = getattr(native, "_gemm_nn_head", None)
    if fn is None:
        return None
    solution, trans = sel
    a = w if trans else _cached(w, "bf16")
    return None if a is None else fn(x, a, solution, trans)
