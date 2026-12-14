# SPDX-License-Identifier: Apache-2.0
"""Check indexed TN projections with original contiguous weights."""

import pytest
import torch
import torch.nn.functional as F
from lightop.gemm_ops import frozen, ordered


@pytest.fixture
def gpu(monkeypatch):
    if not torch.cuda.is_available() or not torch.version.hip:
        pytest.skip("requires ROCm")
    monkeypatch.setattr(frozen, "_ENABLED", True)
    monkeypatch.setattr(ordered, "_ENABLED", True)
    monkeypatch.setattr(frozen, "_CACHE", {})
    monkeypatch.setattr(frozen, "_LIMIT", 0)
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    with torch.cuda.stream(torch.cuda.Stream()), torch.inference_mode():
        probe = torch.empty((1, 16), device="cuda")
        if not frozen._eligible(probe, probe):
            pytest.skip("requires the measured gfx936 build")
        yield


def _reference(x, w, fp32):
    if fp32:
        return F.linear(x.float(), w.float())
    if x.ndim == 2:
        return F.linear(x, w)
    y = x.new_empty((*x.shape[:2], w.shape[1]))
    torch.bmm(x.transpose(0, 1), w.transpose(1, 2), out=y.transpose(0, 1))
    return y


@pytest.mark.parametrize("m,n,k,b,fp32", list(ordered._CHOICES))
def test_ordered_projection(gpu, m, n, k, b, fp32):
    gen = torch.Generator(device="cuda").manual_seed(73493 + m)
    x_shape = (m, k) if b == 1 else (m, b, k)
    w_shape = (n, k) if b == 1 else (b, n, k)
    x = torch.randn(x_shape, generator=gen, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(
        w_shape, generator=gen, device="cuda", dtype=torch.float32 if fp32 else torch.bfloat16
    )
    eager = ordered.try_ordered(x, w, bool(fp32))
    assert eager is not None and eager.is_contiguous()
    assert eager.dtype == w.dtype and eager.shape == (*x.shape[:-1], n)
    bits = torch.int32 if fp32 else torch.int16
    assert torch.equal(eager.view(bits), _reference(x, w, fp32).view(bits))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        # Both a missing NN solution and a zero cache budget use this route.
        actual = frozen.try_projection(x, w, fp32=bool(fp32))
    assert actual is not None and not frozen._CACHE
    for scale in (1.0, 0.0, 1.0e-4, 2.0):
        x.normal_(generator=gen).mul_(scale)
        graph.replay()
        expected = _reference(x, w, fp32)
        assert torch.equal(actual.view(bits), expected.view(bits))


def test_ordered_misses(gpu, monkeypatch):
    from lightop import op

    x = torch.zeros(5, 4096, device="cuda", dtype=torch.bfloat16)
    w = torch.zeros(512, 4096, device="cuda", dtype=torch.bfloat16)
    assert ordered.try_ordered(x[:4], w) is None
    assert ordered.try_ordered(x, w.float()) is None
    assert ordered.try_ordered(x, w, fp32=True) is None
    assert ordered.try_ordered(x, w.T.contiguous()) is None
    assert op._gemm_nn_ordered(x, w, 21147, 0, 0) is None
    assert op._gemm_nn_ordered(x, w, 21147, 8, 3) is None
    monkeypatch.setattr(ordered, "_ENABLED", False)
    assert ordered.try_ordered(x, w) is None
