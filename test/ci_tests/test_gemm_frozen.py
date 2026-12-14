# SPDX-License-Identifier: Apache-2.0
"""Frozen row-major projections and K-partitioned W8A8 decode, 80 CU gfx936."""

import pytest
import torch
from lightop.gemm_ops import frozen as route


def test_external_cache_rejects_alias_layout_and_mutation():
    w = torch.zeros((32, 128), dtype=torch.int8)
    packed = w.view(2, 16, 2, 4, 16).permute(0, 2, 3, 1, 4).contiguous()
    key = (w.device, w.data_ptr())
    bank = {key: (w, w._version, packed)}
    assert route._cached(w, "int8", bank) is packed
    assert route._cached(w.view(16, 256), "int8", bank) is None
    bank[key] = (w, w._version, w)
    assert route._cached(w, "int8", bank) is None
    bank[key] = (w, w._version, packed)
    w.add_(1)
    assert route._cached(w, "int8", bank) is None
    assert bank[key][2] is packed


def eligible():
    if torch.version.hip != "6.3.26113" or not torch.cuda.is_available():
        return False
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return (
        props.gcnArchName.split(":")[0] == "gfx936"
        and props.multi_processor_count == 80
        and torch.__version__.split("+")[0] == "2.11.0"
    )


@pytest.fixture
def gpu(monkeypatch):
    if not eligible():
        pytest.skip("requires the measured gfx936 build")
    monkeypatch.setattr(route, "_ENABLED", True)
    monkeypatch.setattr(route, "_LIMIT", 1 << 30)
    monkeypatch.setattr(route, "_CACHE", {})
    with torch.cuda.stream(torch.cuda.Stream()), torch.inference_mode():
        yield


@pytest.mark.parametrize(
    "m,n,k",
    [
        (2, 4096, 2048),
        (12, 4096, 2048),
        (1, 32768, 1280),
        (30, 32768, 1280),
        (7, 4096, 14336),
        (50, 4096, 2048),
    ],
)
def test_w8(gpu, m, n, k):
    x = torch.randint(-128, 128, (m, k), dtype=torch.int8, device="cuda")
    w = torch.randint(-128, 128, (n, k), dtype=torch.int8, device="cuda")
    sx = torch.rand(m, 1, device="cuda")
    sw = torch.rand(n, 1, device="cuda")
    assert route.try_w8(x, w, sx, sw[:-1]) is None
    assert route.try_w8(x, w, sx, sw) is not None
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
        y = route.try_w8(x, w, sx, sw)
    for it in range(5):
        x.random_(-128, 128)
        if it == 1:
            sx.zero_()
        if it == 2:
            x.fill_(-128)
            sx.uniform_()
        g.replay()
        cols = torch.randint(0, n, (128,), device="cuda")
        rows = torch.randint(0, m, (128,), device="cuda")
        dot = (x[rows].long() * w[cols].long()).sum(-1)
        ref = (dot.float() * (sx[rows, 0] * sw[cols, 0])).bfloat16()
        assert torch.equal(y[rows, cols].view(torch.int16), ref.view(torch.int16))


@pytest.mark.parametrize("m", [1, 2, 6, 8, 16, 25, 40, 60, 80])
def test_fp32_from_bf16(gpu, m):
    x = torch.randn(m, 4096, dtype=torch.bfloat16, device="cuda")
    w = torch.randn(1024, 4096, dtype=torch.bfloat16, device="cuda")
    assert route.try_projection(x, w, fp32=True) is not None
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
        y = route.try_projection(x, w, fp32=True)
    for _ in range(12):
        x.normal_()
        g.replay()
        ref = torch.mm(x.float(), w.float().T)
        assert torch.equal(ref.view(torch.int32), y.view(torch.int32))


def test_fallback(gpu, monkeypatch):
    x = torch.randn(16, 4096, dtype=torch.float32, device="cuda")
    w = torch.randn(1024, 4096, dtype=torch.float32, device="cuda")
    assert route.try_projection(x[:, :32], w[:, :32], fp32=True) is None
    assert route.try_projection(x, w) is None
    monkeypatch.setattr(route, "_ENABLED", False)
    assert route.try_projection(x, w, fp32=True) is None
    monkeypatch.setattr(route, "_ENABLED", True)
    monkeypatch.setattr(route, "_LIMIT", 1)
    assert route.try_projection(x, w, fp32=True) is None
    assert not route._CACHE
    monkeypatch.setattr(route, "_LIMIT", 1 << 30)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
        out = route.try_projection(x, w, fp32=True)
        x.add_(1)
    assert out is None and not route._CACHE
