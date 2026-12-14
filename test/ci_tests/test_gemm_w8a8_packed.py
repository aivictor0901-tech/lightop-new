# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Packed INT8 GEMM selection, integer reference and graph replay."""

import pytest
import torch

CASES = [
    (m, n, k)
    for n, k, rows in (
        (32768, 1280, (13, 14, 15, 16, *range(20, 81, 5))),
        (4096, 4096, (*range(1, 17), 20, 25)),
        (4096, 2048, (9, 12, 14, 15, 20)),
    )
    for m in rows
]


def _pack(w):
    n, k = w.shape
    return w.view(n // 16, 16, k // 64, 4, 16).permute(0, 2, 3, 1, 4).contiguous()


def _reference(x, w, sx, sw):
    dots = x.int() @ w.int().T
    return (dots.float() * (sx.reshape(-1, 1) * sw.reshape(1, -1))).bfloat16()


def test_packed_byte_order_and_rounding():
    w = torch.arange(32 * 128).to(torch.int8).view(32, 128)
    packed = _pack(w)
    for row in (0, 15, 16, 31):
        for col in (0, 15, 16, 63, 64, 127):
            assert packed[row // 16, col // 64, (col // 16) % 4, row % 16, col % 16] == w[row, col]
    x = torch.tensor([[-128, 127], [1, -1]], dtype=torch.int8)
    y = _reference(x, x, torch.tensor([0.5, 1.0]), torch.tensor([1.0, 0.25]))
    assert torch.equal(y, torch.tensor([[16256, -31.875], [-255, 0.5]], dtype=torch.bfloat16))


@pytest.fixture
def api():
    if torch.version.hip is None or not torch.cuda.is_available():
        pytest.skip("requires an HCU")
    prop = torch.cuda.get_device_properties(0)
    if prop.gcnArchName.split(":")[0] != "gfx936" or prop.multi_processor_count != 80:
        pytest.skip("requires 80-CU gfx936")
    from lightop import gemm_ops

    return gemm_ops


@pytest.mark.parametrize("m,n,k", CASES)
def test_exact_outputs(api, m, n, k):
    assert api.supports_gemm_w8a8_packed(m, n, k)
    rng = torch.Generator().manual_seed(875 + m)
    x = torch.randint(-128, 128, (m, k), dtype=torch.int8, generator=rng)
    w = torch.randint(-128, 128, (n, k), dtype=torch.int8, generator=rng)
    sx = torch.rand(m, generator=rng)
    sw = torch.rand(n, generator=rng)
    x[0].fill_(-128)
    w[0].fill_(-128)
    weight = w.cuda() if k == 2048 and m != 14 else _pack(w.cuda())
    args = (x.cuda(), weight, sx.cuda(), sw.cuda())
    out = api.gemm_w8a8_packed(*args)
    assert out.shape == (m, n) and out.dtype == torch.bfloat16
    # Check channels across the entire output without a full large CPU matmul.
    cols = torch.linspace(0, n - 1, 257, dtype=torch.float64).long()
    cols = torch.cat([cols, torch.tensor([1, 15, 16, 31, 32, 63, 64])])
    expected = _reference(x, w[cols], sx, sw[cols])
    assert torch.equal(out.cpu()[:, cols].view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("m", [9, 14])
def test_graph_and_guards(api, m):
    x = torch.ones((m, 2048), dtype=torch.int8, device="cuda")
    w = torch.ones((4096, 2048), dtype=torch.int8, device="cuda")
    valid, invalid = (_pack(w), w) if m == 14 else (w, _pack(w))
    sx = torch.ones(m, device="cuda")
    sw = torch.ones(4096, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        api.gemm_w8a8_packed(x, valid, sx, sw)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = api.gemm_w8a8_packed(x, valid, sx, sw)
        x.fill_(-2)
        graph.replay()
        assert torch.all(out == -4096)
    for args in (
        (x[:8], valid, sx[:8], sw),
        (x, invalid, sx, sw),
        (x, valid, sx.double(), sw),
        (x, valid, sx, sw[:-1]),
    ):
        with pytest.raises(RuntimeError):
            api.gemm_w8a8_packed(*args)


def test_weight_cache_policy(api, monkeypatch):
    from lightop.gemm_ops import frozen, packed, tuned

    monkeypatch.setattr(frozen, "_CACHE", {})
    monkeypatch.setattr(tuned, "_FFN", {})
    monkeypatch.setattr(frozen, "_eligible", lambda x, w: True)
    monkeypatch.setattr(packed, "gemm_w8a8_packed", lambda x, w, sx, sw: w)

    def make_args(m, n, k):
        return (
            torch.ones((m, k), dtype=torch.int8, device="cuda"),
            torch.ones((n, k), dtype=torch.int8, device="cuda"),
            torch.ones(m, device="cuda"),
            torch.ones(n, device="cuda"),
        )

    dispatch = packed.try_gemm_w8a8_packed
    args = make_args(80, 32768, 1280)
    w = args[1]
    key = (w.device, w.data_ptr())
    monkeypatch.setattr(frozen, "_LIMIT", 0)
    assert dispatch(*args) is None
    monkeypatch.setattr(frozen, "_LIMIT", 256 << 20)
    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        assert dispatch(*args) is None
    assert not frozen._CACHE
    external = {}
    assert dispatch(*args, existing=external) is None
    assert not external and not frozen._CACHE
    result = dispatch(*args)
    assert result is not None and torch.equal(result, _pack(w))
    external[key] = (w, w._version, result)
    assert dispatch(*args, existing=external) is result
    w.zero_()
    assert dispatch(*args, existing=external) is None
    assert external[key][2] is result

    for m, k in ((14, 2048), (25, 4096)):
        args = make_args(m, 4096, k)
        w = args[1]
        key = (w.device, w.data_ptr())
        assert dispatch(*args) is None
        weight = _pack(w)
        entry = (w, w._version, weight)
        if k == 2048:
            frozen._CACHE[key + (tuple(w.shape), w.dtype, "int8")] = entry
        else:
            tuned._FFN[key + (4096, k)] = entry
        assert dispatch(*args) is weight
        w.zero_()
        assert dispatch(*args) is None
