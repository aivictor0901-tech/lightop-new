# SPDX-License-Identifier: Apache-2.0
"""Bit-exact gfx936 WQ_B and graph-replay tests, including non-bucket batch sizes."""

import pytest
import torch
from lightop.gemm_ops import gemm_w8a8_decode, pack_w8a8_decode_weight


@pytest.fixture(scope="module")
def projection():
    if not torch.cuda.is_available() or not torch.version.hip:
        pytest.skip("requires gfx936")
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    if arch != "gfx936":
        pytest.skip("requires gfx936")
    rng = torch.Generator(device="cuda").manual_seed(121217)
    weight = torch.randint(-128, 128, (32768, 1280), generator=rng, device="cuda", dtype=torch.int8)
    return weight, pack_w8a8_decode_weight(weight), rng


@pytest.mark.parametrize("m", [*range(1, 17), 20, 25])
def test_w8_decode(m, projection):
    w, pw, rng = projection
    torch.cuda.synchronize()
    with torch.cuda.stream(torch.cuda.Stream()):
        a = torch.randint(-128, 128, (m, 1280), device="cuda", dtype=torch.int8, generator=rng)
        sx = torch.rand(m, 1, device="cuda", generator=rng) * 0.03
        sw = torch.rand(32768, 1, device="cuda", generator=rng) * 0.02
        gemm_w8a8_decode(a, pw, sx, sw)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            y = gemm_w8a8_decode(a, pw, sx, sw)
        assert y.shape == (m, 32768) and y.dtype == torch.bfloat16
        cols = torch.cat(
            (
                torch.arange(32, device="cuda"),
                torch.randint(32768, (256,), device="cuda", generator=rng),
                torch.tensor([32767], device="cuda"),
            )
        )
        for case in range(4):
            if case == 1:
                a.fill_(-128)
                sx.fill_(0.03125)
                sw.fill_(0.125)
            elif case == 2:
                a.zero_()
                sw.zero_()
            elif case == 3:
                a.random_(-128, 128, generator=rng)
                sx.uniform_(0, 0.2, generator=rng)
                sw.uniform_(0, 0.1, generator=rng)
            graph.replay()
            dot = (a[:, None].int() * w[cols].int()).sum(-1, dtype=torch.int32)
            expected = (dot.float() * (sx * sw[cols].T)).bfloat16()
            assert torch.equal(expected.view(torch.int16), y[:, cols].view(torch.int16))


def test_decode_guards(projection):
    w, pw, _ = projection
    x = w[:1]
    sx = torch.ones(1, device="cuda")
    sw = torch.ones(32768, device="cuda")
    with pytest.raises(ValueError):
        pack_w8a8_decode_weight(w.T)
    with pytest.raises(RuntimeError, match="unsupported"):
        gemm_w8a8_decode(w[:17], pw, sx, sw)
    with pytest.raises(RuntimeError, match="weight"):
        gemm_w8a8_decode(x, w, sx, sw)
    with pytest.raises(RuntimeError, match="FP32"):
        gemm_w8a8_decode(x, pw, sx.half(), sw)
    with pytest.raises(RuntimeError, match="contiguous"):
        gemm_w8a8_decode(x.expand(8, -1), pw, sx, sw)
    with pytest.raises(RuntimeError, match="aligned"):
        gemm_w8a8_decode(w.flatten()[1:1281].view(1, -1), pw, sx, sw)
