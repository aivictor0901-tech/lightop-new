# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from lightop import op
from lightop.gemm_ops.tuned import try_gemm_w8a8_tuned


def compatible():
    if not torch.cuda.is_available() or torch.version.hip != "6.3.26113":
        return False
    prop = torch.cuda.get_device_properties(0)
    return (
        prop.gcnArchName.split(":")[0] == "gfx936"
        and prop.multi_processor_count == 80
        and torch.__version__.split("+")[0] == "2.11.0"
    )


@pytest.mark.skipif(not compatible(), reason="measured gfx936 build only")
@pytest.mark.parametrize("n,m", [(4096, 1), (4096, 8), (4096, 13), (28672, 16)])
def test_gemm_w8a8_ffn(n, m):
    with torch.cuda.stream(torch.cuda.Stream()), torch.inference_mode():
        x = torch.randint(-128, 128, (m, 4096), dtype=torch.int8, device="cuda")
        w = torch.randint(-128, 128, (n, 4096), dtype=torch.int8, device="cuda")
        sx = torch.rand((m, 1), device="cuda")
        sw = torch.rand((n, 1), device="cuda")
        assert try_gemm_w8a8_tuned(x, w, sx, sw[:-1]) is None
        assert try_gemm_w8a8_tuned(x, w, sx, sw) is not None
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            y = try_gemm_w8a8_tuned(x, w, sx, sw)
        for i in range(3):
            x.random_(-128, 128)
            if i == 1:
                sx.zero_()
            if i == 2:
                sx.uniform_()
                x.fill_(-128)
            graph.replay()
            cols = torch.arange(0, n, 64, device="cuda")
            dot = (x[:, None].long() * w[cols].long()).sum(-1)
            expected = (dot.float() * (sx * sw[cols].T)).bfloat16()
            assert torch.equal(y[:, cols].view(torch.int16), expected.view(torch.int16))
        with pytest.raises(RuntimeError):
            op.gemm_w8a8_ffn(x, w, sx, sw)
