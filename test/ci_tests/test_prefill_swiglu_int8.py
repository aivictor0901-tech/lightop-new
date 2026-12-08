"""Check automatic and explicit wave64 SwiGLU against the generic EP path."""

import pytest
import torch


@pytest.mark.parametrize(
    'capacity, live, automatic',
    [(33, 29, False), (257, 253, False), (257, 0, False), (8192, 8187, True)],
)
def test_prefill_swiglu_int8_d2304(capacity, live, automatic, monkeypatch):
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip('requires an HCU device')
    if not torch.cuda.get_device_properties(0).gcnArchName.startswith('gfx936'):
        pytest.skip('gfx936 specialization')
    from lightop.activation import _prefill_swiglu, fuse_silu_mul_clamp_quant_ep

    torch.manual_seed(167)
    gate = torch.randn(1, capacity, 4608, dtype=torch.bfloat16, device='cuda') * 4
    mask = torch.tensor([live], dtype=torch.int32, device='cuda')
    gate[:, 0] = 0
    expect_m = 8192 if automatic else -1
    expected, expected_scale = fuse_silu_mul_clamp_quant_ep(gate, 7.0, mask, expect_m)
    quant = torch.full((1, capacity, 2304), -123, dtype=torch.int8, device='cuda')
    scale = torch.full((1, capacity, 1), -3, dtype=torch.float32, device='cuda')
    launches = []
    launch = _prefill_swiglu.launch

    def record_launch(*args):
        launches.append(1)
        launch(*args)

    monkeypatch.setattr(_prefill_swiglu, 'launch', record_launch)
    options = {} if automatic else {'prefill_fast': True}
    actual, actual_scale = fuse_silu_mul_clamp_quant_ep(
        gate, 7.0, mask, expect_m, output=quant, scales=scale, **options,
    )
    assert launches == [1]
    assert actual is quant and actual_scale is scale
    assert torch.equal(actual[:, :live], expected[:, :live])
    assert torch.equal(actual_scale[:, :live], expected_scale[:, :live])
    assert (actual[:, live:] == -123).all()
    assert (actual_scale[:, live:] == -3).all()


def test_prefill_swiglu_opt_in_preserves_other_widths():
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip('requires an HCU device')
    from lightop.activation import fuse_silu_mul_clamp_quant_ep

    gate = torch.ones(1, 7, 1024, dtype=torch.bfloat16, device='cuda')
    mask = torch.tensor([7], dtype=torch.int32, device='cuda')
    expected = fuse_silu_mul_clamp_quant_ep(gate, 7.0, mask)
    actual = fuse_silu_mul_clamp_quant_ep(gate, 7.0, mask, prefill_fast=True)
    assert all(torch.equal(a, b) for a, b in zip(actual, expected))
