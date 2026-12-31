# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""XT Mega iHC. The reference, packing and MXFP8 boundary tests also run on CPU."""

from pathlib import Path
import runpy

import pytest
import torch


D = 7168
OUTPUTS = (
    ("updated", 4 * D, torch.bfloat16, 5e-5),
    ("y", D, torch.bfloat16, 5e-5),
    ("gate", 4, torch.float32, 5e-5),
    ("q", D, torch.float8_e4m3fn, 2e-4),
    ("s", D // 32, torch.uint8, 5e-5),
)


def quantize(y):
    """DeepGEMM per_token_cast_to_fp8, gran_k=32, unpacked UE8M0 codes."""
    blocks = y.float().unflatten(-1, (y.size(-1) // 32, 32))
    peak = blocks.abs().amax(-1).clamp_min(1e-4)
    fraction, exp = torch.frexp(peak / 448)
    exponent = (exp - (fraction == 0.5).int()).clamp(-126, 127)
    q = (blocks * (-exponent.float()).exp2().unsqueeze(-1)).to(torch.float8_e4m3fn)
    return q.flatten(1), (exponent + 127).to(torch.uint8)


@torch.no_grad()
def reference(x, residual, post, weight, scale, base, rms_weight, *,
              shared=None, alpha=1., soft_clamp=False, rms_eps=1e-6,
              hc_eps=1e-6, post_mult=2., norm_eps=1e-6):
    """Independent XT computation with the original checkpoint weights."""
    assert weight.shape == (24, 4 * D) and weight.dtype == torch.float32
    if shared is not None:
        x = (shared.float() + alpha * x.float()).bfloat16()
    streams = residual.unflatten(1, (4, D)).float() + x.float()[:, None] * post[..., None]
    streams = streams.bfloat16()
    if soft_clamp:
        streams = (50000 * torch.tanh(streams.float() / 50000)).bfloat16()
    updated = streams.flatten(1)
    r = updated.float()
    old = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.autocast(device_type=x.device.type, enabled=False):
            logits = r @ weight[:8].T
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old
    logits *= torch.rsqrt(r.square().mean(-1, keepdim=True) + rms_eps)
    pre, gate = (logits * scale[:2].repeat_interleave(4) + base[:8]).sigmoid().chunk(2, dim=1)
    hidden = (streams.float() * (pre + hc_eps).unsqueeze(-1)).sum(1).bfloat16().float()
    inv = torch.rsqrt(hidden.square().mean(-1, keepdim=True) + norm_eps)
    y = (hidden * inv * rms_weight.float()).bfloat16()
    return updated, y, gate * post_mult, *quantize(y)


def calc_diff(a, b):
    # DeepGEMM 09e7d8e7. Accumulate global sums in FP64, limiting temporary
    # storage for the 4096 x 28672 Prefill residual. Compare FP8 numerically.
    dot = a.new_zeros((), dtype=torch.float64)
    energy = torch.zeros_like(dot)
    for x, y in zip(a.flatten().split(1 << 22), b.flatten().split(1 << 22)):
        x, y = x.double(), y.double()
        dot += (x * y).sum()
        energy += (x.square() + y.square()).sum()
    return 0. if energy.item() == 0. else (1 - 2 * dot / energy).item()


def check_outputs(actual, expected, *, exact=False):
    """Use whole-tensor calc_diff against the reference, bytes for determinism."""
    assert len(actual) == len(expected) == len(OUTPUTS)
    rows = expected[0].size(0)
    for (name, width, dtype, limit), out, ref in zip(OUTPUTS, actual, expected):
        assert out.shape == ref.shape == (rows, width), name
        assert out.dtype == ref.dtype == dtype, name
        assert out.device == ref.device and out.is_contiguous(), name
        if exact:
            assert torch.equal(out.view(torch.uint8), ref.view(torch.uint8)), name
        else:
            diff = calc_diff(out, ref)
            if not diff < limit:
                detail = encoding_diagnostic(actual) if name in ("q", "s") else ""
                pytest.fail(f"{name}: {diff=} must be < {limit}{detail}")


def encoding_diagnostic(outputs):
    """Requantize the kernel's own y only to diagnose a failed q/s diff."""
    _, y, _, q, s = outputs
    expected_q, expected_s = quantize(y)
    q_errors = (q.view(torch.uint8) != expected_q.view(torch.uint8)).sum().item()
    s_errors = (s != expected_s).sum().item()
    return f" (byte mismatches vs requantized y: q={q_errors}, s={s_errors})"


def duplicate_rows(rows):
    # Match row zero across both 16-row decode and 32-row prefill tiles.
    return sorted(i for i in {15, 16, 31, 32, rows - 1} if 0 < i < rows)


def check_duplicates(outputs):
    for i in duplicate_rows(outputs[0].size(0)):
        check_outputs([t[i:i + 1] for t in outputs], [t[:1] for t in outputs], exact=True)


def inputs(rows, cross_layer, device):
    generator = torch.Generator(device=device).manual_seed(513 + rows)

    def rand(*shape, dtype=torch.float32):
        return torch.randn(shape, dtype=dtype, generator=generator, device=device)

    x = rand(rows, D, dtype=torch.bfloat16)
    residual = rand(rows, 4 * D, dtype=torch.bfloat16)
    post = 2 * rand(rows, 4).sigmoid()
    shared = rand(rows, D, dtype=torch.bfloat16) if cross_layer else None
    for i in duplicate_rows(rows):
        for t in (x, residual, post, shared):
            if t is not None:
                t[i].copy_(t[0])
    args = [x, residual, post, rand(24, 4 * D) / (4 * D)**0.5, rand(3), rand(24),
            (1 + 0.1 * rand(D)).bfloat16()]
    return args, dict(shared=shared, alpha=1.25, soft_clamp=cross_layer,
                      rms_eps=2e-5, hc_eps=3e-4, post_mult=1.5, norm_eps=7e-6)


def test_reference_cpu():
    args, opts = inputs(2, True, "cpu")
    outputs = reference(*args, **opts)
    check_outputs(outputs, outputs)
    # Only eight gate projection rows and the first two scale parameters
    # contribute in XT, even though the checkpoint has a full 24-row tensor.
    args[3][8:] = torch.nan
    args[4][2] = torch.nan
    args[5][8:] = torch.nan
    check_outputs(reference(*args, **opts), outputs, exact=True)
    q = outputs[3]
    assert calc_diff(q, -q.float()) == pytest.approx(2.)
    assert calc_diff(torch.zeros(2), torch.zeros(2)) == 0.


def test_prepare_weight_cpu():
    # The package __init__ imports the compiled extension, which is not
    # available on a CPU-only host. The public packer itself is pure PyTorch.
    path = Path(__file__).resolve().parents[2] / "python/lightop/nn/norm/mega_ihc.py"
    prepare = runpy.run_path(str(path))["prepare_mega_ihc_weight"]
    args, _ = inputs(1, False, "cpu")
    w = args[3]
    packed = prepare(w)
    assert packed.shape == (D, 16, 4) and packed.dtype == torch.bfloat16
    assert packed.is_contiguous()
    hi, lo = packed.transpose(0, 1).flatten(1).chunk(2)
    assert torch.equal(hi, w[:8].bfloat16())
    assert torch.equal(lo, (w[:8] - hi.float()).bfloat16())
    assert torch.equal(packed, prepare(w, projection="bf16x2"))

    with pytest.raises(ValueError):
        prepare(w, projection="mixed")
    for invalid in (w.bfloat16(), w[:8], w.T.contiguous().T):
        with pytest.raises(ValueError):
            prepare(invalid)


def test_mxfp8_boundaries_cpu():
    # Adjacent blocks straddle the E4M3 maximum and powers of two.
    peaks = torch.tensor([0., 448., 450., -224., 225., 1., -448., 1e-5], dtype=torch.bfloat16)
    x = peaks.repeat_interleave(32).reshape(1, -1)
    q, s = quantize(x)
    assert s.tolist() == [[105, 127, 128, 126, 127, 119, 127, 105]]
    assert q.float()[0, :224:32].tolist() == [0., 448., 224., -448., 224., 256., -448.]


@pytest.fixture(scope="module")
def operators():
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires HIP")
    from lightop.nn.norm import mega_ihc, prepare_mega_ihc_weight
    return mega_ihc, prepare_mega_ihc_weight


@pytest.mark.parametrize("rows", [96, 384, 4096])
@pytest.mark.parametrize("cross_layer", [False, True], ids=["intra", "cross"])
def test_mega_ihc(operators, rows, cross_layer):
    op, prepare = operators
    args, opts = inputs(rows, cross_layer, "cuda")
    expected = reference(*args, **opts)
    for packed in (False, True):
        if packed:
            args[3] = prepare(args[3])
        out = op(*args, **opts)
        check_outputs(out, expected)
        check_duplicates(out)
        for _ in range(30):
            check_outputs(op(*args, **opts), out, exact=True)


@pytest.mark.parametrize("rows", [0, 1, *range(6, 96, 6), 31, 33, 97, 4095, 4097])
def test_decode_and_prefill_tails(operators, rows):
    op, prepare = operators
    args, opts = inputs(rows, rows >= 4095, "cuda")
    expected = reference(*args, **opts)
    args[3] = prepare(args[3])
    out = op(*args, **opts)
    check_outputs(out, expected)
    check_duplicates(out)


def test_mxfp8_block_order(operators):
    # Normalize constant streams so y rounds to rms_weight. Each block has
    # one outlier, alternating its lane to cover the entire subgroup.
    op, _ = operators
    args, _ = inputs(96, False, "cuda")
    x, r, post, weight, scale, base, rms = args
    r.fill_(1)
    for t in (x, post, weight, scale, base):
        t.zero_()
    blocks = rms.zero_().view(-1, 32)
    i = torch.arange(blocks.size(0), device=rms.device)
    blocks[i, i % 32] = rms.new_tensor([448, 450, -224, 225, 1, 0, 1e-5])[i % 7]
    outputs = op(*args)
    check_outputs(outputs, reference(*args))


@pytest.mark.parametrize("rows", [96, 384, 4096])
def test_gate_projection_cancellation(operators, rows):
    # Force cancellation across streams and compare to the original FP32 weight.
    op, prepare = operators
    args, _ = inputs(rows, False, "cuda")
    _, residual, post, weight, scale, base, _ = args
    post.zero_()
    residual.zero_()
    residual[:, 0] = residual[:, 2 * D + 32] = 1
    residual[:, D + 1] = residual[:, 4 * D - 1] = -1
    weight.fill_(1)
    weight[:8, 0] += torch.arange(1, 9, device=weight.device) * 2.**-10 + 2.**-13
    scale.fill_(1)
    base.zero_()
    expected = reference(*args)
    args[3] = prepare(weight)
    check_outputs(op(*args), expected)
    if rows == 96:
        # Original low-limb regression: every high part is exactly one.
        weight[:8, 0] = 1 + torch.arange(1, 9, device=weight.device) * 2.**-12
        args[3] = weight
        expected = reference(*args)
        args[3] = prepare(weight)
        check_outputs(op(*args), expected)


@pytest.mark.parametrize("rows", [96, 384])
def test_packed_decode_clamp_edges(operators, rows):
    # Exercise every four-element fragment in the eight-step clamp rotation,
    # on both sides of the BF16 fast-path cutoff and with either sign.
    op, prepare = operators
    args, opts = inputs(rows, True, "cuda")
    x, residual = args[:2]
    features = 16 * 128
    x[:, :features].zero_()
    opts["shared"][:, :features].zero_()
    values = x.new_tensor([2040., 2048., 2064., 4096., 16384., 32768., 50176., 131072.])
    streams = residual.unflatten(1, (4, D))[:, :, :features]
    streams.zero_()
    for tile in range(16):
        stream, half = divmod(tile % 8, 2)
        start = tile * 128 + half * 4
        streams[:, stream, start:start + 128:8] = (values if tile < 8 else -values).repeat(2)
    expected = reference(*args, **opts)
    # The projection must accept packed weights with only B4 alignment.
    packed = prepare(args[3])
    buf = packed.new_empty(packed.numel() + 4)
    args[3] = buf[4:].view_as(packed).copy_(packed)
    assert args[3].data_ptr() % 16 == 8
    out = op(*args, **opts)
    check_outputs(out, expected)
    check_duplicates(out)


@pytest.mark.parametrize("rows", [96, 384])
def test_packed_decode_split_cancellation(operators, rows):
    # Splits 0, 1, 32 and 55 cancel in the high limb. Only the low limb of
    # the first weight contributes to the eight distinct gate values.
    op, prepare = operators
    args, opts = inputs(rows, True, "cuda")
    _, residual, post, weight, scale, base, _ = args
    post.zero_()
    residual.zero_()
    residual[:, 0] = residual[:, 2 * D + 32 * 128 + 32] = 1
    residual[:, D + 128 + 1] = residual[:, 4 * D - 1] = -1
    weight.fill_(1.)
    weight[:8, 0] += torch.arange(1, 9, device=weight.device) * 2.**-12
    scale.fill_(1.)
    base.zero_()
    expected = reference(*args, **opts)
    args[3] = prepare(weight)
    out = op(*args, **opts)
    check_outputs(out, expected)
    check_duplicates(out)


@pytest.mark.parametrize("shared", [False, True])
def test_soft_clamp(operators, shared):
    op, _ = operators
    args, opts = inputs(6, shared, "cuda")
    opts["soft_clamp"] = True
    args[1].mul_(50000)
    check_outputs(op(*args, **opts), reference(*args, **opts))


@pytest.mark.parametrize("rows", [96, 384, 4096])
@pytest.mark.parametrize("cross_layer", [False, True], ids=["intra", "cross"])
def test_prepared_graph_replay(operators, rows, cross_layer):
    op, prepare = operators
    args, opts = inputs(rows, cross_layer, "cuda")
    args[3] = prepare(args[3])
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        expected = op(*args, **opts)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = op(*args, **opts)
    for _ in range(2):
        for output in captured:
            output.view(torch.uint8).fill_(255)
        graph.replay()
        check_outputs(captured, expected, exact=True)


def test_mega_ihc_validation(operators):
    op, prepare = operators
    args, opts = inputs(96, True, "cuda")
    errors = (TypeError, ValueError, RuntimeError)
    with pytest.raises(errors):
        op(*args, **dict(opts, shared=opts["shared"][:-1]))
    with pytest.raises(errors):
        op(*args[:2], args[2].bfloat16(), *args[3:], **opts)
    with pytest.raises(errors):
        op(*args[:3], args[3][:8], *args[4:], **opts)
    with pytest.raises(errors):
        op(*args, **dict(opts, norm_eps=0.0))
    with pytest.raises(errors):
        op(*args, **dict(opts, shared=opts["shared"].float()))
    with pytest.raises(errors):
        op(*args, projection="mixed", **opts)
    packed = prepare(args[3])
    with pytest.raises(errors):
        op(*args[:3], packed.transpose(0, 1).contiguous(), *args[4:], **opts)


@pytest.mark.parametrize("rows", [96, 384])
def test_eight_byte_offset(operators, rows):
    op, prepare = operators
    args, opts = inputs(rows, True, "cuda")
    expected = reference(*args, **opts)
    args[3] = prepare(args[3])
    buf = args[0].new_empty(args[0].numel() + 4)
    args[0] = buf[4:].view_as(args[0]).copy_(args[0])
    assert args[0].data_ptr() % 16 == 8
    check_outputs(op(*args, **opts), expected)


def _offset_bf16(t):
    buf = t.new_empty(t.numel() + 4)
    shifted = buf[4:].view_as(t).copy_(t)
    assert shifted.data_ptr() % 16 == 8
    return shifted


@pytest.mark.parametrize("rows,shared,clamp", [
    (6, True, True), (17, True, True), (90, True, True),
    (96, False, True), (96, True, False),
    (384, False, True), (384, True, False),
])
def test_packed_decode_modes(operators, rows, shared, clamp):
    op, prepare = operators
    args, opts = inputs(rows, shared, "cuda")
    opts["soft_clamp"] = clamp
    # Fix a few columns at the cutoff and beyond. Keep the rest random.
    args[0][:, :4].zero_()
    if shared:
        opts["shared"][:, :4].zero_()
    args[1][:, :4] = args[1].new_tensor([2048., -2064., 32768., -32768.])
    expected = reference(*args, **opts)
    args[3] = prepare(args[3])
    out = op(*args, **opts)
    check_outputs(out, expected)
    check_duplicates(out)


@pytest.mark.parametrize("rows", [96, 384])
@pytest.mark.parametrize("shared,offset", [
    (False, "x"), (False, "residual"), (True, "residual"), (True, "shared"),
])
def test_decode_input_alignment(operators, rows, shared, offset):
    op, prepare = operators
    args, opts = inputs(rows, shared, "cuda")
    expected = reference(*args, **opts)
    args[3] = prepare(args[3])
    if offset == "shared":
        opts["shared"] = _offset_bf16(opts["shared"])
    else:
        i = 0 if offset == "x" else 1
        args[i] = _offset_bf16(args[i])
    out = op(*args, **opts)
    check_outputs(out, expected)
    check_duplicates(out)


@pytest.mark.parametrize("rows,shared", [(18, True), (96, False), (384, False)])
def test_decode_low_limb_at_split_boundary(operators, rows, shared):
    op, prepare = operators
    args, opts = inputs(rows, shared, "cuda")
    _, residual, post, weight, scale, base, _ = args
    # Opposite terms in splits 31 and 32 cancel exactly in the high limb.
    a, b = 32 * 128 - 1, D + 32 * 128
    post.zero_()
    residual.zero_()
    residual[:, a], residual[:, b] = 1., -1.
    weight[:8, a] = 1. + torch.arange(1, 9, device=weight.device) * 2.**-12
    weight[:8, b] = 1.
    scale.fill_(1.)
    base.zero_()
    expected = reference(*args, **opts)
    args[3] = _offset_bf16(prepare(weight))
    out = op(*args, **opts)
    check_outputs(out, expected)
    check_duplicates(out)


@pytest.mark.parametrize("rows,shared", [(96, False), (384, True)], ids=["post", "shared"])
def test_decode_fp32_product_rounding(operators, rows, shared):
    # FP32 rounds 3 * float32(1/3) to 1. A fused multiply-add with -1
    # would leave 2**-25, which remains nonzero after conversion to BF16.
    op, prepare = operators
    args, opts = inputs(rows, shared, "cuda")
    x, residual, post = args[:3]
    x.fill_(3.)
    if shared:
        opts["alpha"] = 1. / 3.
        opts["shared"].fill_(-1.)
        post.fill_(1.)
        residual.zero_()
    else:
        post.fill_(1. / 3.)
        residual.fill_(-1.)
    expected = reference(*args, **opts)
    assert expected[0].count_nonzero().item() == 0
    args[3] = prepare(args[3])
    check_outputs(op(*args, **opts), expected)


@pytest.mark.parametrize("rows,shared", [(90, True), (96, False), (384, True)])
def test_decode_pre_cancellation(operators, rows, shared):
    # Each product rounds to exactly -2 or +2. A fused second multiply-add
    # leaves 2**-24, which is amplified by the following RMS normalization.
    op, prepare = operators
    args, opts = inputs(rows, shared, "cuda")
    _, residual, post, weight, _, base, rms = args
    opts["hc_eps"] = 1. / 6.
    post.zero_()
    weight.zero_()
    base.zero_()
    rms.fill_(1.)
    streams = residual.zero_().unflatten(1, (4, D))
    streams[:, 0].fill_(-3.)
    streams[:, 1].fill_(3.)
    expected = reference(*args, **opts)
    assert expected[1].count_nonzero().item() == 0
    args[3] = prepare(weight)
    out = op(*args, **opts)
    check_outputs(out, expected)
    check_duplicates(out)
