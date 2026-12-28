# SPDX-License-Identifier: Apache-2.0
"""Six-row MXFP4 paged MQA with independent visible lengths and shared pages."""

import pytest
import torch

from lightop.attention import paged_mqa_logits, paged_mqa_logits_fp4


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.version.hip, reason="requires a HIP device"
)


def _operand(shape, rng):
    # Keep the reference in logical channel order, independent of byte packing.
    lut = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
    codes = torch.randint(16, (*shape, 128), generator=rng, dtype=torch.uint8)
    scales = torch.randint(126, 129, (*shape, 4), generator=rng, dtype=torch.uint8)
    decoded = torch.cat((lut, -lut))[codes.long()]
    decoded *= torch.exp2(scales.float() - 127).repeat_interleave(32, dim=-1)
    payload = codes[..., ::2] | (codes[..., 1::2] << 4)
    return payload, scales, decoded


@pytest.mark.parametrize("batch,width", [(8, 257), (16, 320), (2, 4097)])
def test_verify_mxfp4(batch, width):
    rng = torch.Generator().manual_seed(946)
    rows, pages = batch * 6, 7
    q, sf, q_ref = _operand((batch, 6, 64), rng)
    k, ks, k_ref = _operand((pages, 64), rng)
    # One page holds 4096 payload bytes followed by 256 scale bytes.
    pool = torch.cat((k.flatten(1), ks.flatten(1)), 1).view(pages, 64, 1, 68)
    weights = torch.randint(-2, 3, (rows, 64), generator=rng).bfloat16() * .5
    lengths = torch.tensor([0, 1, 63, 64, 65, width], dtype=torch.int32).repeat(batch)
    blocks = (width + 63) // 64
    table = torch.arange(batch * blocks, dtype=torch.int32).view(batch, blocks) % pages
    # For the long case keep request 0 fully valid on graph replay. The
    # second request mixes valid wave groups with invalid page mappings.
    if width <= 320:
        table[::2, 1] = -1
        table[1::2, 2] = pages
    else:
        table[1, 1] = -1
        table[1, 2] = pages

    # Score the small physical pool once on CPU, then gather logical positions.
    dots = q_ref.view(rows, 64, 128) @ k_ref.flatten(0, 1).T
    scores = (dots.relu() * weights.float().unsqueeze(-1)).sum(1).bfloat16()

    def reference():
        t = torch.arange(width)
        ids = table.long().repeat_interleave(6, dim=0)[:, t // 64]
        slots = ids.clamp(0, pages - 1) * 64 + t % 64
        result = scores.gather(1, slots).masked_fill((ids < 0) | (ids >= pages), 0)
        return result.masked_fill(t >= lengths[:, None], -torch.inf)

    q = q.view(torch.int8).cuda()
    sf = sf.view(torch.int16).cuda()
    args = [x.cuda() for x in (pool, weights, lengths, table)]
    out = torch.full((rows, width), 123., dtype=torch.bfloat16, device="cuda")
    actual = paged_mqa_logits_fp4(q, sf, *args, max_context_len=width, out=out)
    assert actual.data_ptr() == out.data_ptr()
    torch.testing.assert_close(actual.cpu(), reference(), atol=0, rtol=0)

    # The same four UE8M0 bytes can also be passed as one int32 per head.
    sf32 = sf.view(torch.int32).squeeze(-1)

    def launch():
        return paged_mqa_logits((q, sf32), *args, None, width, clean_logits=True)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        torch.testing.assert_close(launch().cpu(), reference(), atol=0, rtol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = launch()
    for end in (width, 0, 65):
        lengths.fill_(end)
        lengths[-1] = width
        table.copy_(table.roll(1, dims=1))
        args[2].copy_(lengths)
        args[3].copy_(table)
        graph.replay()
        torch.testing.assert_close(captured.cpu(), reference(), atol=0, rtol=0)


def test_verify_mxfp4_paired_weights_and_lane_order():
    # Each row selects a different head. Distinct scales and per-lane codes
    # exercise the BF16 weight mapping and both halves of every K transpose.
    width = 4096 + 64
    pages = width // 64
    rng = torch.Generator().manual_seed(704)
    q, sf, q_ref = _operand((1, 6, 64), rng)
    k, ks, k_ref = _operand((pages, 64), rng)
    pool = torch.zeros((pages, 4352 + 16), dtype=torch.uint8)
    pool[:, :4096] = k.flatten(1)
    pool[:, 4096:4352] = ks.flatten(1)
    heads = torch.tensor([0, 63, 17, 46, 35, 12])
    coeff = torch.tensor([1.25, -2.5, 0.125, 3.0, -0.75, 1.5], dtype=torch.bfloat16)
    w = torch.zeros((6, 64), dtype=torch.bfloat16)
    w[torch.arange(6), heads] = coeff
    table = torch.randperm(pages, generator=rng, dtype=torch.int32)[None, :]
    lens = torch.tensor([4096, 4096, 4096, width, 0, 0], dtype=torch.int32)
    selected = q_ref[0, torch.arange(6), heads]
    dots = selected @ k_ref[table[0].long()].reshape(width, 128).T
    expected = (dots.relu() * coeff.float()[:, None]).bfloat16()
    expected.masked_fill_(torch.arange(width) >= lens[:, None], -torch.inf)

    args = [x.cuda() for x in (q.view(torch.int8), sf.view(torch.int16), pool, w, lens, table)]
    args[2] = args[2][:, :4352]
    out = torch.full((6, width + 8), 17., device="cuda", dtype=torch.bfloat16)
    for _ in range(3):
        y = paged_mqa_logits_fp4(*args, max_context_len=width, out=out[:, :width])
        torch.testing.assert_close(y.cpu(), expected, rtol=0, atol=0)
        assert (out[:, width:] == 17).all()


def test_verify_mxfp4_packed_relu_bounds():
    # Full waves of 64 pages. A single active head makes the reference exact.
    width = 4096
    q = torch.full((1, 6, 64, 64), 0x77, device="cuda", dtype=torch.int8)
    sf = torch.full((1, 6, 64, 4), 136, dtype=torch.uint8, device="cuda")
    page = torch.full((1, 4352), 0x77, dtype=torch.uint8, device="cuda")
    page[:, 4096:] = 136
    table = torch.zeros((1, width // 64), dtype=torch.int32, device="cuda")
    lens = torch.full((6,), width, dtype=torch.int32, device="cuda")
    w = torch.zeros((6, 64), device="cuda", dtype=torch.bfloat16)
    w[:, 0] = -0.5

    def check(expected):
        y = paged_mqa_logits_fp4(q, sf.view(torch.int16), page, w, lens, table)
        ref = torch.full((6, width), expected, dtype=torch.bfloat16)
        torch.testing.assert_close(y.cpu(), ref, atol=0, rtol=0)

    check(-0.5 * 128 * 36 * 2**18)
    # Just outside the clamp guard, a saturated product would lose precision.
    sf.fill_(137)
    page[:, 4096:] = 137
    check(-0.5 * 128 * 36 * 2**20)
    sf.fill_(136)
    page[:, 4096:] = 138
    check(-0.5 * 128 * 36 * 2**20)
    # A single nonzero pair at the smallest allowed exponent.
    q.zero_()
    q[..., 0] = 1
    sf.fill_(81)
    page[:, :4096] = 0x11
    page[:, 4096:] = 81
    check(-0.5 * 2.**-94)
    w[:, 0] = 2.**96
    check(4.)


def test_verify_mxfp4_scale_edges():
    # All nibbles encode +1. One page uses an exceptional scale pair with
    # reciprocal powers of two. The other pages exercise ordinary exponents.
    q = torch.full((1, 6, 64, 64), 0x22, device="cuda", dtype=torch.int8)
    sf = torch.full((1, 6, 64, 4), 127, dtype=torch.uint8)
    sf[0, 0, 0, 0] = 190
    page = torch.full((2, 4352), 0x22, dtype=torch.uint8)
    page[:, 4096:] = 127
    page[0, 4096::4] = 64
    table = torch.tensor([[0, 1]], dtype=torch.int32, device="cuda")
    lens = torch.full((6,), 128, device="cuda", dtype=torch.int32)
    w = torch.zeros((6, 64), device="cuda", dtype=torch.bfloat16)
    w[:, 0] = 1
    out = paged_mqa_logits_fp4(q, sf.view(torch.int16).cuda(), page.cuda(), w, lens, table)
    ref = torch.full((6, 128), 128., dtype=torch.bfloat16)
    ref[0, 64:] = 32. * 2**63
    ref[1:, :64] = 96.
    torch.testing.assert_close(out.cpu(), ref, atol=0, rtol=0)


def test_verify_mxfp4_guards():
    q = torch.empty((1, 6, 64, 64), dtype=torch.int8, device="cuda")
    sf = torch.empty((1, 6, 64, 2), dtype=torch.int16, device="cuda")
    cache = torch.empty((1, 64, 1, 68), dtype=torch.uint8, device="cuda")
    w = torch.empty((6, 64), dtype=torch.bfloat16, device="cuda")
    lens = torch.zeros(6, dtype=torch.int32, device="cuda")
    table = torch.zeros((1, 1), dtype=torch.int32, device="cuda")
    with pytest.raises(RuntimeError, match="q_sf"):
        paged_mqa_logits_fp4(q, sf[..., :1], cache, w, lens, table)
    with pytest.raises(RuntimeError, match="lengths"):
        paged_mqa_logits_fp4(q, sf, cache, w, lens[:1], table)
    with pytest.raises(RuntimeError, match="table"):
        paged_mqa_logits_fp4(q, sf, cache, w, lens, table, max_context_len=65)
    with pytest.raises(RuntimeError, match="BF16"):
        paged_mqa_logits_fp4(q, sf, cache, w.float(), lens, table)
    with pytest.raises(RuntimeError):
        paged_mqa_logits_fp4(q, sf, cache, w, lens, table, out=w)


def test_verify_mxfp4_packed_bf16_ties():
    # Each active head contributes exactly one QK product. Test both
    # directions of nearest-even rounding and both halves of the output pair.
    n = 4096
    q = torch.zeros(1, 6, 64, 64, dtype=torch.int8)
    q[0, :, (0, 8), 0] = 2
    sf = torch.full((1, 6, 64, 4), 127, dtype=torch.uint8)
    sf[0, 4].fill_(120)
    sf[0, 5].fill_(119)
    k = torch.zeros(64, 4352, dtype=torch.uint8)
    k[:, :4096:64] = 2
    k[:, 4096:] = 127
    w = torch.zeros(6, 64, dtype=torch.bfloat16)
    w[:, 0] = torch.tensor([1., 1., -1., -1., 2. ** -126, 2. ** -126])
    w[:, 8] = torch.tensor([1 / 256., 3 / 256., -1 / 256., -3 / 256., 0., 0.])
    lengths = torch.full((6,), n, dtype=torch.int32)
    table = torch.arange(64, dtype=torch.int32).view(1, -1)
    args = [x.cuda() for x in (q, sf.view(torch.int16), k, w, lengths, table)]
    out = paged_mqa_logits_fp4(*args, max_context_len=n).cpu().view(torch.int16)
    expected = torch.tensor([0x3f80, 0x3f82, -16512, -16510, 1, 0], dtype=torch.int16)
    torch.testing.assert_close(out, expected[:, None].expand_as(out), rtol=0, atol=0)


def test_verify_mxfp4_cache_layout_and_fallback():
    # Reuse physical pages in both the dense and exceptional paths. Change
    # the payload between launches to catch stale data in either layout.
    rng = torch.Generator().manual_seed(7021)
    n = 8192
    q, sf, _ = _operand((1, 6, 64), rng)
    k, ks, _ = _operand((9, 64), rng)
    pool = torch.cat([k.flatten(1), ks.flatten(1)], dim=1).cuda()
    q = q.view(torch.int8).cuda()
    sf = sf.view(torch.int16).cuda()
    weights = torch.randn((6, 64), generator=rng).bfloat16().cuda()
    lengths = torch.tensor([n, n, n - 1, n - 63, n, n], dtype=torch.int32, device="cuda")
    table = (torch.arange(n // 64, dtype=torch.int32) % 8).view(1, -1).cuda()
    table[0, -1] = 8
    pool[8, 4096] = 60
    padded = torch.empty((9, 4352 + 16), dtype=torch.uint8, device="cuda")[:, :4352]
    assert pool.data_ptr() % 256 == q.data_ptr() % 256 == 0

    def run(cache):
        return paged_mqa_logits_fp4(q, sf, cache, weights, lengths, table, max_context_len=n)

    for toggle in (0, 85):
        pool[:, :4096].bitwise_xor_(toggle)
        padded.copy_(pool)
        reference = run(padded)
        actual = run(pool)
        torch.testing.assert_close(actual, reference, atol=0, rtol=0)


def test_verify_mxfp4_weight_signs():
    # All 256 sign combinations for the eight FP32 chain starts.
    # QK = 128 for every head. Integer weights keep the sum exact.
    b, width = 43, 4096
    rows = 6 * b
    q = torch.full((b, 6, 64, 64), 0x22, dtype=torch.int8, device="cuda")
    sf = torch.full((b, 6, 64, 4), 127, dtype=torch.uint8, device="cuda")
    k = torch.full((1, 4352), 0x22, dtype=torch.uint8, device="cuda")
    k[:, 4096:] = 127
    lens = torch.full((rows,), width, dtype=torch.int32, device="cuda")
    table = torch.zeros((b, width // 64), dtype=torch.int32, device="cuda")
    bits = (torch.arange(rows)[:, None] >> torch.arange(8)) & 1
    w = torch.arange(1, 65).float().repeat(rows, 1)
    w[:, :8] *= 1 - 2 * bits
    w[:, 8:16] *= 2 * bits - 1
    w[::2, 16:] = 0
    w[256, 8:] = -0.0
    w[256, 4:8] = -w[256, :4]
    w[257] = -0.0
    expected = (128 * w.sum(1)).bfloat16()
    actual = paged_mqa_logits_fp4(q, sf.view(torch.int16), k, w.bfloat16().cuda(), lens, table)
    assert torch.equal(actual.cpu().view(torch.int16), expected[:, None].expand(rows, width).view(torch.int16))


@pytest.mark.parametrize("width", [4096, 257])
def test_verify_mxfp4_scale_groups(width):
    # Distinct scale patterns for all four head groups, both query slots
    # and both K64 passes. Check a complete block and the partial-page path.
    rows = 6
    q = torch.full((1, rows, 64, 64), 0x22, dtype=torch.int8, device="cuda")
    head = torch.arange(64)
    group = torch.arange(4)
    token = torch.arange(64)
    qs = (123 + (head[None, :, None] // 16 + group + torch.arange(rows)[:, None, None]) % 6).byte()
    ks = (124 + (token[:, None] // 16 + 2 * group + token[:, None] % 3) % 5).byte()
    page = torch.full((1, 4352), 0x22, dtype=torch.uint8)
    page[:, 4096:] = ks.flatten()
    weights = torch.zeros((rows, 64), dtype=torch.bfloat16)
    active = torch.tensor([0, 17, 34, 51, 15, 63])
    weights[torch.arange(rows), active] = 1
    lens = torch.full((rows,), width, dtype=torch.int32, device="cuda")
    table = torch.zeros((1, (width + 63) // 64), dtype=torch.int32, device="cuda")
    actual = paged_mqa_logits_fp4(q, qs.view(torch.int16).unsqueeze(0).cuda(),
                                  page.cuda(), weights.cuda(), lens, table, max_context_len=width)
    exps = qs[torch.arange(rows), active].float()[:, None, :] + ks.float()[None, :, :] - 254
    expected = (32 * torch.exp2(exps).sum(-1))[:, torch.arange(width) % 64]
    torch.testing.assert_close(actual.cpu(), expected.bfloat16(), atol=0, rtol=0)


@pytest.mark.parametrize("padding", [0, 16])
def test_verify_mxfp4_scale_edges_and_strided_output(padding):
    # Exercise both sides of the short scale check and the original fallback.
    # A single nonzero head makes the reference independent of reduction order.
    width, pages, rows = 8192, 128, 6
    q = torch.full((1, rows, 64, 64), 0x22, dtype=torch.int8, device="cuda")
    sf = torch.full((1, rows, 64, 4), 127, dtype=torch.uint8, device="cuda")
    table = torch.arange(pages - 1, -1, -1, dtype=torch.int32).view(1, -1)
    lengths = torch.full((rows,), width, dtype=torch.int32, device="cuda")
    weights = torch.zeros((rows, 64), dtype=torch.bfloat16)
    factors = torch.tensor([1., -2., 0.5, -1., 2., -0.5])
    weights[torch.arange(rows), torch.tensor([0, 7, 15, 16, 33, 63])] = factors.bfloat16()
    pool = torch.full((pages, 4352 + padding), 0x22, dtype=torch.uint8)
    exps = torch.full((pages, 64, 4), 127, dtype=torch.uint8)
    for i, exponent in enumerate((103, 134, 135, 136, 102, 137)):
        exps[i * 16 + 3, 7:11, :] = exponent
        for pos in range(4):
            exps[i * 16 + 7, 60 + pos, pos] = exponent
    pool[:, 4096:4352] = exps.flatten(1)
    kv = pool.cuda()[:, :4352]
    storage = torch.full((rows, width + 5), -77., dtype=torch.bfloat16, device="cuda")
    out = storage[:, 1:1 + width]
    actual = paged_mqa_logits_fp4(q, sf.view(torch.int16), kv, weights.cuda(), lengths,
                                  table.cuda(), max_context_len=width, out=out)
    assert actual.data_ptr() == out.data_ptr()
    scale_sum = torch.exp2(exps[table.flatten().long()].float() - 127).sum(-1).reshape(-1)
    expected = (32 * factors[:, None] * scale_sum).bfloat16()
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    assert (storage[:, 0] == -77).all() and (storage[:, width + 1:] == -77).all()


def test_verify_mxfp4_accumulator_reset():
    # Alternate nonzero and zero 16-token tiles across all the waves,
    # including the peeled last page. Small scales expose residual addends.
    rows, pages = 6, 128
    width = pages * 64
    q = torch.full((1, rows, 64, 64), 0x22, dtype=torch.int8, device="cuda")
    q[:, 1::2].zero_()
    sf = torch.full((1, rows, 64, 4), 103, dtype=torch.uint8, device="cuda")
    kv = torch.full((pages, 4352), 103, dtype=torch.uint8, device="cuda")
    table = torch.arange(pages - 1, -1, -1, dtype=torch.int32).view(1, -1)
    lens = torch.full((rows,), width, dtype=torch.int32, device="cuda")
    weights = torch.ones((rows, 64), dtype=torch.bfloat16, device="cuda")
    for phase in (0, 1):
        live = ((torch.arange(width) // 16 + phase) % 2).view(pages, 64)
        kv[:, :4096].view(pages, 64, 64).copy_((live * 0x22).to(torch.uint8).unsqueeze(-1))
        # E2M1 code 2 is 1. Each active contribution is exactly 2**-48.
        expected = torch.zeros((rows, width))
        expected[::2] = live[table.flatten().long()].flatten().float() * (64 * 128 * 2.0**-48)
        actual = paged_mqa_logits_fp4(q, sf.view(torch.int16), kv, weights, lens,
                                      table.cuda(), max_context_len=width)
        assert torch.equal(actual.cpu().view(torch.int16), expected.bfloat16().view(torch.int16))


@pytest.mark.parametrize("padding", [0, 16])
def test_verify_mxfp4_next_page_scale(padding):
    # Change each wave's K scale at every step, including the peeled page.
    # One contributing head gives an exact, independently computed reference.
    rows, pages = 6, 128
    width = pages * 64
    q = torch.full((1, rows, 64, 64), 0x22, dtype=torch.int8, device="cuda")
    sf = torch.full((1, rows, 64, 4), 127, dtype=torch.uint8, device="cuda")
    weights = torch.zeros((rows, 64), dtype=torch.bfloat16)
    weights[:, 0] = torch.tensor([1., -1., 2., -2., .5, -.5])
    lens = torch.full((rows,), width, dtype=torch.int32, device="cuda")
    table = (torch.arange(pages, dtype=torch.int32) * 37 + 13).remainder(pages).view(1, -1)
    pool = torch.full((pages, 4352 + padding), 0x22, dtype=torch.uint8)
    for shift in (0, 5):
        exponent = ((torch.arange(pages) + shift) % 13 - 6)
        pool[:, 4096:4352] = (127 + exponent[:, None]).byte()
        ref = 128 * torch.exp2(exponent[table.flatten().long()].float()).repeat_interleave(64)
        expected = weights[:, :1].float() * ref
        kv = pool.cuda()[:, :4352].view(pages, 64, 1, 68)
        actual = paged_mqa_logits_fp4(q, sf.view(torch.int16), kv,
                                      weights.cuda(), lens, table.cuda(), max_context_len=width)
        assert torch.equal(actual.cpu().view(torch.int16), expected.bfloat16().view(torch.int16))
