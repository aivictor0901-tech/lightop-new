# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""E4M3FN Indexer preparation, dense/source scoring and sparse consumption.

References operate on CPU FP32/FP64 and do not call a LightOp quantizer or
scorer. FP4/INT8 keep their separate regression tests. Run with pytest; long
performance sweeps are deliberately excluded from CI.
"""
import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.version.hip, reason="requires HIP"
)


@pytest.fixture(autouse=True)
def require_gfx938():
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx938":
        pytest.skip("E4M3FN Indexer MMAC requires gfx938")


def reference_prepare(q, frequencies, positions, ratio=1, norm_weight=None):
    values = q.cpu().float()
    if norm_weight is not None:
        values = (values * torch.rsqrt(values.square().mean(-1, keepdim=True) + 1e-6)
                  * norm_weight.cpu().float()).bfloat16().float()
    frequency = frequencies.cpu()[positions.cpu().long() & ~(ratio - 1)]
    re, im = values[..., 64::2].clone(), values[..., 65::2].clone()
    cosine, sine = frequency.real[:, None], frequency.imag[:, None]
    values[..., 64::2] = (re * cosine - im * sine).bfloat16().float()
    imaginary = (im.double() * cosine.double() + (re * sine).double()).float()
    values[..., 65::2] = imaginary.bfloat16().float()
    scales = values.abs().amax(-1).clamp_min(1e-6) / 448
    return (values / scales[..., None]).to(torch.float8_e4m3fn), scales


def query_operands(rows, heads):
    torch.manual_seed(1129 + rows + heads)
    q = torch.randn(rows, heads, 128, device="cuda", dtype=torch.bfloat16)
    phase = torch.randn(max(2 * rows + 2, 128), 32, device="cuda")
    frequencies = torch.polar(torch.ones_like(phase), phase)
    positions = torch.arange(rows, device="cuda", dtype=torch.int64) * 2 + 1
    raw = torch.randn(rows, heads, device="cuda", dtype=torch.bfloat16)
    return q, frequencies, positions, raw


def fp8_cache(pages=9):
    torch.manual_seed(132)
    keys = torch.randn(pages * 64, 128, device="cuda").to(torch.float8_e4m3fn)
    scales = torch.rand(pages * 64, device="cuda") * .03 + .001
    cache = torch.cat((keys.view(torch.uint8).view(pages, 64 * 128),
                       scales.view(pages, 64).view(torch.uint8)), 1)
    return keys, scales, cache.view(pages, 64, 1, 132)


def reference_scores(q, keys, scales, weights, lengths, table, width,
                     table_block=64, candidates=None):
    queries = q.reshape(q.shape[0], -1, 128).cpu().float()
    keys, scales, weights = keys.cpu().float(), scales.cpu(), weights.cpu()
    table, lengths = table.cpu().long(), lengths.cpu().long()
    candidates = candidates.cpu().long() if candidates is not None else None
    output = torch.full((q.shape[0], width), -torch.inf)
    for row in range(q.shape[0]):
        logical = torch.arange(width)
        valid = logical < lengths[row]
        if candidates is not None:
            selected = candidates[row, logical // 8]
            logical = selected * 8 + logical % 8
            valid = (selected >= 0) & (logical >= 0) & (logical < lengths[row])
        valid &= (logical >= 0) & (logical // table_block < table.shape[1])
        columns = torch.where(valid)[0]
        logical = logical[valid]
        physical = table[row, logical // table_block]
        slots = physical * table_block + logical % table_block
        valid_slots = (physical >= 0) & (slots >= 0) & (slots < len(keys))
        slots, columns = slots[valid_slots], columns[valid_slots]
        dots = queries[row] @ keys[slots].T
        output[row, columns] = (dots.clamp_min(0) * weights[row, :, None]).sum(0) * scales[slots]
    return output


@pytest.mark.parametrize("rows,heads", [(0, 32), (1, 1), (7, 16), (17, 32), (97, 64)])
def test_query_quantizes_once(rows, heads):
    from lightop.attention import dsv41_indexer_rope_fp8
    q, frequencies, positions, raw = query_operands(rows, heads)
    if rows:
        q[0].zero_()
    payload, scales, weights = dsv41_indexer_rope_fp8(q, frequencies, positions, raw, .173)
    reference, expected_scale = reference_prepare(q, frequencies, positions)
    assert payload.dtype == torch.float8_e4m3fn
    assert torch.equal(payload.cpu().view(torch.uint8), reference.view(torch.uint8))
    torch.testing.assert_close(scales.cpu(), expected_scale, rtol=1e-7, atol=0)
    torch.testing.assert_close(weights.cpu(), (raw.cpu() * .173).float() * expected_scale, rtol=1e-7, atol=0)


@pytest.mark.parametrize("context", [32768, 65536, 131072, 262144, 524288, 1048576])
@pytest.mark.parametrize("ratio", [1, 2])
def test_key_norm_store_and_byte_gather(context, ratio):
    from lightop.attention import dsv41_indexer_rope_fp8, dsv41_gather_index_k_fp8
    q, _, _, _ = query_operands(67, 1)
    frequencies = torch.ones(context, 32, device="cuda", dtype=torch.complex64)
    positions = torch.arange(context - 67, context, device="cuda", dtype=torch.int64)
    norm = torch.randn(128, device="cuda", dtype=torch.bfloat16)
    expected, expected_scale = reference_prepare(q, frequencies, positions, ratio, norm)
    pages = (context + 127) // 64
    locations = torch.arange(context - 67 + 64, context + 64, device="cuda", dtype=torch.int64)
    locations[:3] = torch.tensor([0, -1, pages * 64], device="cuda")
    cache = torch.zeros(pages, 64 * 132, device="cuda", dtype=torch.uint8)
    dsv41_indexer_rope_fp8(q, frequencies, positions, cache=cache, locations=locations,
                         ratio=ratio, norm_weight=norm)
    payload, scales = dsv41_gather_index_k_fp8(cache, locations)
    assert payload.dtype == torch.float8_e4m3fn
    assert torch.equal(payload[3:].cpu().view(torch.uint8), expected[3:, 0].view(torch.uint8))
    torch.testing.assert_close(scales[3:].cpu(), expected_scale[3:, 0], rtol=1e-7, atol=0)
    assert not payload[:3].view(torch.uint8).any() and not scales[:3].any()
    selected = locations[3:]
    expected_cache = torch.zeros_like(cache)
    expected_cache[:, :64 * 128].view(pages, 64, 128)[selected // 64, selected % 64] = expected[3:, 0].view(torch.uint8).cuda()
    expected_cache[:, 64 * 128:].view(torch.float32)[selected // 64, selected % 64] = expected_scale[3:, 0].cuda()
    assert torch.equal(cache, expected_cache)


@pytest.mark.parametrize("heads", [16, 32, 64])
@pytest.mark.parametrize("mode", ["full", "decode_consumer", "prefill_consumer"])
def test_indexed_scores_and_invalid_candidates(heads, mode):
    from lightop.attention import sparse_paged_mqa_logits
    keys, scales, cache = fp8_cache()
    q = torch.randn(3, 1, heads, 128, device="cuda").to(torch.float8_e4m3fn)
    weights = torch.randn(3, heads, device="cuda")
    lengths = torch.tensor([0, 65, 259], device="cuda", dtype=torch.int32)
    table = torch.tensor([[2, 1, 4, -1, 3]], device="cuda", dtype=torch.int32).expand(3, -1)
    block, width, candidates = 64, 259, None
    if mode == "decode_consumer":
        block, width = 8, 40
        table = torch.tensor([[0, 9, 17, -1, 65]], device="cuda", dtype=torch.int32).expand(3, -1)
        lengths = torch.tensor([0, 19, 40], device="cuda", dtype=torch.int32)
    elif mode == "prefill_consumer":
        width = 40
        candidates = torch.tensor([[0, 3, 8, 16, -1]], device="cuda", dtype=torch.int32).expand(3, -1)
    actual = sparse_paged_mqa_logits(q, cache, weights, lengths, table, width,
        table_block_size=block, is_prefill=candidates is not None,
        candidate_blocks=candidates, clean_logits=True)
    expected = reference_scores(q, keys, scales, weights, lengths, table, width, block, candidates)
    torch.testing.assert_close(actual.cpu(), expected, rtol=2e-5, atol=2e-4)


@pytest.mark.parametrize("rows", [1, 16, 32, 33, 64, 129])
def test_prefill_query_fusion_matches_direct_reference(rows):
    from lightop.attention.mqa import prepare_prefill_sparse_query
    q, frequencies, positions, raw = query_operands(rows, 32)
    actual = prepare_prefill_sparse_query(q, raw, frequencies, positions, 64, .173, 2, 2048, native_fp8=True)
    expected, scales = reference_prepare(q, frequencies, positions)
    assert torch.equal(actual[0].cpu().reshape_as(expected).view(torch.uint8), expected.view(torch.uint8))
    torch.testing.assert_close(actual[1].cpu().reshape_as(scales), scales, rtol=1e-7, atol=0)
    torch.testing.assert_close(actual[2].cpu(), (raw.cpu() * .173).float() * scales, rtol=1e-7, atol=0)
    assert torch.equal(actual[3], ((positions + 1) // 2).int())


def test_dense_prefill_output_stride_and_mask():
    from lightop.attention import mqa_logits
    keys, scales, _ = fp8_cache()
    q = torch.randn(7, 32, 128, device="cuda").to(torch.float8_e4m3fn)
    weights = torch.randn(7, 32, device="cuda")
    lengths = torch.tensor([0, 1, 7, 8, 31, 137, 259], device="cuda", dtype=torch.int32)
    output = torch.full((7, 264), torch.nan, device="cuda")
    output[:, 259:] = 123.0
    actual = mqa_logits(q, keys[:259], weights, torch.zeros_like(lengths), lengths,
                       kv_scale=scales[:259], D_out=output, native_fp8=True)
    table = torch.arange(5, device="cuda", dtype=torch.int32)[None].expand(7, -1)
    expected = reference_scores(q, keys, scales, weights, lengths, table, 259)
    torch.testing.assert_close(actual.cpu(), expected, rtol=2e-5, atol=2e-4)
    assert (output[:, 259:] == 123.0).all()


@pytest.mark.parametrize("rows", [1, 8, 16, 48, 96])
def test_public_fp8_paged_full_and_source_scores(rows):
    from lightop.attention import paged_mqa_logits
    keys, scales, cache = fp8_cache()
    q = torch.randn(rows, 1, 32, 128, device="cuda").to(torch.float8_e4m3fn)
    weights = torch.randn(rows, 32, device="cuda")
    lengths = torch.linspace(1, 259, rows, device="cuda").int()
    table = torch.tensor([[2, 1, 4, 0, 3]], device="cuda", dtype=torch.int32).expand(rows, -1)
    actual = paged_mqa_logits(q, cache, weights, lengths, table, None, 259, clean_logits=True)
    expected = reference_scores(q, keys, scales, weights, lengths, table, 259)
    torch.testing.assert_close(actual.cpu(), expected, rtol=2e-5, atol=2e-4)


@pytest.mark.parametrize("rows", [3, 16, 64])
@pytest.mark.parametrize("ratio", [1, 2])
def test_prefill_fused_ragged_candidate_chain(rows, ratio):
    from lightop.attention import prefill_sparse_mqa_fused
    counts = [(rows + 1) // 2, rows // 2]
    contexts = [32765, 28889]
    q, _, _, raw_weights = query_operands(rows, 32)
    positions = torch.cat([
        torch.arange(length * ratio - count, length * ratio, device="cuda", dtype=torch.int64)
        for length, count in zip(contexts, counts)
    ])
    phase = torch.randn(32768 * ratio, 32, device="cuda")
    frequencies = torch.polar(torch.ones_like(phase), phase)
    keys, scales, cache = fp8_cache(1100)
    pages = torch.stack((torch.arange(1, 513, device="cuda"),
                         torch.arange(513, 1025, device="cuda"))).int()
    logical = torch.arange(32768 * ratio, device="cuda")
    mapping = (pages[:, logical // (64 * ratio)].long() * 64 * ratio + logical % (64 * ratio)).int()
    # The candidate producer always includes the newest block last; compact
    # valid lengths therefore use that block's partial-token tail.
    newest = (((positions + 1) // ratio - 1) // 8).cpu().tolist()
    selected = torch.stack([
        torch.cat((torch.linspace(0, last - 1, 2047, device="cuda").int(),
                   torch.tensor([last], device="cuda", dtype=torch.int32)))
        for last in newest
    ])
    source = [selected[:counts[0]].flip(1).contiguous(), selected[counts[0]:].flip(1).contiguous()]
    physical = torch.empty(rows, 512, device="cuda", dtype=torch.int32)
    raw = torch.empty_like(physical)
    prefill_sparse_mqa_fused(q, raw_weights, frequencies, positions,
        weight_scale=.173, rope_dim=64, k_cache=cache, req_to_token=mapping,
        request_pool_indices=torch.tensor([0, 1], device="cuda", dtype=torch.int64),
        context_lens_per_request=contexts, rows_per_request=counts, request_block_ids=source,
        compress_ratio=ratio, page_size=64, num_max_sparse_blocks=2048, index_topk=512,
        out_page_indices=physical, out_raw_indices=raw, budget_bytes=1 << 24, native_fp8=True)
    queries, query_scales = reference_prepare(q, frequencies, positions)
    head_weights = (raw_weights.cpu() * .173).float() * query_scales
    for row in range(rows):
        request = 0 if row < counts[0] else 1
        length = int((positions[row] + 1) // ratio)
        logical = (selected[row].cpu().long()[:, None] * 8 + torch.arange(8)).flatten()
        columns = logical[logical < length]
        slots = (mapping.cpu()[request, columns * ratio] // ratio).long()
        dots = queries[row].float() @ keys.cpu().float()[slots].T
        scores = (dots.clamp_min(0) * head_weights[row, :, None]).sum(0) * scales.cpu()[slots]
        chosen = raw[row].cpu().long()
        assert chosen.unique().numel() == 512
        assert (chosen[1:] > chosen[:-1]).all()
        selection = torch.searchsorted(columns, chosen)
        assert (selection < columns.numel()).all() and torch.equal(columns[selection], chosen)
        assert scores[selection].min() >= scores.topk(512).values[-1] - 2e-4
        expected_physical = (mapping.cpu()[request, chosen * ratio] // ratio).int()
        assert torch.equal(physical[row].cpu(), expected_physical)


def test_replay_refreshes_values_lengths_and_source_candidates():
    from lightop.attention import sparse_paged_mqa_logits, dsv41_candidate_block_table
    keys, scales, cache = fp8_cache()
    q = torch.randn(4, 1, 32, 128, device="cuda").to(torch.float8_e4m3fn)
    weights = torch.rand(4, 32, device="cuda")
    lengths = torch.full((4,), 259, device="cuda", dtype=torch.int32)
    table = torch.arange(5, device="cuda", dtype=torch.int32)[None].expand(4, -1)
    def run():
        logits = sparse_paged_mqa_logits(q, cache, weights, lengths, table, 259,
            table_block_size=64, clean_logits=True)
        physical = torch.empty(4, 8, device="cuda", dtype=torch.int32)
        valid = torch.empty(4, device="cuda", dtype=torch.int32)
        dsv41_candidate_block_table(logits, lengths, table, 64, 8, physical, valid)
        consumed = sparse_paged_mqa_logits(q, cache, weights, valid, physical, 64,
            table_block_size=8, clean_logits=True)
        return logits, physical, valid, consumed
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        actual, physical, valid, consumed = run()
    for live in [259, 131]:
        q.copy_(torch.randn(q.shape, device="cuda").to(q.dtype))
        lengths.fill_(live)
        graph.replay()
        torch.cuda.synchronize()
        expected = reference_scores(q, keys, scales, weights, lengths, table, 259)
        torch.testing.assert_close(actual.cpu(), expected, rtol=2e-5, atol=2e-4)
        sparse = reference_scores(q, keys, scales, weights, valid, physical, 64, 8)
        torch.testing.assert_close(consumed.cpu(), sparse, rtol=2e-5, atol=2e-4)


def test_graph_replay_quantizes_new_q_and_updates_k_cache():
    from lightop.attention import dsv41_indexer_rope_fp8, paged_mqa_logits
    torch.manual_seed(1130)
    rows, count = 8, 512
    query = torch.randn(rows, 32, 128, device="cuda", dtype=torch.bfloat16)
    key = torch.randn(count, 1, 128, device="cuda", dtype=torch.bfloat16)
    norm = torch.randn(128, device="cuda", dtype=torch.bfloat16)
    raw = torch.randn(rows, 32, device="cuda", dtype=torch.bfloat16)
    phase = torch.randn(count, 32, device="cuda")
    frequencies = torch.polar(torch.ones_like(phase), phase)
    key_positions = torch.arange(count, device="cuda", dtype=torch.int64)
    query_positions = key_positions[-rows:]
    locations = key_positions + 64
    cache = torch.zeros(10, 64 * 132, device="cuda", dtype=torch.uint8)
    table = torch.arange(1, 9, device="cuda", dtype=torch.int32)[None].expand(rows, -1)
    lengths = torch.full((rows,), count, device="cuda", dtype=torch.int32)
    def run():
        dsv41_indexer_rope_fp8(key, frequencies, key_positions, cache=cache,
            locations=locations, norm_weight=norm)
        q, qs, weights = dsv41_indexer_rope_fp8(query, frequencies, query_positions, raw, .173)
        scores = paged_mqa_logits(q[:, None], cache.view(10, 64, 1, 132), weights,
            lengths, table, None, count, clean_logits=True)
        return q, qs, weights, scores
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        q, qs, weights, scores = run()
    for _ in range(3):
        query.copy_(torch.randn_like(query))
        key.copy_(torch.randn_like(key))
        graph.replay()
        torch.cuda.synchronize()
        q_ref, q_scale = reference_prepare(query, frequencies, query_positions)
        k_ref, k_scale = reference_prepare(key, frequencies, key_positions, norm_weight=norm)
        w_ref = (raw.cpu() * .173).float() * q_scale
        assert torch.equal(q.cpu().view(torch.uint8), q_ref.view(torch.uint8))
        torch.testing.assert_close(qs.cpu(), q_scale, rtol=1e-7, atol=0)
        torch.testing.assert_close(weights.cpu(), w_ref, rtol=1e-7, atol=0)
        dots = q_ref.float() @ k_ref[:, 0].float().T
        expected = (dots.clamp_min(0) * w_ref[:, :, None]).sum(1) * k_scale[:, 0]
        torch.testing.assert_close(scores.cpu(), expected, rtol=2e-5, atol=2e-4)
