// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// Included in paged_mqa_logits_fp4.cu alongside the single-row scorer.
namespace verify_fp4 {
constexpr int Rows = 6;
constexpr int Heads = 64;
// A wave keeps two rows of Q resident and reuses each K tile across them.
constexpr int SharedRows = 2;
constexpr int Groups = Rows / SharedRows;
// Each Q row has two on-chip scale slots. K needs one private slot per wave.
constexpr int QSlots = SharedRows * 2;
constexpr int PagesPerWave = 16;
constexpr int PagesPerBlock = kWaves * PagesPerWave;

struct VerifyArgs {
    const uint8_t* q;
    const unsigned* sf;
    const uint8_t* kv;
    const uint16_t* weights;
    const int* lengths;
    const int* table;
    uint16_t* out;
    int64_t page_stride, table_stride, w_stride, out_stride;
    int64_t pages;
    int width;
};

#if defined(__gfx946__)
// Each raw buffer covers just the 4096 payload bytes. The address remains
// linear (bit 63 clear). Bit 62 swizzles L1 banks at the 64-byte row pitch
// so a wave fetching one 16-byte slice per row uses the cache efficiently.
// Use the same descriptor for all reads of a given payload, including
// partially visible pages and the exceptional exponent path.
extern "C" __device__ uintx4 load_payload_v4(uintx4, unsigned, unsigned, unsigned)
    __asm("llvm.amdgcn.raw.buffer.load.v4i32");

template<bool Banked>
__device__ __forceinline__ uintx4 read_tile(const uint8_t* p, int index) {
    if constexpr (!Banked) {
        using GlobalTile = const uintx4 __attribute__((address_space(1)));
        return ((GlobalTile*)p)[index];
    }
    const auto ptr = reinterpret_cast<uintptr_t>(p);
    const unsigned lo = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(ptr));
    const unsigned hi = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(ptr >> 32));
    const uintx4 desc{lo, (hi & 0xffffu) | (64u << 16) | (1u << 30), 4096u, 4u << 15};
    return load_payload_v4(desc, index * 16u, 0, 0);
}
#endif

// Exceptional exponents and devices without block-scaled MMAC. One lane
// owns a token. Decode using exactly the same E2M1 semantics as single-row.
template<bool Banked>
__device__ __forceinline__ float scalar_score(const VerifyArgs& a, int r, const uint8_t* page, int lane) {
    const uint8_t* key = page + lane * 64;
    const uint8_t* ks = page + 4096 + lane * 4;
    float score = 0.f;
#pragma unroll 1
    for (int h = 0; h < Heads; ++h) {
        int i = r * Heads + h;
        const uint8_t* q = a.q + i * 64;
        unsigned sf = a.sf[i];
        float dot = 0.f;
#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
#if defined(__gfx946__)
            uintx4 qt, kt;
            if constexpr (Banked) {
                qt = read_tile<true>(a.q + r * Heads * 64, h * 4 + g);
                kt = read_tile<true>(page, lane * 4 + g);
            }
#endif
            const unsigned sq = (sf >> (8 * g)) & 255;
            const unsigned sk = ks[g];
#pragma unroll 1
            for (int b = g * 16; b < g * 16 + 16; ++b) {
                unsigned x, y;
#if defined(__gfx946__)
                if constexpr (Banked) {
                    x = (qt[(b & 15) / 4] >> (8 * (b & 3))) & 255;
                    y = (kt[(b & 15) / 4] >> (8 * (b & 3))) & 255;
                } else
#endif
                {
                    x = q[b];
                    y = key[b];
                }
                dot = fmaf(from_bf16(decode_fp4(x & 15, sq)), from_bf16(decode_fp4(y & 15, sk)), dot);
                dot = fmaf(from_bf16(decode_fp4(x >> 4, sq)), from_bf16(decode_fp4(y >> 4, sk)), dot);
            }
        }
        score = fmaf(fmaxf(dot, 0.f), from_bf16(a.weights[r * a.w_stride + h]), score);
    }
    return score;
}

#if defined(__gfx946__)

__device__ __forceinline__ void split_tile(uintx4 v, intx2& lo, intx2& hi) {
    // Groups start with fragment pairs (0,1), (4,5), (2,3), (6,7).
    // Cross adjacent 16-lane groups to get (g,g+4) for the two K64 MMACs.
    unsigned x = v[0], y = v[1], z = v[2], w = v[3];
    asm("v_permlane16_swap_b32 %0, %1" : "+v"(x), "+v"(z));
    asm("v_permlane16_swap_b32 %0, %1" : "+v"(y), "+v"(w));
    lo = intx2{int(x), int(y)};
    hi = intx2{int(z), int(w)};
}

// Address space 1 lets the compiler overlap global reads with LDS transfers.
using GlobalOutput = uint16_t __attribute__((address_space(1)));

__device__ __forceinline__ int tile_index(int lane) {
    return (lane & 15) * 4 + ((lane >> 5) | ((lane >> 3) & 2));
}

// Issue four 16-byte loads together before the cross-lane transposes.
template<bool Banked>
__device__ __forceinline__ void load_four(const uint8_t* p, int lane, uintx4 (&tile)[4]) {
    const int index = tile_index(lane);
#pragma unroll
    for (int i = 0; i < 4; ++i) tile[i] = read_tile<Banked>(p, index + i * 64);
}

__device__ __forceinline__ bool mmac_range(unsigned word) {
    // UE8M0 [65,184]. At the first invalid byte, one unsigned difference
    // has its high bit set.
    // Lower valid bytes cannot borrow into that byte. The interval spans < 128.
    return (((word - 0x41414141u) | (0xb8b8b8b8u - word)) & 0x80808080u) == 0;
}

__device__ __forceinline__ bool packed_relu_range(unsigned word) {
    // UE8M0 [103,136] puts E2M1 values on a 2^-25 grid, so dots
    // are multiples of 2^-50. With normal BF16 weights in [2^-29,2^9]
    // (magnitude), the weighted sum after a 2^-40 shift is a multiple
    // of 2^-126. Even cancellation cannot create a subnormal.
    // |dot| <= 128 * 36 * 2^18. Thus both |dot| * 2^-32 and
    // |dot * weight| * 2^-40 are below 1 before applying clamp.
    return (((word - 0x67676767u) | (0x88888888u - word)) & 0x80808080u) == 0;
}

struct Query {
    intx2 x[4][2];
    float w[4][4];
    // Relative signs for the three levels of the FP32 reduction
    // and the final signed power of two that restores the result.
    floatx4 signs{};
};

template<bool Banked>
__device__ __forceinline__ Query load_query(const uint8_t* data, float weight, int lane) {
    Query q;
    uintx4 tiles[4];
    load_four<Banked>(data, lane, tiles);
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        split_tile(tiles[h], q.x[h][0], q.x[h][1]);
#pragma unroll
        for (int j = 0; j < 4; ++j)
            q.w[h][j] = __shfl(weight, h * 16 + j * 4 + lane / 16, 64);
    }
    return q;
}

// One 256 B slot holds the 16 scale rows for one Q or K tile group
// (four rows per 16 heads or tokens). DS2BUF mode 2 transposes dwords.
__device__ __forceinline__ void upload(unsigned* scratch, unsigned word, int slot) {
    *scratch = word;
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    request_pipeline::copy_scale_slot(scratch, slot);
}

// A 16 x 16 matrix of FP32 zeros. The block initializes the complete
// 1 KiB before the existing scale barrier, including when a wave falls back.
__device__ __forceinline__ uintx4* zero_line() {
    __shared__ __align__(256) uintx4 shared[64];
    return shared;
}

// The scaled instruction reads its four destination registers as C.
// A scalar-addressed matrix read fills four registers per lane without
// competing with K prefetch for VMEM. Refill during the previous reduction.
struct ZeroSeed {
    unsigned addr;
    floatx4 v[4];

    template<int First = 0, int Last = 4>
    __device__ __forceinline__ void fetch() {
#pragma unroll
        for (int j = First; j < Last; ++j)
            asm volatile("ds_read_matrix_format %0, %1 element:3 row:1 col:1"
                         : "=v"(v[j]) : "s"(addr) : "memory");
        __builtin_amdgcn_sched_barrier(0);
    }
};

template<int Tile, bool Packed, bool Feed, bool NextPage, class Next>
__device__ __forceinline__ float partial(const Query& q, intx2 k0, intx2 k1, floatx4 init, ZeroSeed* queue, Next decode_next) {
    // Four independent accumulator chains. Overlap dependent operations on
    // one head with useful work on the other three heads.
    floatx4 acc[4];
    floatx4 seed[4];
    if constexpr (Packed) {
        // Also waits for this page's DS2BUF on the first tile.
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#pragma unroll
        for (int j = 0; j < 4; ++j)
            seed[j] = queue->v[j];
    }
    // Refill the next tile in groups of 1 + 2 + 1. Capture the current
    // seeds first, then overlap the first LDS read with the MMAC chains.
    if constexpr (Packed && (Tile < 3 || Feed)) queue->fetch<0, 1>();

    auto dot = [&](auto head, bool high) {
        constexpr int h = decltype(head)::value;
        // Row bit 2 selects the faster pairing on the measured scale buffer.
        // Each 16-head group occupies four rows. The second slot swaps
        // adjacent groups, so it supplies the same scales with bit 2 flipped.
        // M0 bases are multiples of 16 and the high K64 pass adds two to both.
        constexpr bool mirror = ((h ^ Tile) & 1) == 0;
        constexpr int q_offset = mirror ? 16 + (h ^ 1) * 4 : h * 4;
        static_assert(((Tile * 4 ^ q_offset) & 4) != 0 && q_offset + 3 < 32);
        if (!high)
            return __builtin_hcu_mmac_scale_f32_16x16x64_fp4_lit_lts(
                k0, q.x[h][0], Packed ? seed[h] : init, false, false, Tile * 4, q_offset);
        return __builtin_hcu_mmac_scale_f32_16x16x64_fp4_lit_lts(
            k1, q.x[h][1], acc[h], false, false, Tile * 4 + 2, q_offset + 2);
    };
    // Issue head 0 of the high K64 pass first. The three remaining
    // MMACs supply the required gap before VALU consumes its result.
    acc[0] = dot(std::integral_constant<int, 0>{}, false);
    if constexpr (Packed) __builtin_amdgcn_sched_barrier(0);
    acc[1] = dot(std::integral_constant<int, 1>{}, false);
    if constexpr (Packed) __builtin_amdgcn_sched_barrier(0);
    acc[2] = dot(std::integral_constant<int, 2>{}, false);
    acc[3] = dot(std::integral_constant<int, 3>{}, false);
    acc[0] = dot(std::integral_constant<int, 0>{}, true);
    if constexpr (Packed) __builtin_amdgcn_sched_barrier(0);
    acc[1] = dot(std::integral_constant<int, 1>{}, true);
    acc[2] = dot(std::integral_constant<int, 2>{}, true);
    acc[3] = dot(std::integral_constant<int, 3>{}, true);

    // Give a wave with ready dot products a short priority boost while
    // it reduces heads and issues the next set of accumulator reads.
    if constexpr (Packed) asm volatile("s_setprio 1" ::: "memory");
    // On the second row's last tile, start the next page's seeds before
    // reducing this one. The peeled final page has no successor.
    if constexpr (Packed && Tile == 3 && NextPage) queue->fetch<0, 4>();
    if constexpr (Packed && (Tile < 3 || Feed)) queue->fetch<1, 3>();

    if constexpr (!Packed)
        asm volatile("s_nop 3" : "+v"(acc[0]), "+v"(acc[1]), "+v"(acc[2]), "+v"(acc[3]) :: "memory");
    __builtin_amdgcn_sched_barrier(0);
    using Pair = float __attribute__((ext_vector_type(2)));
    Pair sum{};
#pragma unroll
    for (int h = 0; h < 4; ++h) {
#pragma unroll
        for (int i = 0; i < 4; i += 2) {
            Pair w{q.w[h][i], q.w[h][i + 1]};
            Pair v;
            if constexpr (Packed) {
                Pair raw{acc[h][i], acc[h][i + 1]};
                if (h == 0 && i == 0) {
                    // The first weight in each chain is nonnegative after
                    // factoring out its sign. Fold the first FMA into ReLU.
                    asm("v_pk_mul_f32 %0, %1, %2 clamp" : "=v"(sum) : "v"(raw), "v"(w));
                    continue;
                }
                // Q already carries the power-of-two shift. Clamp only
                // the current dot product, never the running FMA sum.
                asm("v_pk_add_f32 %0, %1, 0 clamp" : "=v"(v) : "v"(raw));
            } else {
                v = Pair{__int_as_float(max(__float_as_int(acc[h][i]), 0)),
                         __int_as_float(max(__float_as_int(acc[h][i + 1]), 0))};
            }
            if (h == 0 && i == 0)
                asm("v_pk_fma_f32 %0, %1, %2, 0" : "=v"(sum) : "v"(v), "v"(w));
            else
                asm("v_pk_fma_f32 %0, %1, %2, %0" : "+&v"(sum) : "v"(v), "v"(w));
        }
        // Consume head 0 first. Its three VALU instructions cover the
        // three intervening instructions required before consuming head 3.
        if constexpr (Packed) {
            if (h == 0) __builtin_amdgcn_sched_barrier(0);
            if (h == 1 && (Tile < 3 || Feed)) queue->fetch<3, 4>();
            if (h == 3) asm volatile("s_setprio 0" ::: "memory");

            // Transpose the next K tile after 48 heads, leaving the final
            // 16 heads to separate the transpose from its first consumer.
            if (h == 2 && Tile < 3) decode_next(Tile + 1);
        }
    }
    if constexpr (Packed) {
        float x;
        asm("v_fma_f32 %0, %1, %2, %3" : "=v"(x) : "v"(sum[0]), "v"(q.signs[0]), "v"(sum[1]));
        return x;
    }
    return sum[0] + sum[1];
}

struct Key {
    intx2 lo[4], hi[4];
};

struct NoPrefetch {};
template<bool Banked, bool Packed = false, bool Prefetch = false, bool FirstRow = false, class Early = NoPrefetch>
__device__ __forceinline__ float page_score(const Query& q, Key& k, int wave, int slot,
                                            const uint8_t* next = nullptr, int lane = 0,
                                            uintx4* pending = nullptr, ZeroSeed* stash = nullptr, Early early = Early{}) {
    // The first row decodes the next K tile during the current reduction.
    // M0 setup and the LDS wait separate the first transpose from its MMAC.
    // The second row reuses the decoded fragments and refills the K registers.
    auto decode = [&](int t) {
        if constexpr (FirstRow) {
            if (Banked && t >= 2) {
                // The matrix read already placed both K64 halves in MMAC order.
                k.lo[t] = intx2{int(pending[t][0]), int(pending[t][1])};
                k.hi[t] = intx2{int(pending[t][2]), int(pending[t][3])};
            } else {
                split_tile(pending[t], k.lo[t], k.hi[t]);
            }
            asm volatile("" : "+v"(k.lo[t]), "+v"(k.hi[t]));
            __builtin_amdgcn_sched_barrier(0);
        }
    };
    decode(0);
    const int m = __builtin_amdgcn_readfirstlane(((wave + QSlots) * 16) | ((slot * 32) << 16));
    floatx4 init{};
    if constexpr (Packed) {
        // Use one M0 base per row for the original and permuted Q scales.
        asm volatile("s_mov_b32 m0, %0" :: "s"(m) : "memory", "m0");
        __builtin_amdgcn_sched_barrier(0);
    } else {
        asm volatile("s_mov_b32 m0, %1\n\ts_nop 1" : "+v"(init) : "s"(m) : "memory", "m0");
    }
    // Each next-page fragment replaces the K registers just consumed by the
    // second query row. No additional bank of four vectors is needed.
    const int index = tile_index(lane);
    auto fetch = [&](int tile) {
        if constexpr (Prefetch) {
            if (!Banked || tile < 2) pending[tile] = read_tile<Banked>(next, index + tile * 64);
            __builtin_amdgcn_sched_barrier(0);
        }
    };
    float a = partial<0, Packed, FirstRow, Prefetch>(q, k.lo[0], k.hi[0], init, stash, decode);
    fetch(0);
    float b = partial<1, Packed, FirstRow, Prefetch>(q, k.lo[1], k.hi[1], init, stash, decode);
    fetch(1);
    // Issue tiles 2 and 3 of the next page after the second tile of row 0.
    if constexpr (FirstRow && Banked) early();
    float c = partial<2, Packed, FirstRow, Prefetch>(q, k.lo[2], k.hi[2], init, stash, decode);
    fetch(2);
    float d = partial<3, Packed, FirstRow, Prefetch>(q, k.lo[3], k.hi[3], init, stash, decode);
    fetch(3);
    // Transpose the four per-lane partial sums into one score per token.
    asm("v_permlane16_swap_b32 %0, %1" : "+v"(a), "+v"(b));
    asm("v_permlane16_swap_b32 %0, %1" : "+v"(c), "+v"(d));
    using Pair = float __attribute__((ext_vector_type(2)));
    Pair s, x{a, c}, y{b, d};
    if constexpr (Packed) {
        Pair scale{q.signs[0], q.signs[1]};
        asm("v_pk_fma_f32 %0, %1, %2, %3 op_sel:[0,1,0] op_sel_hi:[1,1,1]"
            : "=v"(s) : "v"(x), "v"(scale), "v"(y));
    } else {
        asm("v_pk_add_f32 %0, %1, %2" : "=v"(s) : "v"(x), "v"(y));
    }
    float lo = s[0], hi = s[1];
    // Row 1 has finished both K64 products for all tokens. The K
    // registers can now receive the next page while the current row
    // finishes its cross-lane reduction. The first MMAC of the next
    // iteration waits for these LDS reads and the scale transfer.
    if constexpr (Banked && Prefetch && !FirstRow) early();
    asm("v_permlane32_swap_b32 %0, %1" : "+v"(lo), "+v"(hi));
    if constexpr (Packed) {
        const float factor = __uint_as_float(__builtin_amdgcn_readfirstlane(__float_as_uint(q.signs[2])));
        float res;
        asm("v_fma_f32 %0, %1, %2, %3" : "=v"(res) : "s"(factor),"v"(lo),"v"(hi));
        return res;
    }
    return lo + hi;
}
#endif

template<bool Banked, int Waves>
__device__ __forceinline__ void verify_pages_impl(VerifyArgs a) {
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
    const int lane = threadIdx.x % 64;
    const int request = blockIdx.x / Groups;
    const int row = int(blockIdx.x) * SharedRows;
    const int first = blockIdx.y * (Waves * PagesPerWave) + wave;
    // One wave-wide table read before loading Q. Each lane below
    // PagesPerWave holds the page ID for one iteration of the loop.
    const int lookup = first + lane * Waves;
    const int page_id = lane < PagesPerWave && lookup < (a.width + 63) / 64
        ? a.table[request * a.table_stride + lookup] : -1;
    int visible[SharedRows], reach = 0;
#pragma unroll
    for (int r = 0; r < SharedRows; ++r) {
        visible[r] = request_pipeline::clipped(a.lengths[row + r], a.width);
        reach = max(reach, visible[r]);
    }
#if defined(__gfx946__)
    if (wave == Waves - 1) zero_line()[lane] = uintx4{};
    // Each wave owns two 1 KiB K tiles. No inter-wave barrier in the page loop.
    __shared__ __align__(1024) unsigned matrix_k[Waves][512];
    // Two waves per Q row load its four tiles. Larger blocks share both
    // rows without doubling the per-wave footprint of the scale buffer.
    static_assert((Waves == 4 || Waves == 8) && SharedRows == 2 && PagesPerWave % 4 == 0);
    constexpr int staged_rows = Waves == 8 ? SharedRows : 1;
    __shared__ __align__(1024) unsigned shared_q[staged_rows * 4][256];
    __shared__ unsigned scratch[Waves][64];
    __shared__ unsigned all_sf[Waves][PagesPerWave][64];
    enum ScaleMode : int { PackedRelu, Standard, Scalar };
    __shared__ ScaleMode mode[SharedRows];
    __shared__ __align__(16) float permuted[SharedRows][4][16];
    using SignPair = float __attribute__((ext_vector_type(2)));
    __shared__ SignPair signs[SharedRows][4];
    __shared__ SignPair scalar_signs[SharedRows];
    // Two DS2BUF copies from the same LDS words. All waves share
    // both versions. No extra Q reads from global memory are needed.
    if (wave < SharedRows) {
        unsigned word = a.sf[(row + wave) * Heads + lane];
        // Keep the FP32 FMA order. Store the scaled 64 head weights
        // once in the order consumed by each 16-lane MMAC group.
        const float weight = from_bf16(a.weights[(row + wave) * a.w_stride + lane]);
        const unsigned mag = __float_as_uint(weight) & 0x7fffffffu;
        // Each lane group g has two FMA chains, for heads g and g+4
        // modulo 8. Factor the sign of the first weight out of each chain.
        // Preserve FP32 accumulation order. Apply 2^-32 once in the
        // on-chip Q scales and 2^-8 in weights. Positive dot products
        // in the packed path are then strictly below the clamp ceiling.
        const bool exceptional = mag && (mag < 0x31000000u || mag > 0x44000000u);
        const unsigned mask = static_cast<unsigned>(__ballot(__float_as_uint(weight) >> 31));
        const unsigned sign = (mask >> (lane & 7)) << 31;
        const float signed_weight = __uint_as_float(__float_as_uint(weight) ^ sign);
        permuted[wave][lane & 3][lane / 4] = exceptional ? 0.f :
            signed_weight * 0x1p-8f;
        if (lane < 4) {
            // Each merge brings the left sum to the sign of the right sum.
            // The last two merges leave the signs of heads 5 and 7, then 7.
            auto coeff = [&](unsigned i, unsigned j) {
                return __uint_as_float(0x3f800000u | (((mask >> i) ^ (mask >> j)) << 31));
            };
            signs[wave][lane] = SignPair{coeff(lane, lane + 4), coeff(4 + lane, 4 + (lane ^ 1))};
            if (!lane)
                scalar_signs[wave] = SignPair{coeff(5, 7), __uint_as_float(0x53800000u | ((mask >> 7) << 31))};
        }
        const bool bad = __ballot(!mmac_range(word)) != 0;
        const bool wide = __ballot(exceptional || !packed_relu_range(word)) != 0;
        // Packed Q exponents are at least 103. Subtracting 32 from
        // each byte cannot borrow across UE8M0 values.
        scratch[wave][lane] = wide ? word : word - 0x20202020u;
        if (!lane) mode[wave] = bad ? Scalar : (wide ? Standard : PackedRelu);
        // Wait once for the source words. The two copies write disjoint
        // scale slots and both finish before the block barrier.
        const auto addr = static_cast<unsigned>(reinterpret_cast<uintptr_t>(&scratch[wave][lane]));
        const auto alt = static_cast<unsigned>(reinterpret_cast<uintptr_t>(&scratch[wave][lane ^ 16]));
        const int slot = wave * 32;
        asm volatile("s_mov_b32 m0, 0\n\t"
                     "s_nop 1\n\t"
                     "s_waitcnt lgkmcnt(0)\n\t"
                     "ds_scale_copy_ds2buf %0, %2 op_ctrl0:2\n\t"
                     "ds_scale_copy_ds2buf %1, %3 op_ctrl0:2\n\t"
                     "s_waitcnt lgkmcnt(0)"
                     :: "v"(addr), "v"(alt), "s"(slot), "s"(slot + 16) : "memory", "m0");
    } else if (Banked && wave < SharedRows + 2 * staged_rows) {
        const int half_row = wave - SharedRows;
        const auto ptr = reinterpret_cast<uintptr_t>(a.q + row * Heads * 64 + half_row * 2048);
        uintx4 desc{unsigned(__builtin_amdgcn_readfirstlane(unsigned(ptr))),
                    __builtin_amdgcn_readfirstlane(unsigned(ptr >> 32)) & 0xffffu, 128u, 1u << 16};
        const unsigned dst = __builtin_amdgcn_readfirstlane(
            static_cast<unsigned>(reinterpret_cast<uintptr_t>(&shared_q[half_row * 2][0])));
        asm volatile("s_nop 0\n\t"
                     "matrix_load_128x16_b4 %0, %1, moffset:0 t bps lds\n\t"
                     "matrix_load_128x16_b4 %0, %2, moffset:16 t bps lds"
                     :: "s"(desc), "s"(dst), "s"(dst + 1024) : "memory");
        asm volatile("s_waitcnt_vbcnt 0" ::: "memory");
    }
    __syncthreads();
    Query q[SharedRows];
    const bool fallback = lane < PagesPerWave && (page_id < 0 || page_id >= a.pages);
    // Only fully visible pairs enter this path. Each wave stages the scale
    // words for all its pages in LDS once. All checks are wave-uniform at
    // the branch, so no partial EXEC mask reaches a scaled MMAC.
    static_assert(SharedRows == 2);
    // The launch caps width at INT_MAX - PagesPerBlock * 64.
    const int end = (first + (PagesPerWave - 1) * Waves + 1) * 64;
    if (!__ballot(fallback) && a.page_stride <= UINT_MAX && mode[0] == PackedRelu && mode[1] == PackedRelu &&
        end <= min(visible[0], visible[1])) {
        // Keep full-width offsets for non-contiguous or large page pools.
        auto get_page = [&](int i) {
            const unsigned id = __builtin_amdgcn_readlane(page_id, i);
            return a.kv + uint64_t(id) * static_cast<unsigned>(a.page_stride);
        };
        // Unaligned inputs still load both Q rows directly.
        constexpr int direct_row = Banked ? staged_rows : 0;
        uintx4 qtiles[SharedRows][4];
#pragma unroll
        for (int r = direct_row; r < SharedRows; ++r)
            load_four<Banked>(a.q + (row + r) * Heads * 64, lane, qtiles[r]);
        // On the aligned path each 16-lane group reads a different
        // page's 256 B of scales, four complete pages per vector load.
        // Keep the full page offset for pools spanning more than 4 GiB.
        unsigned words[PagesPerWave];
        if constexpr (Banked) {
#pragma unroll
            for (int g = 0; g < PagesPerWave / 4; ++g) {
                const auto id = __builtin_amdgcn_ds_bpermute((4 * g + lane / 16) * 4, page_id);
                const auto* page = a.kv + uint64_t(unsigned(id)) * unsigned(a.page_stride);
                const auto scale = reinterpret_cast<const uintx4*>(page + 4096)[lane & 15];
#pragma unroll
                for (int j = 0; j < 4; ++j) words[4 * g + j] = scale[j];
            }
        } else {
#pragma unroll
            for (int i = 0; i < PagesPerWave; ++i)
                words[i] = reinterpret_cast<const unsigned*>(get_page(i) + 4096)[lane];
        }
        // Issue the two rows of weights and sign corrections while the
        // K-scale loads are in flight. Each group of 16 lanes reuses one
        // weight tile, in the same order as the FP32 reduction below.
#pragma unroll
        for (int r = 0; r < SharedRows; ++r) {
#pragma unroll
            for (int t = 0; t < 4; ++t) {
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    q[r].w[t][j] = permuted[r][lane / 16][4 * t + j];
            }
        }
#pragma unroll
        for (int r = 0; r < SharedRows; ++r) {
            SignPair s = signs[r][lane / 16];
            SignPair t = scalar_signs[r];
            unsigned f = __builtin_amdgcn_readfirstlane(__float_as_uint(t[0]));
            unsigned g = __builtin_amdgcn_readfirstlane(__float_as_uint(t[1]));
            asm volatile("" : "+s"(f), "+s"(g));
            q[r].signs = floatx4{s[0], s[1], __uint_as_float(f), __uint_as_float(g)};
        }
        __builtin_amdgcn_sched_barrier(0);
        if constexpr (!Banked) {
            // An out-of-range K can bypass the packed path's DS2BUF wait.
            // Drain early weight loads before the unaligned fallback can
            // reuse their registers for the scalar addresses.
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        }
        uintx4 pending[4];
        // Split the 4096-byte payload equally between direct and matrix
        // loads. Keep the original vector path for unaligned descriptors.
        const unsigned dst = __builtin_amdgcn_readfirstlane(
            static_cast<unsigned>(reinterpret_cast<uintptr_t>(&matrix_k[wave][0])));
        auto issue_matrix = [&](const uint8_t* page) {
            const uint64_t ptr = reinterpret_cast<uintptr_t>(page);
            // Banked descriptors use a 48-bit base. Stride is in FP4
            // elements, and the two offsets start at tokens 32 and 48.
            uintx4 desc{unsigned(__builtin_amdgcn_readfirstlane(unsigned(ptr))),
                        __builtin_amdgcn_readfirstlane(unsigned(ptr >> 32)) & 0xffffu, 128u, 1u << 16};
            asm volatile("s_nop 0\n\t"
                         "matrix_load_128x16_b4 %0, %1, moffset:32 t bps lds\n\t"
                         "matrix_load_128x16_b4 %0, %2, moffset:48 t bps lds"
                         :: "s"(desc), "s"(dst), "s"(dst + 1024) : "memory");
            __builtin_amdgcn_sched_barrier(0);
        };
        auto read_matrix = [&]() {
            // Bypass loads retire on vbcnt. The first partial() drains
            // lgkmcnt before these fragments can be consumed or replaced.
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt_vbcnt 0\n\t"
                         "ds_read_matrix_trans_format %0, %2 offset:0 row:4 col:1\n\t"
                         "ds_read_matrix_trans_format %1, %2 offset:1024 row:4 col:1"
                         : "=v"(pending[2]), "=v"(pending[3]) : "s"(dst) : "memory");
            __builtin_amdgcn_sched_barrier(0);
        };
        if constexpr (Banked) {
            pending[0] = read_tile<true>(get_page(0), tile_index(lane));
            pending[1] = read_tile<true>(get_page(0), tile_index(lane) + 64);
        } else {
            load_four<false>(get_page(0), lane, pending);
        }
#pragma unroll
        for (int r = direct_row; r < SharedRows; ++r) {
#pragma unroll
            for (int t = 0; t < 4; ++t)
                split_tile(qtiles[r][t], q[r].x[t][0], q[r].x[t][1]);
        }
        if constexpr (Banked) {
#pragma unroll
            for (int r = 0; r < staged_rows; ++r) {
                const unsigned src = static_cast<unsigned>(
                    reinterpret_cast<uintptr_t>(&shared_q[4 * r][0]));
                uintx4 v[4];
                asm volatile("s_nop 0\n\t"
                             "ds_read_matrix_trans_format %0, %4 offset:0 row:4 col:1\n\t"
                             "ds_read_matrix_trans_format %1, %4 offset:1024 row:4 col:1\n\t"
                             "ds_read_matrix_trans_format %2, %4 offset:2048 row:4 col:1\n\t"
                             "ds_read_matrix_trans_format %3, %4 offset:3072 row:4 col:1\n\t"
                             "s_waitcnt lgkmcnt(0)"
                             : "=v"(v[0]), "=v"(v[1]), "=v"(v[2]), "=v"(v[3]) : "s"(src) : "memory");
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    q[r].x[t][0] = intx2{int(v[t][0]), int(v[t][1])};
                    q[r].x[t][1] = intx2{int(v[t][2]), int(v[t][3])};
                }
            }
        }
        // With no carry from a lower byte, subtracting 103 maps [103,134]
        // to [0,31]. The first byte outside that interval always sets one
        // of the top three bits, even when it borrows from the next byte.
        // Keep the even and odd pages on separate OR chains. Merge only
        // once their scale words have been staged for DS2BUF.
        unsigned tests[2]{};
#pragma unroll
        for (int i = 0; i < PagesPerWave; ++i) {
            tests[i % 2] |= words[i] - 0x67676767u;
            if constexpr (Banked) {
                // Restore page-major order for the existing DS2BUF copies.
                const int page = (i / 4) * 4 + lane / 16;
                all_sf[wave][page][(lane & 15) * 4 + i % 4] = words[i];
            } else {
                all_sf[wave][i][lane] = words[i];
            }
        }
        asm volatile("" ::: "memory");
        unsigned flags = 0;
#pragma unroll
        for (int part = 0; part < 2; ++part) {
            asm volatile("" : "+v"(tests[part]));
            flags |= tests[part];
        }
        unsigned bad = flags & 0xe0e0e0e0u;
        if (__ballot(bad)) {
            // Keep 135 and 136 on the same fast path as before.
            bad = 0;
#pragma unroll
            for (int i = 0; i < PagesPerWave; ++i) {
                const unsigned x = words[i];
                bad |= ((x - 0x67676767u) | (0x88888888u - x)) & 0x80808080u;
            }
        }
        if (!__ballot(bad)) {
            // Capture loop-invariant LDS addresses before the weight reads.
            // Keep the SGPR producers away from their first DS consumer,
            // including the peeled page where a constant could be rematerialized.
            ZeroSeed stash;
            stash.addr = static_cast<unsigned>(reinterpret_cast<uintptr_t>(zero_line()));
            int scale_row = __builtin_amdgcn_readfirstlane((wave + QSlots) * 16);
            asm volatile("" : "+s"(stash.addr), "+s"(scale_row));
            if constexpr (Banked) issue_matrix(get_page(0));
            // Drain scale stores and weight reads before DS2BUF. Express
            // lgkmcnt(0) to the scheduler so it can drop redundant waits
            // inside the page loop. Keep vmcnt and expcnt at their maxima.
            __builtin_amdgcn_s_waitcnt(0xc07f);
            auto* out0 = (GlobalOutput*)a.out + row * a.out_stride + first * 64;
            auto* out1 = out0 + a.out_stride;
            // Prime one page. Subsequent pages reuse the same accumulator
            // registers and K scale slot after both rows have consumed them.
            stash.fetch();
            auto stage_k = [&](int i) {
                const auto addr = static_cast<unsigned>(reinterpret_cast<uintptr_t>(&all_sf[wave][i][lane]));

                // The first partial() waits for the scale copy and zero seeds.
                asm volatile("ds_scale_copy_ds2buf %0, %1 op_ctrl0:2"
                             :: "v"(addr), "s"(scale_row) : "memory", "m0");
                __builtin_amdgcn_sched_barrier(0);
            };
            stage_k(0);
            if constexpr (Banked) read_matrix();
            // The same lane writes both rows and advances by one wave group of pages.
            unsigned byte_col = 2u * lane;
            auto score_pair = [&](int i, auto prefetch) {
                constexpr bool next_page = decltype(prefetch)::value;
                const auto* next = next_page ? get_page(i + 1) : nullptr;
                Key k;
                const float score0 = page_score<Banked, true, false, true>(
                    q[0], k, wave, 0, nullptr, lane, pending, &stash, [&]() {
                        if constexpr (next_page && Banked) issue_matrix(next);
                    });
                const float score1 = page_score<Banked, true, next_page>(
                    q[1], k, wave, 1, next, lane, pending, &stash, read_matrix);

                // Next-page zero seeds are already in flight. Start its
                // scales before the stores, except on the peeled final page.
                // |sum| <= 64 * 128 * 36 * 2^18 * 2^9 < 2^46.
                // Convert the two finite FP32 results with one packed RNE.
                unsigned both_rows;
                using Pair = float __attribute__((ext_vector_type(2)));
                // FMA with +0 restores the sign and scale and maps -0 to +0.
                Pair raw{score0, score1}, fixed{};
                Pair scale{__uint_as_float(__builtin_amdgcn_readfirstlane(__float_as_uint(q[0].signs[3]))),
                           __uint_as_float(__builtin_amdgcn_readfirstlane(__float_as_uint(q[1].signs[3])))};
                asm("v_pk_fma_f32 %0, %1, %2, 0" : "=v"(fixed) : "v"(raw), "s"(scale));
                asm("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(both_rows) : "v"(fixed[0]), "v"(fixed[1]));
                // Keep one wave-local byte offset for both row bases.
                // Prevent the scheduler from advancing two 64-bit vector pointers.
                if constexpr (next_page) stage_k(i + 1);
                // Both row bases and byte_col are BF16 aligned. Address
                // them in bytes to avoid a shift back to element indices.
                using GlobalByte = unsigned char __attribute__((address_space(1)));
                *reinterpret_cast<GlobalOutput*>(reinterpret_cast<GlobalByte*>(out0) + byte_col) = both_rows;
                *reinterpret_cast<GlobalOutput*>(reinterpret_cast<GlobalByte*>(out1) + byte_col) = both_rows >> 16;
                if constexpr (next_page) {
                    // Retire both address uses before reusing the offset VGPR.
                    asm volatile("v_add_u32 %0, %1, %0" : "+v"(byte_col) : "s"(2u * Waves * 64) : "memory");
                }
            };
            // Peel the final page to avoid loading any extra K data.
#pragma unroll 1
            for (int i = 0; i < PagesPerWave - 1; ++i)
                score_pair(i, std::true_type{});
            score_pair(PagesPerWave - 1, std::false_type{});
            return;
        }
    }

    // This wave has no visible tokens. The Q scale barrier is complete.
    if (first * 64 >= reach) {
#pragma unroll 1
        for (int i = 0; i < PagesPerWave; ++i) {
            const int col = (first + i * Waves) * 64 + lane;
            if (col >= a.width) break;
#pragma unroll
            for (int r = 0; r < SharedRows; ++r)
                a.out[(row + r) * a.out_stride + col] = 0xff80u;
        }
        return;
    }
    // Tail and out-of-range K pages reuse the resident Q scale slot.
    // Compensate on the weights before the FMA. The scalar fallback
    // reads the original, unmodified tensors. Even with the smallest
    // standard K scale (65), the shifted QK grid is at least 2^-120.
#pragma unroll
    for (int r = 0; r < SharedRows; ++r) {
        float w = from_bf16(a.weights[(row + r) * a.w_stride + lane]);
        if (mode[r] == PackedRelu) w *= 0x1p32f;
        q[r] = load_query<Banked>(a.q + (row + r) * Heads * 64, w, lane);
    }
#endif
#pragma unroll 1
    for (int i = 0; i < PagesPerWave; ++i) {
        const int logical = first + i * Waves, base = logical * 64, col = base + lane;
        if (base >= a.width) break;
        const int id = __builtin_amdgcn_readlane(page_id, i);
        const uint8_t* page = base < reach && id >= 0 && id < a.pages
            ? a.kv + id * a.page_stride : nullptr;
#if defined(__gfx946__)
        Key k;
        bool bad_k = false;
        if (page) {
            const unsigned word = reinterpret_cast<const unsigned*>(page + 4096)[lane];
            uintx4 tiles[4];
            load_four<Banked>(page, lane, tiles);
            bad_k = __ballot(col < reach && !mmac_range(word)) != 0;
            upload(&scratch[wave][lane], word, wave + QSlots);
#pragma unroll
            for (int t = 0; t < 4; ++t)
                split_tile(tiles[t], k.lo[t], k.hi[t]);
        }
#endif
#pragma unroll
        for (int r = 0; r < SharedRows; ++r) {
            float score = 0.f;
            if (page && base < visible[r]) {
#if defined(__gfx946__)
                if (!bad_k && mode[r] != Scalar)
                    score = page_score<Banked>(q[r], k, wave, r);
                else
#endif
                    score = scalar_score<Banked>(a, row + r, page, lane);
            }
            // Keep all lanes active for scaled MMAC, even in a partial tile.
            if (col < a.width)
                a.out[(row + r) * a.out_stride + col] = col < visible[r] ? to_bf16(score) : 0xff80u;
        }
    }
}


// The scale-buffer attribute requires a non-dependent integer constant.
template<bool Banked>
__global__ __launch_bounds__(64 * kWaves)
#if defined(__gfx946__)
__attribute__((hcu_scale_buffer_size(QSlots + kWaves)))
#endif
void verify_pages(VerifyArgs a) {
    verify_pages_impl<Banked, kWaves>(a);
}

constexpr int WideWaves = 8;
__global__ __launch_bounds__(64 * WideWaves)
#if defined(__gfx946__)
__attribute__((hcu_scale_buffer_size(QSlots + WideWaves)))
#endif
void verify_pages_wide(VerifyArgs a) {
    verify_pages_impl<true, WideWaves>(a);
}

static torch::Tensor launch(const torch::Tensor& q, const torch::Tensor& sf,
        const torch::Tensor& kv, const torch::Tensor& w, const torch::Tensor& lens,
        const torch::Tensor& table, int64_t width, const std::optional<torch::Tensor>& output) {
    const auto b = q.size(0), rows = b * Rows;
    TORCH_CHECK(b <= 65535 && q.size(2) == Heads, "FP4 verify requires q [B,6,64,64], B <= 65535");
    TORCH_CHECK(sf.device() == q.device() && sf.is_contiguous() &&
                ((sf.scalar_type() == at::kShort && sf.sizes() == at::IntArrayRef({b, Rows, Heads, 2})) ||
                 (sf.scalar_type() == at::kInt && sf.sizes() == at::IntArrayRef({b, Rows, Heads}))) &&
                reinterpret_cast<uintptr_t>(sf.data_ptr()) % 4 == 0,
                "FP4 verify requires contiguous 4-byte aligned q_sf int16 [B,6,64,2] or int32 [B,6,64]");
    TORCH_CHECK(kv.stride(0) >= 64 * 68, "FP4 verify requires non-overlapping pages");
    TORCH_CHECK(w.device() == q.device() && w.scalar_type() == at::kBFloat16 &&
                w.sizes() == at::IntArrayRef({rows, Heads}) && w.stride(1) == 1,
                "FP4 verify requires BF16 weights [6B,64] with contiguous heads");
    TORCH_CHECK(lens.device() == q.device() && lens.scalar_type() == at::kInt &&
                lens.dim() == 1 && lens.numel() == rows && lens.is_contiguous(),
                "FP4 verify requires int32 lengths [6B]");
    TORCH_CHECK(table.device() == q.device() && table.scalar_type() == at::kInt &&
                table.dim() == 2 && table.size(0) == b && table.stride(1) == 1 &&
                width >= 0 && width <= INT_MAX - PagesPerBlock * 64 && table.size(1) >= (width + 63) / 64,
                "FP4 verify requires int32 table [B,ceil(width/64)] covering the output");
    const at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(q.device());
    auto out = output ? *output : torch::empty({rows, width}, q.options().dtype(at::kBFloat16));
    TORCH_CHECK(out.device() == q.device() && out.scalar_type() == at::kBFloat16 &&
                out.sizes() == at::IntArrayRef({rows, width}) && out.stride(1) == 1 && out.stride(0) >= width,
                "FP4 verify requires BF16 out [6B,width] with non-overlapping rows");
    if (!rows || !width) return out;
    if (output) {
        for (const auto* input : {&q, &sf, &kv, &w, &lens, &table})
            at::assert_no_overlap(out, *input);
    }
    const VerifyArgs args{reinterpret_cast<const uint8_t*>(q.data_ptr()),
        reinterpret_cast<const unsigned*>(sf.data_ptr()), kv.data_ptr<uint8_t>(),
        reinterpret_cast<const uint16_t*>(w.data_ptr()), lens.data_ptr<int>(), table.data_ptr<int>(),
        reinterpret_cast<uint16_t*>(out.data_ptr()), kv.stride(0), table.stride(0), w.stride(0),
        out.stride(0), kv.size(0), static_cast<int>(width)};
    constexpr int span = PagesPerBlock * 64;
    // Group row pairs of the same request next to each other for K reuse.
    dim3 grid(b * Groups, (width + span - 1) / span);
    // Enable the raw 48-bit descriptors only when payloads occupy whole
    // cache lines separate from scales and non-payload tensor storage.
    constexpr uintptr_t limit = uintptr_t{1} << 48;
    const auto q_base = reinterpret_cast<uintptr_t>(args.q);
    const auto k_base = reinterpret_cast<uintptr_t>(args.kv);
    bool banked = ((q_base | k_base | static_cast<uintptr_t>(args.page_stride)) & 255u) == 0 &&
                  q_base < limit && k_base < limit && q.nbytes() <= limit - q_base &&
                  (!args.pages || (limit - k_base >= 4352u &&
                   static_cast<uint64_t>(args.pages - 1) <= (limit - k_base - 4352u) / args.page_stride)) &&
                  !q.is_alias_of(kv);
    for (const auto* other : {&sf, &w, &lens, &table})
        banked = banked && !q.is_alias_of(*other) && !kv.is_alias_of(*other);
    if (output) banked = banked && !q.is_alias_of(out) && !kv.is_alias_of(out);
    // Amortize Q setup when full tiles provide enough parallel work. Keep
    // the smaller blocks for short grids and for tails longer than one page.
    constexpr int wide_span = WideWaves * PagesPerWave * 64;
    const bool wide = width <= INT_MAX - wide_span && width % wide_span <= 64 &&
                      (width / wide_span) * b * Groups >= 192;
    if (banked && wide) {
        dim3 wide_grid(b * Groups, (width + wide_span - 1) / wide_span);
        lightop::multidie::launch<>(verify_pages_wide, wide_grid, WideWaves * 64, 0,
                                    at::hip::getCurrentHIPStream(), args);
    } else if (banked)
        lightop::multidie::launch<>(verify_pages<true>, grid, 256, 0, at::hip::getCurrentHIPStream(), args);
    else
        lightop::multidie::launch<>(verify_pages<false>, grid, 256, 0, at::hip::getCurrentHIPStream(), args);
    TORCH_CHECK(hipGetLastError() == hipSuccess, "FP4 verify launch failed");
    return out;
}
}  // namespace verify_fp4
