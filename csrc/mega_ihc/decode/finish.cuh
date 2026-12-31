// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

namespace decode_epilogue {

constexpr int Splits = 56;
constexpr int Vectors = H / 8;
constexpr int Waves = FinishThreads / 64;
static_assert(FinishThreads == 448 && Vectors == 2 * FinishThreads && Waves == 7);
static_assert(Block == 32 && H / Block == 224);

// Cross the two halves of a wave first. Once both halves of each
// 16-lane group agree, rotating by four supplies the XOR-4 partner.
__device__ __forceinline__ float wave_sum(float x, int t) {
#if __has_builtin(__builtin_amdgcn_ds_bpermute)
  x += __int_as_float(__builtin_amdgcn_ds_bpermute(((t & 63) ^ 32) << 2,
                                                   __float_as_int(x)));
#else
  x += __shfl_xor(x, 32, 64);
#endif
#if __has_builtin(__builtin_amdgcn_mov_dpp) && __has_builtin(__builtin_amdgcn_ds_swizzle)
  x += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), 0x401f));
  x += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(x), 0x128, 15, 15, true));
  x += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(x), 0x124, 15, 15, true));
  return sum_group<4>(x);
#else
  return sum_group<32>(x);
#endif
}

template <int Distance>
__device__ __forceinline__ float exchange(float x) {
#if __has_builtin(__builtin_amdgcn_mov_dpp)
  constexpr int op = Distance == 8 ? 0x128 : Distance == 4 ? 0x124 :
                     Distance == 2 ? 0x4e : 0xb1;
  return __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(x), op, 15, 15, true));
#else
  return __shfl_xor(x, Distance, 16);
#endif
}

// For a gate stored in 56 consecutive FP32 slots, lanes 0..13 own four
// splits each. The remaining two lanes supply zeros to the same tree.
__device__ __forceinline__ float reduce_gate(F4 f) {
#pragma clang fp contract(off)
  F4 tail;
#pragma unroll
  for (int i = 0; i < 4; ++i)
    tail[i] = exchange<8>(f[i]);
  F4 v = f + tail;
  float gate = (v[0] + v[2]) + (v[1] + v[3]);
  gate += exchange<4>(gate);
  gate += exchange<2>(gate);
  gate += exchange<1>(gate);
  return gate;
}

// Paired layout: each float4 contains (pre, post) for two consecutive
// splits. Even and odd lanes reduce the two gates independently.
__device__ __forceinline__ float reduce_gate_pair(F4 lo, F4 hi, int lane) {
#pragma clang fp contract(off)
  const F4 v = lo + hi;
  const bool high = (lane & 1) != 0;
  const float x0 = high ? v[1] : v[0], x1 = high ? v[3] : v[2];
  const float y0 = high ? v[0] : v[1], y1 = high ? v[2] : v[3];
  float sum = (x0 + exchange<1>(y0)) + (x1 + exchange<1>(y1));
#if __has_builtin(__builtin_amdgcn_ds_swizzle) && __has_builtin(__builtin_amdgcn_mov_dpp)
  sum += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(sum), 0x201f));
  sum += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(sum), 0x101f));
#else
  sum += __shfl_xor(sum, 8, 16);
  sum += __shfl_xor(sum, 4, 16);
#endif
  sum += exchange<2>(sum);
  return sum;
}

// Each lane reads two stripes of eight BF16 elements from four residual
// streams. Round each FP32 product before adding the next stream.
template <int Prefetched>
__device__ __forceinline__ void mix(const B8* z, int t, const float* pre,
                                    B8 (&data)[2][4], B8 (&y)[2], float* energy) {
#pragma clang fp contract(off)
  using decode_reduction::square_pair;
  float norm = 0.f;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    F4 lo = {}, hi = {};
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const F4 gain = {pre[r], pre[r], pre[r], pre[r]};
      const B8 val = data[i][r];
      lo += widen(val.lo) * gain;
      hi += widen(val.hi) * gain;
      if (i == 0 && r + Prefetched < 4)
        data[1][r + Prefetched] = z[t + FinishThreads + (r + Prefetched) * Vectors];
    }
    // RMSNorm consumes the rounded BF16 iHC Pre result.
    y[i].lo = round4(lo);
    y[i].hi = round4(hi);
    const float a = square_pair(y[i].lo.lo) + square_pair(y[i].hi.lo);
    const float b = square_pair(y[i].lo.hi) + square_pair(y[i].hi.hi);
    norm += a + b;
  }
  norm = wave_sum(norm, t);
  if ((t & 63) == 0)
    energy[t / 64] = norm;
  // Only the seven LDS wave sums cross this barrier.
  decode_reduction::exchange_lds<true>();
}

// Compare sign-cleared BF16 pairs as unsigned values.
__device__ __forceinline__ B2 max_pair(B2 a, B2 b) {
#if __has_builtin(__builtin_elementwise_max)
  return __builtin_elementwise_max(a, b);
#else
  return a > b ? a : b;
#endif
}

__device__ __forceinline__ unsigned peak_words(B8 v) {
  U4 bits = __builtin_bit_cast(U4, v);
  B2 a[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    unsigned pair = bits[i] & 0x7fff7fffu;
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_hcu_cvt_f32_bf16)
    asm("" : "+v"(pair));
#endif
    a[i] = __builtin_bit_cast(B2, pair);
  }
  const B2 peak = max_pair(max_pair(a[0], a[1]), max_pair(a[2], a[3]));
  return peak[0] > peak[1] ? peak[0] : peak[1];
}

template <int Distance>
__device__ __forceinline__ unsigned scale_neighbor(unsigned e) {
#if __has_builtin(__builtin_amdgcn_mov_dpp) && __has_builtin(__builtin_amdgcn_ds_swizzle)
  if constexpr (Distance <= 2)
    return __builtin_amdgcn_mov_dpp(e, Distance == 1 ? 0xb1 : 0x4e, 15, 15, true);
  else
    return __builtin_amdgcn_ds_swizzle(e, (Distance << 10) | 31);
#else
  return __shfl_xor(e, Distance, 32);
#endif
}

// A quad reads the seven wave sums, zero-padding the last slot.
// Four adjacent lanes share one E8M0 exponent for each 32-element block.
__device__ __forceinline__ void norm_quant(const Args& p, int row, int t, const float* energy,
                                          const B8 (&y)[2], const B8 (&gamma)[2]) {
#pragma clang fp contract(off)
  const int lane = t & 3;
  float x = energy[lane];
  const float tail = energy[4 + (lane < 3 ? lane : 0)];
  x += lane < 3 ? tail : 0.f;
  const float inv = rsqrtf(sum_group<4>(x) * (1.f / H) + p.norm_eps);
  const F4 inv4 = {inv, inv, inv, inv};
  unsigned codes[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int dst = row * Vectors + t + i * FinishThreads;
    B8 v;
    v.lo = round4(widen(y[i].lo) * inv4 * widen(gamma[i].lo));
    v.hi = round4(widen(y[i].hi) * inv4 * widen(gamma[i].hi));
    store_output(p.y + dst, v);

    unsigned peak = peak_words(v);
    unsigned other = scale_neighbor<2>(peak);
    peak = peak > other ? peak : other;
    other = scale_neighbor<1>(peak);
    peak = peak > other ? peak : other;
    int e = scale_byte(peak);
    using U2 = uint32_t __attribute__((ext_vector_type(2)));
    store_output(reinterpret_cast<U2*>(p.q) + dst, U2{quant4(v.lo, e), quant4(v.hi, e)});
    codes[i] = static_cast<unsigned>(e);
  }
  // Merge four consecutive scale bytes per stripe into each aligned store.
  unsigned pair = codes[0] | (codes[1] << 16);
  pair |= scale_neighbor<4>(pair) << 8;
  unsigned next = scale_neighbor<8>(pair);
  if (t % 16 == 0) {
    auto* words = reinterpret_cast<uint32_t*>(p.s + row * (H / Block));
    words[t / 16] = (pair & 0xffffu) | (next << 16);
    words[t / 16 + H / (8 * Block)] = (pair >> 16) | (next & 0xffff0000u);
  }
}

// Interleave the two 16-row tiles in each 32-token group at M=96.
// All smaller batches take the linear ordering, including partial tiles.
// Wave zero reduces the four pre gates and the gate RMS, wave one the
// four post gates. Delay post sigmoid until the final cross-wave handoff.
template <bool Interleave>
__global__ __launch_bounds__(FinishThreads) void finish_rows(Args p) {
#pragma clang fp contract(off)
  const int block = blockIdx.x;
  const int row = Interleave ? (block & ~31) + ((block & 1) << 4) + ((block & 31) >> 1)
                             : block;
  const int t = threadIdx.x, wave = t >> 6, lane = t & 63, k = t & 15;
  const bool post = wave == 1, reader = wave == 0 || post;
  const int g = (post ? 4 : 0) + lane / 16;
  const bool owner = reader && k == 0;
  __shared__ F4 gates;
  __shared__ float inv_gate, energy[Waves];
  float* pre = reinterpret_cast<float*>(&gates);

  float coeff = 0.f, bias = 0.f;
  if (owner) {
    coeff = p.scale[g / 4];
    bias = p.base[g];
  }
  const float* scratch = p.partial + row * (9 * Splits);
  F4 part = {};
  if (reader && k < Splits / 4)
    part = reinterpret_cast<const F4*>(scratch)[g * (Splits / 4) + k];
  float square = t < Splits ? scratch[8 * Splits + t] : 0.f;

  const auto* z = reinterpret_cast<const B8*>(p.updated) + row * (K / 8);
  B8 data[2][4], y[2], gamma[2];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    data[0][r] = z[t + r * Vectors];
    if (r < 2)
      data[1][r] = z[t + FinishThreads + r * Vectors];
  }
#pragma unroll
  for (int i = 0; i < 2; ++i)
    gamma[i] = p.rms[t + i * FinishThreads];

  float gate = 0.f;
  if (reader)
    gate = reduce_gate(part);
  if (wave == 0)
    square = wave_sum(square, t);
  if (wave == 0 && owner) {
    const float inv = rsqrtf(square * (1.f / K) + p.rms_eps);
    if (t == 0)
      inv_gate = inv;
    pre[g] = gate_sigmoid(gate * inv * coeff + bias) + p.hc_eps;
  }
  // Only pre[] and inv_gate pass between waves here, both through LDS.
  decode_reduction::exchange_lds<true>();
  mix<2>(z, t, pre, data, y, energy);
  if (owner && post)
    p.gate[row * 4 + g - 4] = gate_sigmoid(gate * inv_gate * coeff + bias) * p.post_mult;
  norm_quant(p, row, t, energy, y, gamma);
}

// M=384. Four waves each reduce one (pre, post) pair from [M,4,56,2].
// Wave four reduces the [M,56] energy. All seven waves load residuals and
// participate in the final mix, normalization and blockwise quantization.
__global__ __launch_bounds__(FinishThreads) void finish_pairs(Args p) {
#pragma clang fp contract(off)
  const int block = blockIdx.x;
  const int row = (block % 12) * 32 + block / 12;
  const int t = threadIdx.x, wave = t >> 6, lane = t & 63;
  // Lanes 0 and 1 own the pre and post roots of the paired reduction.
  constexpr int PostLane = 1;
  const bool owner = wave < 4 && (lane == 0 || lane == PostLane);
  __shared__ float pre[4], inv_gate, energy[Waves];
  float coeff = 0.f, bias = 0.f;
  if (owner) {
    coeff = p.scale[lane != 0];
    bias = p.base[wave + (lane != 0 ? 4 : 0)];
  }
  F4 lo = {}, hi = {};
  float square = 0.f;
  if (wave < 4) {
    const auto* stats = reinterpret_cast<const F4*>(p.partial);
    const int idx = (row * 4 + wave) * (Splits / 2) + lane;
    if (lane < 16)
      lo = stats[idx];
    if (lane < Splits / 2 - 16)
      hi = stats[idx + 16];
  } else if (wave == 4 && lane < Splits) {
    square = p.partial[(p.rows * 8 + row) * Splits + lane];
  }
  const auto* z = reinterpret_cast<const B8*>(p.updated) + row * (K / 8);
  B8 data[2][4], y[2], gamma[2];
#pragma unroll
  for (int r = 0; r < 4; ++r)
    data[0][r] = z[t + r * Vectors];

  float gate = 0.f;
  if (wave < 4) {
    gate = reduce_gate_pair(lo, hi, lane);
  } else if (wave == 4) {
    square = wave_sum(square, lane);
    if (!lane)
      inv_gate = rsqrtf(square * (1.f / K) + p.rms_eps);
  }
  decode_reduction::exchange_lds<true>();
  if (owner) {
    const float w = gate_sigmoid(gate * inv_gate * coeff + bias);
    if (!lane)
      pre[wave] = w + p.hc_eps;
    else
      gate = w * p.post_mult;
  }
  gamma[0] = p.rms[t];
  gamma[1] = p.rms[t + FinishThreads];
  decode_reduction::exchange_lds<true>();
  mix<0>(z, t, pre, data, y, energy);
  if (wave < 4 && lane == PostLane)
    p.gate[row * 4 + wave] = gate;
  norm_quant(p, row, t, energy, y, gamma);
}

inline void launch(Args p, hipStream_t stream) {
  if (p.rows == 384)
    finish_pairs<<<384, FinishThreads, 0, stream>>>(p);
  else if (p.rows == 96)
    finish_rows<true><<<96, FinishThreads, 0, stream>>>(p);
  else
    finish_rows<false><<<p.rows, FinishThreads, 0, stream>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace decode_epilogue
