// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

namespace decode_projection {

// Project 128 features per stream for one or two 16-token tiles.
// A lane reads eight BF16 values. Each half feeds one MMAC K fragment.
constexpr int Splits = H / 128;
static_assert(H == 7168 && K == 4 * H && Splits == 56);
static_assert(sizeof(B4) == 8 && sizeof(B8) == 16 && sizeof(F4) == 16);
static_assert(384ull * K * sizeof(uint16_t) < (1ull << 32));

// Keep independent VMEM, VALU and MMAC groups in order during scheduling.
// Only the explicit LDS barriers below synchronize the four waves.
__device__ __forceinline__ void issue_boundary() {
#if __has_builtin(__builtin_amdgcn_sched_barrier)
  __builtin_amdgcn_sched_barrier(0);
#endif
}

template <class T>
__device__ __forceinline__ T load(const void* base, unsigned index) {
  const unsigned byte = index * unsigned(sizeof(T));
  return *reinterpret_cast<const T*>(static_cast<const uint8_t*>(base) + byte);
}

struct Panel {
  B4 x, shared, v[4];
};

struct Weights {
  B4 lo[4], hi[4];
};

// Packed [K/4, 16, 4]. Each half of a B8 uses a distinct row of 16 B4s.
__device__ __forceinline__ Weights load_weights(
    const Args& p, unsigned k8, unsigned col) {
  Weights w;
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const unsigned index = (s * (H / 8u) + k8) * 32u + col;
    w.lo[s] = load<B4>(p.packed, index);
    w.hi[s] = load<B4>(p.packed, index + 16u);
  }
  return w;
}

template <bool Shared>
__device__ __forceinline__ F4 load_residual(
    const Args& p, unsigned token, unsigned k8, Panel& a, Panel& b) {
  const unsigned idx = token * (H / 8u) + k8;
  const unsigned dst = token * (K / 8u) + k8;
  const B8 x = load<B8>(p.x, idx);
  const F4 gates = load<F4>(p.post, token);
  a.x = x.lo;
  b.x = x.hi;
  if constexpr (Shared) {
    const B8 shared = load<B8>(p.shared, idx);
    a.shared = shared.lo;
    b.shared = shared.hi;
  }
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const B8 v = load<B8>(p.residual, dst + s * (H / 8u));
    a.v[s] = v.lo;
    b.v[s] = v.hi;
  }
  return gates;
}

__device__ __forceinline__ B8 pair(B4 lo, B4 hi) {
  B8 value;
  value.lo = lo;
  value.hi = hi;
  return value;
}

__device__ __forceinline__ void save_updated(
    const Args& p, unsigned dst, const Panel& a, const Panel& b) {
#pragma unroll
  for (unsigned s = 0; s < 4; ++s) {
    unsigned byte = (dst + s * (H / 8u)) * 16u;
    asm("" : "+v"(byte));
    auto* address = reinterpret_cast<uint8_t*>(p.updated) + byte;
    store_output(reinterpret_cast<B8*>(address), pair(a.v[s], b.v[s]));
  }
}

template <bool Shared>
__device__ __forceinline__ F4 merge_input(const Args& p, const Panel& in) {
#pragma clang fp contract(off)
  // Match the two separate FP32 operations before the BF16 rounding.
  if constexpr (Shared) {
    const F4 alpha = {p.alpha, p.alpha, p.alpha, p.alpha};
    return widen(round4(widen(in.x) * alpha + widen(in.shared)));
  } else {
    return widen(in.x);
  }
}

__device__ __forceinline__ B4 write_gate(B4 old, F4 x, float gate) {
#pragma clang fp contract(off)
  // Fusing the multiply into the add leaves a nonzero residual on cancellation.
  return round4(x * F4{gate, gate, gate, gate} + widen(old));
}

// Each masked BF16 magnitude fits in 15 bits. Adding 0x3aff sets its
// high bit exactly when the magnitude exceeds 0x4500 (2048).
__device__ __forceinline__ unsigned cap_mask(B4 v) {
  const unsigned a = __builtin_bit_cast(unsigned, v.lo) & 0x7fff7fffu;
  const unsigned b = __builtin_bit_cast(unsigned, v.hi) & 0x7fff7fffu;
  return ((a + 0x3aff3affu) | (b + 0x3aff3affu)) & 0x80008000u;
}

__device__ __forceinline__ float norm(B4 v) {
  return decode_reduction::square_pair(v.lo) + decode_reduction::square_pair(v.hi);
}

// The next BF16 magnitude above 2048 is 2064. The sum of squares can
// safely reject the entire group if it does not exceed 2048 squared.
// The gate RMS still uses the original ordered sum after clamping.
template <bool Clamp>
__device__ __forceinline__ void guarded_post(
    Panel& a, Panel& b, F4 xa, F4 xb, F4 gates, float (&energy)[2][4]) {
  float total[4] = {};
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    a.v[s] = write_gate(a.v[s], xa, gates[s]);
    b.v[s] = write_gate(b.v[s], xb, gates[s]);
    energy[0][s] = norm(a.v[s]);
    energy[1][s] = norm(b.v[s]);
    if constexpr (Clamp)
      total[s] = energy[0][s] + energy[1][s];
  }
  if constexpr (!Clamp)
    return;
  if (__builtin_expect(!(((total[0] + total[1]) + (total[2] + total[3])) <= 0x1p22f), 0)) {
    // Eight rotations keep the cold tanh path compact and restore lane order.
#pragma clang loop unroll(disable)
    for (int i = 0; i < 8; ++i) {
      B4 x = a.v[0];
      if (cap_mask(x))
        x = soft_cap(x);
#pragma unroll
      for (int s = 0; s < 3; ++s) {
        a.v[s] = b.v[s];
        b.v[s] = a.v[s + 1];
      }
      a.v[3] = b.v[3];
      b.v[3] = x;
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      energy[0][s] = norm(a.v[s]);
      energy[1][s] = norm(b.v[s]);
    }
  }
}

__device__ __forceinline__ void put_stat(float* base, unsigned index, float value) {
  unsigned byte = index * unsigned(sizeof(float));
  asm("" : "+v"(byte));
  *reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(base) + byte) = value;
}

namespace single_tile {

using Plane = B8[4][16][16];
static_assert(sizeof(Plane) == 16384);

// Stage one eight-element fragment from each residual stream. XOR the
// token index with the K vector so consumers can read across tokens.
template <bool Shared, bool Clamp, bool Tail>
__device__ __forceinline__ void produce(
    const Args& p, Plane& plane, int first, int split, int row, int k) {
#pragma clang fp contract(off)
  const unsigned token = first + row;
  if constexpr (Tail) {
    // Every MMAC reads 16 tokens. Populate the unused LDS slots, but never
    // touch the input, output or partial tensors for a padded row.
    if (token >= static_cast<unsigned>(p.rows)) {
#pragma unroll
      for (int s = 0; s < 4; ++s)
        plane[s][k][row ^ k] = B8{};
      return;
    }
  }
  const unsigned k8 = split * 16 + k;
  const unsigned dst = token * (K / 8u) + k8;
  Panel a, b;
  const F4 gates = load_residual<Shared>(p, token, k8, a, b);
  float e[2][4];
  guarded_post<Clamp>(a, b, merge_input<Shared>(p, a), merge_input<Shared>(p, b), gates, e);
#pragma unroll
  for (int s = 0; s < 4; ++s)
    plane[s][k][row ^ k] = pair(a.v[s], b.v[s]);
  save_updated(p, dst, a, b);
  float sq = 0.f;
#pragma unroll
  for (int half = 0; half < 2; ++half) {
#pragma unroll
    for (int s = 0; s < 4; ++s)
      sq += e[half][s];
  }
  // The 16 lanes of a row already belong to a single producer wave.
  // Publish its energy here, without staging it for a second LDS read.
  sq = decode_reduction::row16_energy<true>(sq);
  if (k == 0)
    put_stat(p.partial, (token * 9 + 8) * Splits + split, 0.f + sq);
}

__device__ __forceinline__ Weights fetch(const Args& p, int split, int panel, int lane) {
  return load_weights(p, split * 16 + panel * 4 + lane / 16, lane % 16);
}

__device__ __forceinline__ F2 consume(
    const Plane& plane, const Weights& w, int panel, int lane) {
  const int k = panel * 4 + lane / 16;
  const int slot = (lane % 16) ^ k;
  B8 v[4];
#pragma unroll
  for (int s = 0; s < 4; ++s)
    v[s] = plane[s][k][slot];
  F4 acc[2] = {};
#pragma unroll
  for (int s = 0; s < 4; ++s)
    acc[s % 2] = Bf16x2::dot(v[s].lo, w.lo[s], acc[s % 2]);
#pragma unroll
  for (int s = 0; s < 4; ++s)
    acc[s % 2] = Bf16x2::dot(v[s].hi, w.hi[s], acc[s % 2]);
  return Bf16x2::gates(acc[0] + acc[1]);
}

}  // namespace single_tile

// One 16-row tile per CTA. The 96-row grid has six complete tiles.
// Smaller batches use a common masked grid. Waves 0 and 1 update the
// residuals and reduce the row energies.
// Waves 2 and 3 each consume two adjacent panels, preserving (0+1)+(2+3).
template <bool Shared, bool Clamp, bool Tail>
__global__ __launch_bounds__(256) void post_project_16(Args p) {
#pragma clang fp contract(off)
  const int wave = threadIdx.x / 64, lane = threadIdx.x % 64;
  const int split = Tail ? blockIdx.y : blockIdx.x / 6;
  const int first = (Tail ? blockIdx.x : blockIdx.x % 6) * 16;
  __shared__ single_tile::Plane plane;
  __shared__ F2 sums[2][64];
  Weights w;
  if (wave < 2) {
#pragma clang loop unroll(disable)
    for (int pass = 0; pass < 2; ++pass) {
      const int row = (pass * 2 + wave) * 4 + lane / 16;
      single_tile::produce<Shared, Clamp, Tail>(p, plane, first, split, row, lane % 16);
    }
  } else {
    w = single_tile::fetch(p, split, (wave - 2) * 2, lane);
    issue_boundary();
  }
  decode_reduction::exchange_lds<true>();
  if (wave >= 2) {
    const int panel = (wave - 2) * 2;
    const Weights next = single_tile::fetch(p, split, panel + 1, lane);
    issue_boundary();
    const F2 lo = single_tile::consume(plane, w, panel, lane);
    const F2 hi = single_tile::consume(plane, next, panel + 1, lane);
    sums[wave - 2][lane] = lo + hi;
  }
  decode_reduction::exchange_lds<true>();
  if (wave == 2) {
    const int token = first + lane % 16, g = lane / 16;
    if constexpr (Tail) {
      if (token >= p.rows)
        return;
    }
    const F2 v = sums[0][lane] + sums[1][lane];
    put_stat(p.partial, (token * 9 + g) * Splits + split, 0.f + v[0]);
    put_stat(p.partial, (token * 9 + 4 + g) * Splits + split, 0.f + v[1]);
  }
}

// M=384. Each CTA reuses its packed weight panel across two 16-token
// tiles. The four waves each consume one quarter of the transposed K tile.
template <bool Shared, bool Clamp>
__global__ __launch_bounds__(256) void post_project_32(Args p) {
#pragma clang fp contract(off)
  // Make the row group the fastest varying grid index in both kernels.
  const int split = blockIdx.x / 12, first = (blockIdx.x % 12) * 32;
  const int t = threadIdx.x, wave = t / 64, row = t / 16, col = t % 16;
  const int g = row % 4;
  __shared__ F2 projected[4][4][16];
  __shared__ B8 plane[4][4][64];
  const Weights w = load_weights(p, split * 16 + row, col);

#pragma clang loop unroll(disable)
  for (int tile = 0; tile < 2; ++tile) {
    const int base = first + tile * 16, token = base + row;
    const unsigned k8 = split * 16 + col;
    const unsigned dst = token * (K / 8u) + k8;
    Panel a, b;
    const F4 gates = load_residual<Shared>(p, token, k8, a, b);
    float energy[2][4];
    guarded_post<Clamp>(a, b, merge_input<Shared>(p, a), merge_input<Shared>(p, b),
                        gates, energy);

    // The symmetric XOR slot lets each wave read a contiguous LDS plane
    // for each stream while the producer lanes load consecutive vectors.
    const int slot = row ^ col;
#pragma unroll
    for (int s = 0; s < 4; ++s)
      plane[col / 4][s][(col % 4) * 16 + slot] = pair(a.v[s], b.v[s]);
    save_updated(p, dst, a, b);
    // Fold the energy in the original low-then-high order before the
    // LDS exchange so the eight values need not stay live through MMAC.
    float sq = 0.f;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
      for (int s = 0; s < 4; ++s)
        sq += energy[half][s];
    }
    decode_reduction::exchange_lds<true>();

    B4 lo[4], hi[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const B8 v = plane[wave][s][g * 16 + slot];
      lo[s] = v.lo;
      hi[s] = v.hi;
    }
    F4 acc[2] = {};
#pragma unroll
    for (int s = 0; s < 4; ++s)
      acc[s % 2] = Bf16x2::dot(lo[s], w.lo[s], acc[s % 2]);
#pragma unroll
    for (int s = 0; s < 4; ++s)
      acc[s % 2] = Bf16x2::dot(hi[s], w.hi[s], acc[s % 2]);
    projected[wave][g][col] = Bf16x2::gates(acc[0] + acc[1]);
    sq = decode_reduction::row16_energy<true>(sq);
    if (col == 0)
      put_stat(p.partial, (p.rows * 8 + token) * Splits + split, sq);
    decode_reduction::exchange_lds<true>();

    // Store [M,4,56,2] pre/post pairs before the [M,56] energy region.
    // The next tile can reuse plane immediately. Its first barrier protects
    // projected until wave zero has read all four partial gate pairs.
    if (wave == 0) {
      const F2 sum = (projected[0][g][col] + projected[1][g][col]) +
                     (projected[2][g][col] + projected[3][g][col]);
      reinterpret_cast<F2*>(p.partial)[((base + col) * 4 + g) * Splits + split] = sum;
    }
  }
}

template <bool Shared, bool Clamp>
inline void launch(Args p, hipStream_t stream) {
  if (p.rows == 384) {
    post_project_32<Shared, Clamp><<<12 * Splits, 256, 0, stream>>>(p);
  } else if (p.rows == 96) {
    post_project_16<Shared, Clamp, false><<<6 * Splits, 256, 0, stream>>>(p);
  } else {
    const dim3 grid((p.rows + 15) / 16, Splits);
    post_project_16<Shared, Clamp, true><<<grid, 256, 0, stream>>>(p);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <bool Shared>
inline void launch(Args p, bool clamp, hipStream_t stream) {
  if (clamp)
    launch<Shared, true>(p, stream);
  else
    launch<Shared, false>(p, stream);
}

}  // namespace decode_projection
