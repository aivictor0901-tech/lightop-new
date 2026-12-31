// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <hip/hip_runtime.h>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <climits>
#include <cmath>
#include <cstdint>

#include "mega_ihc/mega_ihc.h"
#include <c10/util/Float8_e4m3fn.h>

namespace lightop::ihc {
namespace {

constexpr int H = 7168, K = 4 * H, Block = 32;
constexpr int FinishThreads = H / 16;
static_assert(FinishThreads % 64 == 0);
using B2 = uint16_t __attribute__((ext_vector_type(2)));
using B4 = uint16_t __attribute__((ext_vector_type(4)));
using B8 = uint16_t __attribute__((ext_vector_type(8)));
using F2 = float __attribute__((ext_vector_type(2)));
using F4 = float __attribute__((ext_vector_type(4)));
using U4 = uint32_t __attribute__((ext_vector_type(4)));

struct Args {
  const B4 *x, *residual, *shared;
  const F4 *post;
  const float *scale, *base;
  const B8 *rms;
  const F4 *raw;
  const B4 *packed;
  B4 *updated;
  B8 *y;
  float *gate;
  U4 *q;
  uint8_t *s;
  float *partial;
  int rows;
  float alpha, rms_eps, hc_eps, post_mult, norm_eps;
};

__device__ __forceinline__ float fp(uint16_t b) {
  return __uint_as_float(unsigned(b) << 16);
}

__device__ __forceinline__ B2 round_pair(float x, float y) {
#if __has_builtin(__builtin_hcu_cvt_pk_bf16_f32)
  return __builtin_bit_cast(B2, __builtin_hcu_cvt_pk_bf16_f32(0, x, 0, y, false));
#else
  B2 b;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    unsigned u = __float_as_uint(i ? y : x);
    b[i] = (u & 0x7fffffffu) > 0x7f800000u
               ? 0x7fc0u
               : (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
  }
  return b;
#endif
}

__device__ __forceinline__ F4 widen(B4 b) {
  return F4{fp(b[0]), fp(b[1]), fp(b[2]), fp(b[3])};
}

__device__ __forceinline__ B4 round4(F4 v) {
  B4 b;
  b.lo = round_pair(v[0], v[1]);
  b.hi = round_pair(v[2], v[3]);
  return b;
}

// Same wave64 fragment layout for all four residual streams. LIT=LTS=0: lane 16*g+r
// accumulates row r and columns g, g+4, g+8, g+12.
__device__ __forceinline__ F4 mma(B4 a, B4 b, F4 c) {
  using I4 = short __attribute__((ext_vector_type(4)));
#if __has_builtin(__builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts)
  return __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(
      __builtin_bit_cast(I4, a), __builtin_bit_cast(I4, b), c, false, false);
#elif __has_builtin(__builtin_hcu_mmac_f32_16x16x16_bf16)
  return __builtin_hcu_mmac_f32_16x16x16_bf16(
      __builtin_bit_cast(I4, a), __builtin_bit_cast(I4, b), c);
#elif __has_builtin(__builtin_amdgcn_mmac_f32_16x16x16bf16)
  return __builtin_amdgcn_mmac_f32_16x16x16bf16(
      __builtin_bit_cast(I4, a), __builtin_bit_cast(I4, b), c);
#else
  // Toolchains without the BF16 builtin can evaluate the same fragments.
  const int lane = threadIdx.x % 64;
#pragma unroll 1
  for (int part = 0; part < 4; ++part) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float lhs = __shfl(fp(a[i]), 16 * part + lane % 16, 64);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float rhs = __shfl(fp(b[i]), 16 * part + lane / 16 + j * 4, 64);
        c[j] = fmaf(lhs, rhs, c[j]);
      }
    }
  }
  return c;
#endif
}

struct Bf16x2 {
  static __device__ __forceinline__ B4 load(const Args& p, int n, int k4) {
    if (p.packed)
      return p.packed[k4 * 16 + n];
    F4 v = p.raw[(n % 8) * (K / 4) + k4];
    B4 hi = round4(v);
    return n < 8 ? hi : round4(v - widen(hi));
  }

  static __device__ __forceinline__ F4 dot(B4 a, B4 w, F4 acc) {
    return mma(a, w, acc);
  }

  static __device__ __forceinline__ F2 gates(F4 v) {
    return v.lo + v.hi;
  }
};

__device__ __forceinline__ B4 soft_cap(B4 v) {
#pragma clang fp contract(off)
  F4 z = widen(v);
#pragma unroll
  for (int j = 0; j < 4; ++j)
    z[j] = 50000.f * tanhf(z[j] / 50000.f);
  return round4(z);
}

template <bool Clamp>
__device__ __forceinline__ B4 update(B4 old, F4 x, float post) {
#pragma clang fp contract(off)
  B4 out = round4(widen(old) + post * x);
  if constexpr (Clamp) {
    // For |BF16| <= 2048 the soft cap rounds back to its input.
    unsigned large = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      large |= (out[j] & 0x7fffu) > 0x4500u;
    if (large)
      out = soft_cap(out);
  }
  return out;
}

#include "mega_ihc/post_project.cuh"

// If a is the positive BF16 block maximum, ceil(log2(a / 448)) changes
// exponent only when the significand exceeds 1.75 (mantissa > 96).
// The floor is ceil(log2(1e-4 / 448)) + 127 = 105, including all-zero blocks.
__device__ __forceinline__ int scale_byte(unsigned peak) {
  int biased = int((peak + 31u) >> 7) - 8;
  return biased < 105 ? 105 : biased;
}

__device__ __forceinline__ uint32_t quant4(B4 v, int e) {
#if __has_builtin(__builtin_hcu_cvt_scale_pk_fp8_bf16)
  using I2 = short __attribute__((ext_vector_type(2)));
  const B2 lo = v.lo, hi = v.hi;
  int bits = __builtin_hcu_cvt_scale_pk_fp8_bf16(
      __builtin_bit_cast(I2, lo), e, 0, false, 0);
  return __builtin_hcu_cvt_scale_pk_fp8_bf16(
      __builtin_bit_cast(I2, hi), e, bits, true, 0);
#else
  const float inv = __uint_as_float(unsigned(254 - e) << 23);
  F4 f = widen(v) * inv;
  uint32_t result = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i)
    result |= uint32_t(c10::Float8_e4m3fn(f[i]).x) << (8 * i);
  return result;
#endif
}

template <int Width>
__device__ __forceinline__ float sum_group(float v) {
#if __has_builtin(__builtin_amdgcn_mov_dpp)
#pragma unroll
  for (int mask = Width / 2; mask > 2; mask >>= 1)
    v += __shfl_xor(v, mask, Width);
  // XOR 2 and XOR 1 stay within one quad. Keep the FP32 tree order.
  v += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(v), 0x4e, 15, 15, true));
  v += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(v), 0xb1, 15, 15, true));
#else
#pragma unroll
  for (int mask = Width / 2; mask; mask >>= 1)
    v += __shfl_xor(v, mask, Width);
#endif
  return v;
}

__device__ __forceinline__ float gate_sigmoid(float v) {
#pragma clang fp contract(off)
#if __has_builtin(__builtin_amdgcn_rcpf) && __has_builtin(__builtin_amdgcn_exp2f)
  constexpr float Log2E = 1.4426950408889634f;
  return __builtin_amdgcn_rcpf(1.f + __builtin_amdgcn_exp2f(-Log2E * v));
#else
  return 1.f / (1.f + expf(-v));
#endif
}

// One CTA per token. Each pair of adjacent lanes owns one MX block, so
// quantization needs only a lane exchange, with no full-row amax or barrier.
template <int Splits>
__global__ __launch_bounds__(FinishThreads) void pre_norm_quant(Args p) {
#pragma clang fp contract(off)
  const int row = blockIdx.x, t = threadIdx.x;
  constexpr int Group = Splits <= 16 ? 16 : 32;
  const int stat = t / Group, lane = t % Group;
  const int col = t * 2, dst = row * (H / 8) + col;
  __shared__ float totals[9], pre[4], energy[FinishThreads / 64];

  float coeff = 0.f, bias = 0.f;
  if (t < 8) {
    coeff = p.scale[t / 4];
    bias = p.base[t];
  }
  float partial = 0.f;
  if (stat < 9) {
#pragma unroll
    for (int off = 0; off < Splits; off += Group) {
      if (lane + off < Splits)
        partial += p.partial[(row * 9 + stat) * Splits + lane + off];
    }
  }
  B8 z[4][2];
  // Stream the preceding kernel's writeback once.
  const auto* updated = reinterpret_cast<const B8*>(p.updated) + row * (K / 8);
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    z[r][0] = __builtin_nontemporal_load(updated + r * (H / 8) + col);
    z[r][1] = __builtin_nontemporal_load(updated + r * (H / 8) + col + 1);
  }
  partial = sum_group<Group>(partial);
  if (stat < 9 && lane == 0)
    totals[stat] = partial;
  __syncthreads();

  if (t < 8) {
    float inv = rsqrtf(totals[8] * (1.f / K) + p.rms_eps);
    float v = totals[t] * inv * coeff + bias;
    float w = gate_sigmoid(v);
    if (t < 4)
      pre[t] = w + p.hc_eps;
    else
      p.gate[row * 4 + t - 4] = w * p.post_mult;
  }
  __syncthreads();

  // Let RMS weights arrive while the lanes evaluate iHC Pre.
  B8 gamma[2] = {p.rms[col], p.rms[col + 1]};
  B8 y[2];
  float sq = 0.f;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    F4 a = {}, b = {};
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      a += widen(z[r][i].lo) * pre[r];
      b += widen(z[r][i].hi) * pre[r];
    }
    // iHC Pre has a BF16 boundary before RMSNorm.
    y[i].lo = round4(a);
    y[i].hi = round4(b);
    a = widen(y[i].lo);
    b = widen(y[i].hi);
    F4 e = a * a + b * b;
    sq += (e[0] + e[1]) + (e[2] + e[3]);
  }
  sq = sum_group<64>(sq);
  if (t % 64 == 0)
    energy[t / 64] = sq;
  __syncthreads();
  float total = 0.f;
#pragma unroll
  for (int w = 0; w < FinishThreads / 64; ++w)
    total += energy[w];
  float inv = rsqrtf(total * (1.f / H) + p.norm_eps);

  unsigned peak = 0;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    y[i].lo = round4(widen(y[i].lo) * inv * widen(gamma[i].lo));
    y[i].hi = round4(widen(y[i].hi) * inv * widen(gamma[i].hi));
    p.y[dst + i] = y[i];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      unsigned mag = y[i][j] & 0x7fffu;
      peak = mag > peak ? mag : peak;
    }
  }
#if __has_builtin(__builtin_amdgcn_mov_dpp)
  unsigned other = __builtin_amdgcn_mov_dpp(peak, 0xb1, 15, 15, true);
#else
  unsigned other = __shfl_xor(peak, 1, 64);
#endif
  int e = scale_byte(peak > other ? peak : other);
  if (t % 2 == 0)
    p.s[row * (H / Block) + t / 2] = static_cast<uint8_t>(e);
  p.q[row * FinishThreads + t] = U4{
      quant4(y[0].lo, e), quant4(y[0].hi, e),
      quant4(y[1].lo, e), quant4(y[1].hi, e)};
}

template <int Splits, int Tiles, bool Shared>
void launch(Args p, bool clamp, hipStream_t stream) {
  constexpr int RowsPerBlock = 16 * Tiles;
  dim3 grid(Splits, (p.rows + RowsPerBlock - 1) / RowsPerBlock);
  if (clamp)
    post_project<Splits, Tiles, Shared, true><<<grid, 256, 0, stream>>>(p);
  else
    post_project<Splits, Tiles, Shared, false><<<grid, 256, 0, stream>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  pre_norm_quant<Splits><<<p.rows, FinishThreads, 0, stream>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int Splits, int Tiles>
void run(Args p, bool clamp, const at::Tensor& post, hipStream_t stream) {
  auto workspace = at::empty({p.rows, 9, Splits}, post.options());
  p.partial = workspace.data_ptr<float>();
  if (p.shared)
    launch<Splits, Tiles, true>(p, clamp, stream);
  else
    launch<Splits, Tiles, false>(p, clamp, stream);
}

void dispatch(Args p, bool clamp, const at::Tensor& post, hipStream_t stream) {
  // MTP5 verify uses 96 or 384 local tokens for BS16 or BS64.
  // Keep smaller batches parallel and limit scratch space for long chunks.
  if (p.rows <= 128 || p.rows == 384)
    run<112, 1>(p, clamp, post, stream);
  else if (p.rows < 4096)
    run<28, 1>(p, clamp, post, stream);
  else
    run<14, 2>(p, clamp, post, stream);
}

// Stream the bulk vector outputs. The small scale and gate stores use
// the ordinary path. This hint has no effect on stream ordering.
template <class T>
__device__ __forceinline__ void store_output(T* dst, T value) {
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_nontemporal_store)
  __builtin_nontemporal_store(value, dst);
#else
  *dst = value;
#endif
}

#include "mega_ihc/decode/reduce.cuh"
#include "mega_ihc/decode/project.cuh"
#include "mega_ihc/decode/finish.cuh"

bool can_vectorize_decode(const Args& p) {
  if (!p.packed || (p.rows > 96 && p.rows != 384))
    return false;
  // B8 applies only to residual data. Packed weights still use B4 and
  // are valid even when their storage offset is only eight-byte aligned.
  const auto addresses = reinterpret_cast<uintptr_t>(p.x) |
                         (p.shared ? reinterpret_cast<uintptr_t>(p.shared) : 0) |
                         reinterpret_cast<uintptr_t>(p.residual) |
                         reinterpret_cast<uintptr_t>(p.updated);
  return addresses % alignof(B8) == 0;
}

}  // namespace

Outputs mega_ihc(const at::Tensor& x, const at::Tensor& residual,
                 const at::Tensor& post, const at::Tensor& weight,
                 const at::Tensor& scale, const at::Tensor& base,
                 const at::Tensor& rms_weight, const std::optional<at::Tensor>& shared,
                 double alpha, bool soft_clamp, double rms_eps, double hc_eps,
                 double post_mult, double norm_eps) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.size(1) == H,
              "mega_ihc expects HIP x [M, 7168]");
  const int64_t m = x.size(0);
  TORCH_CHECK(m <= INT_MAX / K, "mega_ihc row count exceeds 32-bit indexing");
  auto check = [&](const at::Tensor& v, const char* name, at::ScalarType dtype,
                   at::IntArrayRef shape, uintptr_t alignment) {
    TORCH_CHECK(v.device() == x.device() && v.scalar_type() == dtype &&
                    v.sizes() == shape && v.is_contiguous(),
                "mega_ihc: expected contiguous ", name, " ", dtype, " ", shape,
                " on ", x.device());
    TORCH_CHECK(reinterpret_cast<uintptr_t>(v.data_ptr()) % alignment == 0,
                "mega_ihc: ", name, " requires ", alignment, "-byte alignment");
  };
  check(x, "x", at::kBFloat16, {m, H}, alignof(B4));
  check(residual, "residual", at::kBFloat16, {m, K}, alignof(B4));
  check(post, "post", at::kFloat, {m, 4}, alignof(F4));
  check(scale, "scale", at::kFloat, {3}, alignof(float));
  check(base, "base", at::kFloat, {24}, alignof(float));
  check(rms_weight, "rms_weight", at::kBFloat16, {H}, alignof(B8));
  if (shared)
    check(*shared, "shared", at::kBFloat16, {m, H}, alignof(B4));
  const bool packed = weight.dim() == 3;
  if (!packed)
    check(weight, "weight", at::kFloat, {24, K}, alignof(F4));
  else
    check(weight, "packed BF16x2 weight", at::kBFloat16, {K / 4, 16, 4}, alignof(B4));

  Args p{};
  p.alpha = static_cast<float>(alpha);
  p.rms_eps = static_cast<float>(rms_eps);
  p.hc_eps = static_cast<float>(hc_eps);
  p.post_mult = static_cast<float>(post_mult);
  p.norm_eps = static_cast<float>(norm_eps);
  TORCH_CHECK(std::isfinite(p.alpha) && std::isfinite(p.post_mult) &&
                  std::isfinite(p.rms_eps) && p.rms_eps > 0.f &&
                  std::isfinite(p.norm_eps) && p.norm_eps > 0.f &&
                  std::isfinite(p.hc_eps) && p.hc_eps >= 0.f,
              "mega_ihc requires finite scalar arguments, positive RMS epsilons "
              "and nonnegative hc_eps");
  const c10::cuda::CUDAGuard guard(x.device());
  TORCH_CHECK(at::cuda::getDeviceProperties(x.get_device())->warpSize == 64,
              "mega_ihc requires wave64");
  auto updated = at::empty({m, K}, x.options());
  auto y = at::empty({m, H}, x.options());
  auto gate = at::empty({m, 4}, post.options());
  auto q = at::empty({m, H}, x.options().dtype(at::kFloat8_e4m3fn));
  auto s = at::empty({m, H / Block}, x.options().dtype(at::kByte));
  if (!m)
    return {updated, y, gate, q, s};

  p.rows = static_cast<int>(m);
  p.x = static_cast<const B4*>(x.data_ptr());
  p.residual = static_cast<const B4*>(residual.data_ptr());
  p.shared = shared ? static_cast<const B4*>(shared->data_ptr()) : nullptr;
  p.post = static_cast<const F4*>(post.data_ptr());
  p.scale = scale.data_ptr<float>();
  p.base = base.data_ptr<float>();
  p.rms = static_cast<const B8*>(rms_weight.data_ptr());
  if (!packed)
    p.raw = static_cast<const F4*>(weight.data_ptr());
  else
    p.packed = static_cast<const B4*>(weight.data_ptr());
  p.updated = static_cast<B4*>(updated.data_ptr());
  p.y = static_cast<B8*>(y.data_ptr());
  p.gate = gate.data_ptr<float>();
  p.q = static_cast<U4*>(q.data_ptr());
  p.s = s.data_ptr<uint8_t>();

  auto stream = at::cuda::getCurrentCUDAStream(x.get_device()).stream();
  if (can_vectorize_decode(p)) {
    // The two layouts use equal space. Keep the allocation on the input stream.
    auto workspace = at::empty({m, 9, decode_projection::Splits}, post.options());
    p.partial = workspace.data_ptr<float>();
    if (p.shared)
      decode_projection::launch<true>(p, soft_clamp, stream);
    else
      decode_projection::launch<false>(p, soft_clamp, stream);
    decode_epilogue::launch(p, stream);
  } else {
    dispatch(p, soft_clamp, post, stream);
  }
  return {updated, y, gate, q, s};
}
}  // namespace lightop::ihc
