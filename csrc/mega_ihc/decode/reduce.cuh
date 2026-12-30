// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

namespace decode_reduction {

// The fast path exchanges only ordinary LDS stores between waves.
// All waves arrive together. VMEM reads target private VGPRs and their
// consumers retain compiler-inserted waits. Never use for global handoff.
template <bool LdsOnly>
__device__ __forceinline__ void exchange_lds() {
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_s_barrier)
  if constexpr (LdsOnly) {
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
  } else
#endif
  {
    __syncthreads();
  }
}

// Keep an explicit single FP32 rounding for the fused paths.
__device__ __forceinline__ F2 packed_fma2(F2 a, F2 b, F2 c) {
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_hcu_cvt_f32_bf16)
  F2 v;
  asm("v_pk_fma_f32 %0, %1, %2, %3" : "=v"(v) : "v"(a), "v"(b), "v"(c));
  return v;
#else
  return F2{fmaf(a[0], b[0], c[0]), fmaf(a[1], b[1], c[1])};
#endif
}

__device__ __forceinline__ F4 packed_fma(F4 a, F4 b, F4 c) {
  F4 v;
  v.lo = packed_fma2(a.lo, b.lo, c.lo);
  v.hi = packed_fma2(a.hi, b.hi, c.hi);
  return v;
}

// BF16 inputs to RMS are already rounded. Accumulate their squared pair
// into FP32 without unpacking both halves. No change to gate projection.
__device__ __forceinline__ float square_pair(B2 v) {
#pragma clang fp contract(off)
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_hcu_dot2_f32_bf16)
  const unsigned packed = __builtin_bit_cast(unsigned, v);
  float sum;
  asm("v_dot2_f32_bf16 %0, %1, %1, %2" : "=v"(sum) : "v"(packed), "v"(0.f));
  return sum;
#else
  const float a = fp(v[0]), b = fp(v[1]);
  return a * a + b * b;
#endif
}

// DS bit-mask swizzles operate on 32 lanes. Keep the cross-half exchange
// for a full wave, followed by the same XOR tree as sum_group.
template <int Width, bool Swizzle>
__device__ __forceinline__ float reduce(float v) {
  static_assert(Width == 16 || Width == 32 || Width == 64);
#if __has_builtin(__builtin_amdgcn_ds_swizzle) && __has_builtin(__builtin_amdgcn_mov_dpp)
  if constexpr (Swizzle) {
    if constexpr (Width == 64)
      v += __shfl_xor(v, 32, 64);
    if constexpr (Width >= 32)
      v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x401f));
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x201f));
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x101f));
    v += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(v), 0x4e, 15, 15, true));
    v += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(v), 0xb1, 15, 15, true));
    return v;
  }
#endif
  return sum_group<Width>(v);
}

// Row rotation by eight is XOR 8. The two 8-lane halves then agree,
// so rotating by four is equivalent to XOR 4 for finite squared norms.
// Keep the original 2,1 quad tree, including its FP32 rounding.
template <bool Rotate>
__device__ __forceinline__ float row16_energy(float x) {
#if __has_builtin(__builtin_amdgcn_mov_dpp)
  if constexpr (Rotate) {
    x += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(x), 0x128, 15, 15, true));
    x += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(x), 0x124, 15, 15, true));
    x += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(x), 0x4e, 15, 15, true));
    x += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(x), 0xb1, 15, 15, true));
    return x;
  }
#endif
  return reduce<16, true>(x);
}

}  // namespace decode_reduction
