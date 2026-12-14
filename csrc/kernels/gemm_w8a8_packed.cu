// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "gemm_w8a8_packed.h"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <hip/hip_runtime.h>
#include <cstdint>
#include <string_view>

namespace lightop::w8_linear {
namespace {

using Int8x16 = int64_t __attribute__((ext_vector_type(2)));
using Accum = int __attribute__((ext_vector_type(4)));
enum class Access { Packed, DirectPacked, RowMajor };

__device__ __forceinline__ uint16_t to_bf16(float value) {
    const unsigned bits = __float_as_uint(value);
    return __builtin_isnan(value) ? 0x7fc0u : (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
}

// Each wave covers R x C tiles of 16 x 16 outputs. W waves split the K
// dimension into consecutive ranges and reduce in INT32 before scaling.
template <int N, int K, int R, int C, int U, int W, Access A>
__global__ __launch_bounds__(64 * W) void w8a8_packed_kernel(const Int8x16* __restrict__ x,
                                                             const Int8x16* __restrict__ weight,
                                                             const float* __restrict__ sx,
                                                             const float* __restrict__ sw,
                                                             uint16_t* __restrict__ out, int rows) {
#if defined(__gfx936__)
    static_assert(N % (C * 16) == 0 && K % (64 * W * U) == 0);
    constexpr int steps = K / (64 * W);
    constexpr bool packed = A != Access::RowMajor;
    constexpr bool late_scales = A == Access::DirectPacked;
    constexpr bool direct = late_scales || (K == 1280 && R > 1);
    constexpr bool rotate = !packed && R == 2;
    const int lane = threadIdx.x & 63;
    const int i = lane & 15, j = lane >> 4;
    const int wave = ((K == 4096 && !late_scales) || rotate)
                         ? __builtin_amdgcn_readfirstlane(threadIdx.x / 64)
                         : threadIdx.x / 64;
    const int block = blockIdx.x;
    const int col = block * C * 16 + i;
    float row_scale[R][4], channel_scale[C];
    auto load_scales = [&]() {
#pragma unroll
        for (int c = 0; c < C; ++c) channel_scale[c] = sw[col + c * 16];
#pragma unroll
        for (int a = 0; a < R; ++a) {
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                const int row = 16 * a + 4 * v + j;
                row_scale[a][v] = sx[a == R - 1 ? min(row, rows - 1) : row];
            }
        }
    };
    if constexpr (packed && !late_scales) load_scales();

    auto descriptor = [](const Int8x16* p) {
        const auto addr = reinterpret_cast<uintptr_t>(p);
        return Accum{int(addr), int(addr >> 32), -1, 0x20000};
    };
    auto load = [](Accum desc, unsigned offset) {
        return __builtin_bit_cast(
            Int8x16, __builtin_amdgcn_buffer_load_dwordx4(desc, 0, offset, false, false));
    };
    const Accum x_desc = descriptor(x), w_desc = descriptor(weight);
    unsigned x_base[R];
#pragma unroll
    for (int a = 0; a < R; ++a) {
        int row = 16 * a + i;
        if (a == R - 1) row = min(row, rows - 1);
        x_base[a] = row * K + 16 * j + 64 * steps * wave;
    }

    // Packed weights are [N/16, K/64, 4, 16, 16]. Row-major weights
    // use four neighboring lanes per channel, followed by a wave permutation.
    const unsigned w_base =
        packed ? block * C * K * 16 + lane * 16 + 1024 * steps * wave
               : (block * C * 16 + lane / 4) * K + (lane % 4) * 16 + 64 * steps * wave;
    auto fetch = [&](int tile, Int8x16(&va)[U][R], Int8x16(&vb)[U][C]) {
        if constexpr (rotate) {
            tile += (block % (steps / U)) * U;
            if (tile >= steps) tile -= steps;
        }
#pragma unroll
        for (int q = 0; q < U; ++q) {
#pragma unroll
            for (int c = 0; c < C; ++c) {
                const unsigned offset = w_base + c * K * 16 + (packed ? 1024 : 64) * (tile + q);
                if constexpr (direct)
                    vb[q][c] = weight[offset / 16];
                else
                    vb[q][c] = load(w_desc, offset);
            }
#pragma unroll
            for (int a = 0; a < R; ++a) {
                const unsigned offset = x_base[a] + 64 * (tile + q);
                if constexpr (direct)
                    va[q][a] = x[offset / 16];
                else
                    va[q][a] = load(x_desc, offset);
            }
        }
    };
    Accum sum[R][C] = {};
    auto dot = [&](const Int8x16(&va)[U][R], Int8x16(&vb)[U][C]) {
        if constexpr (!packed) {
#pragma unroll
            for (int q = 0; q < U; ++q) {
#pragma unroll
                for (int c = 0; c < C; ++c) {
                    Accum words = __builtin_bit_cast(Accum, vb[q][c]);
#pragma unroll
                    for (int b = 0; b < 4; ++b)
                        words[b] = __builtin_amdgcn_ds_bpermute(4 * (i * 4 + j), words[b]);
                    vb[q][c] = __builtin_bit_cast(Int8x16, words);
                }
            }
        }
#pragma unroll
        for (int q = 0; q < U; ++q) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
#pragma unroll
                for (int a = 0; a < R; ++a) {
#pragma unroll
                    for (int c = 0; c < C; ++c)
                        sum[a][c] = __builtin_amdgcn_mmac_i32_16x16x32i8(vb[q][c][h], va[q][a][h],
                                                                         sum[a][c]);
                }
            }
        }
    };

    Int8x16 ax[U][R], bw[U][C];
    fetch(0, ax, bw);
#pragma unroll 1
    for (int tile = U; tile < steps; tile += U) {
        Int8x16 next_x[U][R], next_w[U][C];
        fetch(tile, next_x, next_w);
        __builtin_amdgcn_sched_barrier(0);
        dot(ax, bw);
#pragma unroll
        for (int q = 0; q < U; ++q) {
#pragma unroll
            for (int a = 0; a < R; ++a) ax[q][a] = next_x[q][a];
#pragma unroll
            for (int c = 0; c < C; ++c) bw[q][c] = next_w[q][c];
        }
    }
    if constexpr (!packed) load_scales();
    dot(ax, bw);
    if constexpr (W > 1) {
        __shared__ Accum partial[W - 1][R][C][64];
        if (wave) {
#pragma unroll
            for (int a = 0; a < R; ++a) {
#pragma unroll
                for (int c = 0; c < C; ++c) partial[wave - 1][a][c][lane] = sum[a][c];
            }
        }
        __syncthreads();
        if (wave) return;
#pragma unroll
        for (int u = 0; u < W - 1; ++u) {
#pragma unroll
            for (int a = 0; a < R; ++a) {
#pragma unroll
                for (int c = 0; c < C; ++c) sum[a][c] += partial[u][a][c][lane];
            }
        }
    }
#pragma unroll
    for (int a = 0; a < R; ++a) {
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const int row = 16 * a + 4 * v + j;
            if (a != R - 1 || row < rows) {
#pragma unroll
                for (int c = 0; c < C; ++c) {
                    // For large tiles, load the scales in the epilogue to
                    // avoid keeping them live across all the MMACs.
                    float scale;
                    if constexpr (late_scales)
                        scale = sx[row] * sw[col + c * 16];
                    else
                        scale = row_scale[a][v] * channel_scale[c];
                    out[row * N + col + c * 16] = to_bf16(float(sum[a][c][v]) * scale);
                }
            }
        }
    }
#endif
}

using Launcher = void (*)(const Int8x16*, const Int8x16*, const float*, const float*, uint16_t*,
                          int, hipStream_t);

template <int N, int K, int R, int C, int U, int W, Access A>
void launch(const Int8x16* x, const Int8x16* w, const float* sx, const float* sw, uint16_t* out,
            int m, hipStream_t stream) {
    w8a8_packed_kernel<N, K, R, C, U, W, A>
        <<<N / (16 * C), 64 * W, 0, stream>>>(x, w, sx, sw, out, m);
}

struct Kernel {
    Launcher invoke;
    Access access;
};

// Tie the layout guard to the selected specialization. K=2048 supports
// both packed and row-major weights, depending on the number of rows.
template <int N, int K, int R, int C, int U, int W, Access A = Access::Packed>
constexpr Kernel config() {
    return {launch<N, K, R, C, U, W, A>, A};
}

Kernel select_kernel(int64_t m, int64_t k) {
    if (k == 1280) {
        if (m >= 13 && m <= 16) return config<32768, 1280, 1, 4, 1, 1>();
        if (m == 20 || m == 25 || m == 30) return config<32768, 1280, 2, 4, 1, 1>();
        if (m == 35) return config<32768, 1280, 3, 4, 1, 1, Access::DirectPacked>();
        if (m == 40 || m == 45) return config<32768, 1280, 3, 4, 1, 1>();
        if (m == 50) return config<32768, 1280, 4, 4, 2, 1>();
        if (m == 55 || m == 60) return config<32768, 1280, 4, 4, 2, 1, Access::DirectPacked>();
        if (m >= 65 && m <= 80 && m % 5 == 0)
            return config<32768, 1280, 5, 4, 2, 1, Access::DirectPacked>();
    } else if (k == 4096) {
        if (m >= 1 && m <= 13) return config<4096, 4096, 1, 2, 2, 2>();
        if (m >= 14 && m <= 16) return config<4096, 4096, 1, 2, 2, 2, Access::DirectPacked>();
        if (m == 20 || m == 25) return config<4096, 4096, 2, 2, 2, 2, Access::DirectPacked>();
    } else if (k == 2048) {
        if (m == 14) return config<4096, 2048, 1, 2, 1, 4, Access::DirectPacked>();
        if (m == 9) return config<4096, 2048, 1, 2, 2, 4, Access::RowMajor>();
        if (m == 12 || m == 15) return config<4096, 2048, 1, 2, 2, 2, Access::RowMajor>();
        if (m == 20) return config<4096, 2048, 2, 2, 2, 2, Access::RowMajor>();
    }
    return {};
}

}  // namespace

at::Tensor gemm_w8a8_packed(const at::Tensor& x, const at::Tensor& weight,
                            const at::Tensor& scale_x, const at::Tensor& scale_w) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.scalar_type() == at::kChar,
                "expected INT8 GPU input [M,K]");
    c10::cuda::CUDAGuard guard(x.device());
    const auto* props = at::cuda::getCurrentDeviceProperties();
    const std::string_view arch(props->gcnArchName);
    TORCH_CHECK(arch.substr(0, arch.find(':')) == "gfx936" && props->warpSize == 64 &&
                    props->multiProcessorCount == 80,
                "expected 80-CU gfx936 wave64");

    const int64_t m = x.size(0), k = x.size(1), n = k == 1280 ? 32768 : 4096;
    const auto [invoke, access] = select_kernel(m, k);
    TORCH_CHECK(invoke != nullptr, "unsupported W8A8 packed input shape");
    TORCH_CHECK(weight.scalar_type() == at::kChar, "expected INT8 weight");
    if (access == Access::RowMajor) {
        TORCH_CHECK(weight.dim() == 2 && weight.size(0) == n && weight.size(1) == k,
                    "expected row-major [4096,2048] weight");
    } else {
        TORCH_CHECK(weight.dim() == 5 && weight.size(0) == n / 16 && weight.size(1) == k / 64 &&
                        weight.size(2) == 4 && weight.size(3) == 16 && weight.size(4) == 16,
                    "expected packed [N/16,K/64,4,16,16] weight");
    }
    TORCH_CHECK(scale_x.scalar_type() == at::kFloat && scale_w.scalar_type() == at::kFloat &&
                    scale_x.numel() == m && scale_w.numel() == n,
                "expected one FP32 scale per row and output channel");
    for (const auto* t : {&x, &weight, &scale_x, &scale_w}) {
        TORCH_CHECK(
            t->device() == x.device() && t->is_contiguous() && !(uintptr_t(t->data_ptr()) & 15),
            "expected aligned contiguous inputs on one GPU");
        TORCH_CHECK(!t->requires_grad(), "packed W8A8 supports inference only");
    }

    auto out = at::empty({m, n}, x.options().dtype(at::kBFloat16));
    invoke(reinterpret_cast<const Int8x16*>(x.data_ptr()),
           reinterpret_cast<const Int8x16*>(weight.data_ptr()), scale_x.data_ptr<float>(),
           scale_w.data_ptr<float>(), reinterpret_cast<uint16_t*>(out.data_ptr()), m,
           at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

}  // namespace lightop::w8_linear
