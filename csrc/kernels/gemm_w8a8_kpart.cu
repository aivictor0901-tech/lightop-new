// SPDX-License-Identifier: Apache-2.0
#include <hip/hip_runtime.h>
#include <cstdint>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <string_view>
#include "gemm_w8a8_kpart.h"
namespace lightop::w8_kpart {
using Acc = int __attribute__((ext_vector_type(4)));
using Vec = long __attribute__((ext_vector_type(2)));
// Accumulate multiple 16-column tiles per wave. Redistribute K blocks over
// waves in either interleaved or contiguous order, rounding only at the end.
template <int R, int C, int W, int U, int Policy>
__global__ void packed_split_k(const Vec* __restrict__ x, const Vec* __restrict__ wt,
                               const float* __restrict__ sx, const float* __restrict__ sw,
                               uint16_t* __restrict__ out, int m, int n, int k) {
#if defined(__gfx936__)
    int t = threadIdx.x, lane = t % 64, wi = t / 64;
    int i = lane % 16, j = lane / 16;
    int group = blockIdx.x;
    int start = group * C * 16;
    int row0 = blockIdx.y * R * 16;
    int steps = k / (64 * W);
    const Vec* base = wt + group * C * k + lane;
    const Vec* ax[R];
#pragma unroll
    for (int u = 0; u < R; u++) {
        int pos = row0 + 16 * u + i;
        ax[u] = x + (pos < m ? pos : 0) * (k / 16) + j;
    }
    Acc sum[R][C] = {};
#pragma unroll 1
    for (int kk = 0; kk < steps; kk += U) {
        Vec a[U][R], w[U][C];
#pragma unroll
        for (int z = 0; z < U; z++) {
            int b = (kk + z) * W + wi;
            if constexpr (Policy == 1) b = wi * steps + kk + z;
            if constexpr (Policy == 2) b ^= (group & 3) * 4;
#pragma unroll
            for (int c = 0; c < C; c++) w[z][c] = base[k * c + 64 * b];
#pragma unroll
            for (int u = 0; u < R; u++) a[z][u] = ax[u][4 * b];
        }
#pragma unroll
        for (int z = 0; z < U; z++) {
#pragma unroll
            for (int q = 0; q < 2; q++) {
#pragma unroll
                for (int c = 0; c < C; c++) {
#pragma unroll
                    for (int u = 0; u < R; u++)
                        sum[u][c] =
                            __builtin_amdgcn_mmac_i32_16x16x32i8(w[z][c][q], a[z][u][q], sum[u][c]);
                }
            }
        }
    }
    if constexpr (W > 1) {
        __shared__ Acc partial[(W - 1) * R * C * 64];
        if (wi) {
#pragma unroll
            for (int u = 0; u < R; u++)
#pragma unroll
                for (int c = 0; c < C; c++)
                    partial[(((wi - 1) * R + u) * C + c) * 64 + lane] = sum[u][c];
        }
        __syncthreads();
        if (wi) return;
#pragma unroll
        for (int r = 0; r < W - 1; r++) {
#pragma unroll
            for (int u = 0; u < R; u++) {
#pragma unroll
                for (int c = 0; c < C; c++) sum[u][c] += partial[((r * R + u) * C + c) * 64 + lane];
            }
        }
    }
#pragma unroll
    for (int c = 0; c < C; c++) {
        int col = start + c * 16 + i;
        float ws = sw[col];
#pragma unroll
        for (int u = 0; u < R; u++) {
#pragma unroll
            for (int z = 0; z < 4; z++) {
                int row = row0 + 16 * u + 4 * z + j;
                if (row < m) {
                    unsigned bits = __float_as_uint(float(sum[u][c][z]) * (sx[row] * ws));
                    out[row * n + col] = ((bits & 0x7fffffffU) > 0x7f800000u)
                                             ? 0x7fc0u
                                             : (bits + 0x7fffu + ((bits >> 16) & 1)) >> 16;
                }
            }
        }
    }
#endif
}
using L2 = long __attribute__((ext_vector_type(2)));
struct alignas(16) V128 {
    L2 ints;
};
template <int R, int C, int K, int U, int Waves>
__global__ __launch_bounds__(64 * Waves) void packed_channel_tiled(const V128* __restrict__ a,
                                                                   const V128* __restrict__ w,
                                                                   const float* __restrict__ sx,
                                                                   const float* __restrict__ sw,
                                                                   uint16_t* out, int m, int n) {
#if defined(__gfx936__)
    constexpr int step = 64, q = K / step, stride = K / 16;
    int lane = threadIdx.x % 64, i = lane % 16, j = lane / 16;
    int group = blockIdx.x * Waves + threadIdx.x / 64;
    int col = group * C * 16 + i, row = blockIdx.y * R * 16;
    using I4 = int __attribute__((ext_vector_type(4)));
    I4 acc[R][C] = {};
    const V128* aw[R];
#pragma unroll
    for (int r = 0; r < R; ++r) aw[r] = a + min(row + r * 16 + i, m - 1) * stride + j;
    const V128* ww = w + group * C * (q * 64) + lane;
#pragma unroll 1
    for (int s = 0; s < q; s += U) {
        V128 x[U][R], y[U][C];
#pragma unroll
        for (int z = 0; z < U; z++) {
#pragma unroll
            for (int c = 0; c < C; c++) y[z][c] = ww[64 * (c * q + s + z)];
#pragma unroll
            for (int r = 0; r < R; r++) x[z][r] = aw[r][4 * (s + z)];
        }
#pragma unroll
        for (int z = 0; z < U; z++) {
#pragma unroll
            for (int jx = 0; jx < 2; jx++) {
#pragma unroll
                for (int r = 0; r < R; r++) {
#pragma unroll
                    for (int c = 0; c < C; c++) {
                        acc[r][c] = __builtin_amdgcn_mmac_i32_16x16x32i8(
                            y[z][c].ints[jx], x[z][r].ints[jx], acc[r][c]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
#pragma unroll
        for (int z = 0; z < 4; z++) {
            int pos = row + r * 16 + 4 * z + j;
            if (pos < m) {
#pragma unroll
                for (int c = 0; c < C; c++) {
                    float v = float(acc[r][c][z]);
                    v *= sx[pos] * sw[col + c * 16];
                    unsigned bits = __float_as_uint(v);
                    out[pos * n + col + c * 16] = ((bits & 0x7fffffffU) > 0x7f800000u)
                                                      ? 0x7fc0u
                                                      : (bits + 0x7fffu + ((bits >> 16) & 1)) >> 16;
                }
            }
        }
    }
#endif
}

at::Tensor gemm_w8a8_kpart(const at::Tensor& x, const at::Tensor& packed, const at::Tensor& sx,
                           const at::Tensor& sw, int64_t policy) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kChar && x.dim() == 2 && x.size(0) >= 1 &&
                    x.size(0) <= (policy >= 80000 ? 64 : 32),
                "invalid gfx936 input shape");
    c10::cuda::CUDAGuard guard(x.device());
    const auto* prop = at::cuda::getCurrentDeviceProperties();
    std::string_view arch(prop->gcnArchName);
    TORCH_CHECK(arch.substr(0, arch.find(':')) == "gfx936" && prop->warpSize == 64 &&
                    prop->multiProcessorCount == 80,
                "expected 80-CU gfx936");
    for (auto* t : {&x, &packed, &sx, &sw})
        TORCH_CHECK(
            t->device() == x.device() && t->is_contiguous() && !(uintptr_t(t->data_ptr()) & 15),
            "expected aligned inputs on the same device");
    TORCH_CHECK(packed.dim() == 5 && packed.scalar_type() == at::kChar && packed.size(2) == 4 &&
                    packed.size(3) == 16 && packed.size(4) == 16 &&
                    ((packed.size(0) == 2048 && x.size(1) == 1280) ||
                     (packed.size(0) == 256 && (x.size(1) == 2048 || x.size(1) == 14336))) &&
                    packed.size(1) == x.size(1) / 64,
                "wrong packed weight");
    const int m = x.size(0), n = 16 * packed.size(0), k = x.size(1);
    TORCH_CHECK(sx.scalar_type() == at::kFloat && sw.scalar_type() == at::kFloat &&
                    sx.numel() == m && sw.numel() == n,
                "expected FP32 scales");
    auto y = at::empty({m, n}, x.options().dtype(at::kBFloat16));
    auto stream = at::cuda::getCurrentCUDAStream();
    auto* a = reinterpret_cast<const Vec*>(x.data_ptr());
    auto* b = reinterpret_cast<const Vec*>(packed.data_ptr());
    auto* o = reinterpret_cast<uint16_t*>(y.data_ptr());
    if (policy >= 80000 && n == 32768 && k == 1280) {
        auto* ax = reinterpret_cast<const V128*>(a);
        auto* wt = reinterpret_cast<const V128*>(b);
        switch (policy) {
            case 80006:
                packed_channel_tiled<1, 4, 1280, 1, 2>
                    <<<dim3(256, (m + 15) / 16), 128, 0, stream>>>(ax, wt, sx.data_ptr<float>(),
                                                                   sw.data_ptr<float>(), o, m, n);
                break;
            case 80011:
                packed_channel_tiled<2, 4, 1280, 4, 1><<<dim3(512, (m + 31) / 32), 64, 0, stream>>>(
                    ax, wt, sx.data_ptr<float>(), sw.data_ptr<float>(), o, m, n);
                break;
            case 80014:
                packed_channel_tiled<2, 4, 1280, 1, 2>
                    <<<dim3(256, (m + 31) / 32), 128, 0, stream>>>(ax, wt, sx.data_ptr<float>(),
                                                                   sw.data_ptr<float>(), o, m, n);
                break;
            case 80019:
                packed_channel_tiled<3, 4, 1280, 4, 1><<<dim3(512, (m + 47) / 48), 64, 0, stream>>>(
                    ax, wt, sx.data_ptr<float>(), sw.data_ptr<float>(), o, m, n);
                break;
            case 80025:
                packed_channel_tiled<4, 4, 1280, 2, 1><<<dim3(512, (m + 63) / 64), 64, 0, stream>>>(
                    ax, wt, sx.data_ptr<float>(), sw.data_ptr<float>(), o, m, n);
                break;
            case 80026:
                packed_channel_tiled<4, 4, 1280, 4, 1><<<dim3(512, (m + 63) / 64), 64, 0, stream>>>(
                    ax, wt, sx.data_ptr<float>(), sw.data_ptr<float>(), o, m, n);
                break;
            default:
                TORCH_CHECK(false, "unrecognized WQ_B tile");
        }
    } else if (policy == 11411 && m <= 16) {
        packed_split_k<1, 1, 4, 1, 1><<<n / 16, 256, 0, stream>>>(a, b, sx.data_ptr<float>(),
                                                                  sw.data_ptr<float>(), o, m, n, k);
    } else if (policy == 12410 && m <= 16) {
        packed_split_k<1, 2, 4, 1, 0><<<n / 32, 256, 0, stream>>>(a, b, sx.data_ptr<float>(),
                                                                  sw.data_ptr<float>(), o, m, n, k);
    } else if (policy == 22221 && m > 16) {
        packed_split_k<2, 2, 2, 2, 1><<<n / 32, 128, 0, stream>>>(a, b, sx.data_ptr<float>(),
                                                                  sw.data_ptr<float>(), o, m, n, k);
    } else {
        TORCH_CHECK(false, "no matching K partition");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}
}  // namespace lightop::w8_kpart
