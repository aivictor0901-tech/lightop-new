// SPDX-License-Identifier: Apache-2.0
// W8A8 linear, one wave per 16 or 32 output channels, no padding of the activation.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include "gemm_w8a8_decode.h"
#include <hip/hip_runtime.h>
#include <string_view>

namespace lightop::w8_linear {
using Acc = int __attribute__((ext_vector_type(4)));
using Vec = long __attribute__((ext_vector_type(2)));

template <int Rows, int Cols, int Unroll>
__global__ void col_linear(const Vec* __restrict__ x, const Vec* __restrict__ w,
                           const float* __restrict__ sx, const float* __restrict__ sw,
                           uint16_t* __restrict__ y, int m) {
#if defined(__gfx936__)
    const int lane = threadIdx.x, i = lane % 16, j = lane / 16;
    const int base = blockIdx.x * Cols * 16;
    const int row0 = blockIdx.y * Rows * 16;
    constexpr int K = 1280, N = 32768, T = K / 64;
    const Vec* ax[Rows];
#pragma unroll
    for (int u = 0; u < Rows; u++) {
        const int r = row0 + 16 * u + i;
        ax[u] = x + (r < m ? r : 0) * 80 + j;
    }
    Acc sums[Rows][Cols] = {};
    const Vec* b = w + blockIdx.x * Cols * T * 64 + lane;
#pragma unroll 1
    for (int k = 0; k < T; k += Unroll) {
        Vec a[Unroll][Rows], wt[Unroll][Cols];
#pragma unroll
        for (int z = 0; z < Unroll; z++) {
#pragma unroll
            for (int c = 0; c < Cols; c++) wt[z][c] = b[(T * c + k + z) * 64];
#pragma unroll
            for (int u = 0; u < Rows; u++) a[z][u] = ax[u][(k + z) * 4];
        }
#pragma unroll
        for (int z = 0; z < Unroll; z++) {
#pragma unroll
            for (int h = 0; h < 2; h++) {
#pragma unroll
                for (int u = 0; u < Rows; u++) {
#pragma unroll
                    for (int c = 0; c < Cols; c++)
                        sums[u][c] = __builtin_amdgcn_mmac_i32_16x16x32i8(wt[z][c][h], a[z][u][h],
                                                                          sums[u][c]);
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < Cols; c++) {
        const int col = base + c * 16 + i;
        const float wc = sw[col];
#pragma unroll
        for (int u = 0; u < Rows; u++) {
#pragma unroll
            for (int z = 0; z < 4; z++) {
                const int row = row0 + 16 * u + j + 4 * z;
                if (row < m) {
                    unsigned bits = __float_as_uint(float(sums[u][c][z]) * (sx[row] * wc));
                    y[row * N + col] = ((bits & 0x7fffffffU) > 0x7f800000u)
                                           ? 0x7fc0u
                                           : (bits + 0x7fffu + ((bits >> 16) & 1)) >> 16;
                }
            }
        }
    }
#endif
}

at::Tensor gemm_w8a8_decode(const at::Tensor& x, const at::Tensor& w, const at::Tensor& sx,
                            const at::Tensor& sw) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kChar && x.dim() == 2 && x.size(1) == 1280,
                "expected GPU INT8 X[M,1280]");
    const auto rows = x.size(0);
    TORCH_CHECK((rows >= 1 && rows <= 16) || rows == 20 || rows == 25,
                "unsupported W8A8 decode row count");
    c10::cuda::CUDAGuard guard(x.device());
    const auto* prop = at::cuda::getCurrentDeviceProperties();
    const std::string_view arch(prop->gcnArchName);
    TORCH_CHECK(arch.substr(0, arch.find(':')) == "gfx936" && prop->warpSize == 64,
                "W8A8 decode requires gfx936 wave64");
    for (auto* p : {&x, &w, &sx, &sw})
        TORCH_CHECK(p->is_contiguous() && p->device() == x.device(),
                    "expected contiguous tensors on one GPU");
    TORCH_CHECK(((uintptr_t(x.data_ptr()) | uintptr_t(w.data_ptr())) & 15) == 0,
                "expected aligned INT8 inputs");
    TORCH_CHECK(w.scalar_type() == at::kChar && w.dim() == 5 && w.size(0) == 2048 &&
                    w.size(1) == 20 && w.size(2) == 4 && w.size(3) == 16 && w.size(4) == 16,
                "expected weight from pack_w8a8_decode_weight");
    TORCH_CHECK(sx.scalar_type() == at::kFloat && sw.scalar_type() == at::kFloat &&
                    sx.numel() == rows && sw.numel() == 32768,
                "expected FP32 row and channel scales");
    auto y = at::empty({rows, 32768}, x.options().dtype(at::kBFloat16));
    auto stream = at::cuda::getCurrentCUDAStream();
    auto* a = reinterpret_cast<const Vec*>(x.data_ptr());
    auto* b = reinterpret_cast<const Vec*>(w.data_ptr());
    auto* out = reinterpret_cast<uint16_t*>(y.data_ptr());
    if (rows == 20) {
        col_linear<2, 2, 4>
            <<<1024, 64, 0, stream>>>(a, b, sx.data_ptr<float>(), sw.data_ptr<float>(), out, rows);
    } else if (rows == 25) {
        col_linear<2, 2, 2>
            <<<1024, 64, 0, stream>>>(a, b, sx.data_ptr<float>(), sw.data_ptr<float>(), out, rows);
    } else {
        col_linear<1, 1, 5>
            <<<2048, 64, 0, stream>>>(a, b, sx.data_ptr<float>(), sw.data_ptr<float>(), out, rows);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}
}  // namespace lightop::w8_linear
