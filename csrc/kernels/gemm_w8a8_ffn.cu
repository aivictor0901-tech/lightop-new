// SPDX-License-Identifier: Apache-2.0
#include <hip/hip_runtime.h>
#include <cstdint>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <string_view>
#include "gemm_w8a8_ffn.h"

namespace lightop::linear_int8 {
using Acc = int __attribute__((ext_vector_type(4)));
using Vec = long __attribute__((ext_vector_type(2)));

// Each CTA owns 16 channels and partitions K across waves. Only INT32
// partials cross the wave boundary, so scaling and RNE happen exactly once.
template <int Rows, int Waves, int Unroll>
__global__ void linear_split(const Vec* __restrict__ x, const Vec* __restrict__ weight,
                             const float* __restrict__ sx, const float* __restrict__ sw,
                             uint16_t* __restrict__ y, int m, int n, int k) {
#if defined(__gfx936__)
    int lane = threadIdx.x % 64, wave = threadIdx.x / 64;
    int i = lane % 16, j = lane / 16;
    int col = blockIdx.x * 16 + i;
    int row0 = 16 * Rows * blockIdx.y;
    const Vec* b = weight + blockIdx.x * k + threadIdx.x;
    const Vec* a[Rows];
#pragma unroll
    for (int r = 0; r < Rows; r++) {
        int row = row0 + r * 16 + i;
        a[r] = x + (row < m ? row : 0) * (k / 16) + j + wave * 4;
    }
    Acc sums[Rows] = {};
#pragma unroll 1
    for (int t = 0; t < k / 64; t += Unroll * Waves) {
        Vec wx[Unroll], ax[Unroll][Rows];
#pragma unroll
        for (int z = 0; z < Unroll; z++) {
            int kk = t + z * Waves;
            wx[z] = b[kk * 64];
#pragma unroll
            for (int r = 0; r < Rows; r++) ax[z][r] = a[r][kk * 4];
        }
#pragma unroll
        for (int z = 0; z < Unroll; z++) {
#pragma unroll
            for (int h = 0; h < 2; h++) {
#pragma unroll
                for (int r = 0; r < Rows; r++) {
                    sums[r] = __builtin_amdgcn_mmac_i32_16x16x32i8(wx[z][h], ax[z][r][h], sums[r]);
                }
            }
        }
    }
    if constexpr (Waves > 1) {
        __shared__ Acc parts[(Waves - 1) * Rows * 64];
        if (wave) {
#pragma unroll
            for (int r = 0; r < Rows; r++) parts[((wave - 1) * Rows + r) * 64 + lane] = sums[r];
        }
        __syncthreads();
        if (wave) return;
#pragma unroll
        for (int v = 0; v < Waves - 1; v++) {
#pragma unroll
            for (int r = 0; r < Rows; r++) sums[r] += parts[(v * Rows + r) * 64 + lane];
        }
    }
    float wc = sw[col];
#pragma unroll
    for (int r = 0; r < Rows; r++) {
#pragma unroll
        for (int z = 0; z < 4; z++) {
            int row = row0 + 16 * r + j + 4 * z;
            if (row < m) {
                unsigned bits = __float_as_uint(float(sums[r][z]) * (sx[row] * wc));
                y[row * n + col] = ((bits & 0x7fffffffU) > 0x7f800000u)
                                       ? 0x7fc0u
                                       : (bits + 0x7fffu + ((bits >> 16) & 1)) >> 16;
            }
        }
    }
#endif
}
at::Tensor gemm_w8a8_ffn(const at::Tensor& x, const at::Tensor& packed, const at::Tensor& sx,
                         const at::Tensor& sw) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kChar && x.dim() == 2 && x.size(1) == 4096 &&
                    x.size(0) >= 1 && x.size(0) <= 16,
                "expected GPU INT8 X[1..16,4096]");
    c10::cuda::CUDAGuard guard(x.device());
    const auto* prop = at::cuda::getCurrentDeviceProperties();
    const std::string_view arch(prop->gcnArchName);
    TORCH_CHECK(arch.substr(0, arch.find(':')) == "gfx936" && prop->warpSize == 64 &&
                    prop->multiProcessorCount == 80,
                "expected 80-CU gfx936");
    for (auto* t : {&x, &packed, &sx, &sw}) {
        TORCH_CHECK(
            t->is_contiguous() && t->device() == x.device() && !(uintptr_t(t->data_ptr()) & 15),
            "expected aligned, contiguous inputs");
    }
    const int m = static_cast<int>(x.size(0));
    TORCH_CHECK(packed.scalar_type() == at::kChar && packed.dim() == 5 &&
                    (packed.size(0) == 256 || packed.size(0) == 1792) && packed.size(1) == 64 &&
                    packed.size(2) == 4 && packed.size(3) == 16 && packed.size(4) == 16,
                "invalid FFN weight layout");
    const int n = 16 * static_cast<int>(packed.size(0));
    TORCH_CHECK(sx.scalar_type() == at::kFloat && sw.scalar_type() == at::kFloat &&
                    sx.numel() == m && sw.numel() == n,
                "expected FP32 row/channel scales");
    auto y = at::empty({m, n}, x.options().dtype(at::kBFloat16));
    auto stream = at::cuda::getCurrentCUDAStream();
    auto* a = reinterpret_cast<const Vec*>(x.data_ptr());
    auto* b = reinterpret_cast<const Vec*>(packed.data_ptr());
    auto* out = reinterpret_cast<uint16_t*>(y.data_ptr());
    if (n == 4096) {
        linear_split<1, 4, 4><<<n / 16, 256, 0, stream>>>(a, b, sx.data_ptr<float>(),
                                                          sw.data_ptr<float>(), out, m, n, 4096);
    } else {
        linear_split<1, 1, 4><<<n / 16, 64, 0, stream>>>(a, b, sx.data_ptr<float>(),
                                                         sw.data_ptr<float>(), out, m, n, 4096);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}
}  // namespace lightop::linear_int8
