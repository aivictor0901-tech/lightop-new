// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "prefill_swiglu_d2304.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <limits>

namespace lightop::activation {

namespace {

constexpr int kHidden = 2304;
constexpr int kWave = 64;

__device__ __forceinline__ uint16_t bf16_bits(float value) {
    const uint32_t bits = __float_as_uint(value);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
    return (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
}

__device__ __forceinline__ float bf16_float(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ uint16_t silu(uint16_t input, float limit) {
    const float gate = bf16_float(input);
    const float clamped = gate > limit ? bf16_float(bf16_bits(limit)) : gate;
    constexpr float kLog2E = 1.44269504088896340736f;
    return bf16_bits(clamped / (1.0f + __builtin_amdgcn_exp2f(-clamped * kLog2E)));
}

__global__ void build_silu_table(uint16_t* table, float limit) {
    const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    table[index] = silu(static_cast<uint16_t>(index), limit);
    return;
}

struct alignas(8) Bf16Vector { uint16_t values[4]; };
struct alignas(4) Int8Vector { int8_t values[4]; };

__global__ void swiglu_d2304(const uint16_t* __restrict__ input,
                           const int32_t* __restrict__ valid_rows,
                           int8_t* __restrict__ output, float* __restrict__ scales,
                           const uint16_t* __restrict__ table, int capacity,
                           float limit) {
    constexpr int kVectorSize = 4;
    constexpr int kTile = kWave * kVectorSize;
    constexpr int kTiles = kHidden / kTile;
    const int lane = threadIdx.x % kWave;
    const int rows_per_block = blockDim.x / kWave;
    const int row_start = blockIdx.x * rows_per_block + threadIdx.x / kWave;
    const int row_stride = gridDim.x * rows_per_block;
    const int rows = min(*valid_rows, capacity);
    const float rounded_limit = bf16_float(bf16_bits(limit));

    for (int row = row_start; row < rows; row += row_stride) {
        const int64_t offset = static_cast<int64_t>(row) * kHidden;
        uint16_t activated[kTiles][kVectorSize];
        float maximum = 0.0f;
        #pragma unroll
        for (int tile = 0; tile < kTiles; ++tile) {
            const int col = tile * kTile + lane * kVectorSize;
            const auto gate = *reinterpret_cast<const Bf16Vector*>(input + 2 * offset + col);
            const auto up = *reinterpret_cast<const Bf16Vector*>(input + 2 * offset + kHidden + col);
            #pragma unroll
            for (int i = 0; i < kVectorSize; ++i) {
                const float gate_activation = bf16_float(table[gate.values[i]]);
                const float up_value = bf16_float(up.values[i]);
                const float clamped_up = up_value < -limit ? -rounded_limit :
                                         up_value > limit ? rounded_limit : up_value;
                const uint16_t value = bf16_bits(gate_activation * clamped_up);
                activated[tile][i] = value;
                maximum = fmaxf(maximum, fabsf(bf16_float(value)));
            }
        }
        #pragma unroll
        for (int delta = kWave / 2; delta > 0; delta /= 2) {
            maximum = fmaxf(maximum, __shfl_xor(maximum, delta, kWave));
        }
        maximum = fmaxf(maximum, 1.0e-10f);
        if (lane == 0) scales[row] = maximum / 127.0f;
        float inverse = 0.0f;
        if (lane == 0) inverse = 127.0f / maximum;
        inverse = __shfl(inverse, 0, kWave);

        #pragma unroll
        for (int tile = 0; tile < kTiles; ++tile) {
            const int col = tile * kTile + lane * kVectorSize;
            Int8Vector quantized;
            #pragma unroll
            for (int i = 0; i < kVectorSize; ++i) {
                const float q = nearbyintf(bf16_float(activated[tile][i]) * inverse);
                const float saturated = q < -128.0f ? -128.0f : q > 127.0f ? 127.0f : q;
                quantized.values[i] = static_cast<int8_t>(saturated);
            }
            *reinterpret_cast<Int8Vector*>(output + offset + col) = quantized;
        }
    }
    return;
}

} // namespace

void prefill_swiglu_build_table(const at::Tensor& table, double limit) {
    TORCH_CHECK(table.is_cuda() && table.is_contiguous() &&
                table.scalar_type() == at::kShort && table.numel() == 65536,
                "SwiGLU lookup table must contain 65536 int16 device entries");
    TORCH_CHECK(std::isfinite(limit) && limit > 0, "SwiGLU clamp must be finite and positive");
    const c10::cuda::CUDAGuard guard(table.device());
    auto stream = at::cuda::getCurrentCUDAStream(table.get_device());
    build_silu_table<<<256, 256, 0, stream.stream()>>>(
        reinterpret_cast<uint16_t*>(table.data_ptr<int16_t>()), static_cast<float>(limit));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void prefill_swiglu_d2304(const at::Tensor& input, const at::Tensor& valid_rows,
                          const at::Tensor& output, const at::Tensor& scales,
                          const at::Tensor& table, double limit) {
    TORCH_CHECK(input.is_cuda() && input.scalar_type() == at::kBFloat16 &&
                input.dim() == 2 && input.size(1) == 2 * kHidden && input.is_contiguous(),
                "Prefill SwiGLU expects contiguous device BF16 [rows, 4608] input");
    const auto rows = input.size(0);
    TORCH_CHECK(rows > 0 && rows <= std::numeric_limits<int>::max() - kWave,
                "invalid Prefill SwiGLU row capacity");
    TORCH_CHECK(valid_rows.device() == input.device() && valid_rows.scalar_type() == at::kInt &&
                valid_rows.numel() == 1 && valid_rows.is_contiguous(),
                "valid_rows must be one int32 on the same device");
    TORCH_CHECK(output.device() == input.device() && output.scalar_type() == at::kChar &&
                output.dim() == 2 && output.size(0) == rows && output.size(1) == kHidden &&
                output.is_contiguous(), "Prefill SwiGLU requires contiguous INT8 [rows, 2304] output");
    TORCH_CHECK(scales.device() == input.device() && scales.scalar_type() == at::kFloat &&
                scales.numel() == rows && scales.is_contiguous(),
                "Prefill SwiGLU requires one contiguous FP32 scale per row");
    TORCH_CHECK(table.device() == input.device() && table.scalar_type() == at::kShort &&
                table.numel() == 65536 && table.is_contiguous(), "invalid SwiGLU lookup table");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(input.data_ptr()) % alignof(Bf16Vector) == 0 &&
                reinterpret_cast<uintptr_t>(output.data_ptr()) % alignof(Int8Vector) == 0,
                "Prefill SwiGLU input or output has an unaligned storage offset");
    TORCH_CHECK(std::isfinite(limit) && limit > 0, "SwiGLU clamp must be finite and positive");
    const c10::cuda::CUDAGuard guard(input.device());
    auto stream = at::cuda::getCurrentCUDAStream(input.get_device());
    constexpr int kThreads = 256;
    constexpr int kRowsPerBlock = kThreads / kWave;
    constexpr int kMaxBlocks = 5120;
    const int row_blocks = (static_cast<int>(rows) + kRowsPerBlock - 1) / kRowsPerBlock;
    const int blocks = row_blocks < kMaxBlocks ? row_blocks : kMaxBlocks;
    swiglu_d2304<<<blocks, kThreads, 0, stream.stream()>>>(
        reinterpret_cast<const uint16_t*>(input.data_ptr()), valid_rows.data_ptr<int32_t>(),
        output.data_ptr<int8_t>(), scales.data_ptr<float>(),
        reinterpret_cast<const uint16_t*>(table.data_ptr<int16_t>()),
        static_cast<int>(rows), static_cast<float>(limit));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace lightop::activation
