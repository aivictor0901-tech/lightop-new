// SPDX-License-Identifier: Apache-2.0
// Indexed projections with either packed or original row-major weights.
// Never build handles during graph capture.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <map>
#include <string_view>
#include <utility>
#include "gemm_nn.h"

namespace lightop::nn_linear {
namespace {
struct ScopedHandle {
    rocblas_handle h = nullptr;
    ScopedHandle() = default;
    ScopedHandle(const ScopedHandle&) = delete;
    ScopedHandle& operator=(const ScopedHandle&) = delete;
    ~ScopedHandle() {
        if (h) rocblas_destroy_handle(h);
    }
};

// Caller guards the device and passes its current stream. Publish a handle
// only after stream binding succeeds, so a failed setup cannot poison a hit.
rocblas_handle current_handle(int device, hipStream_t stream) {
    const auto* prop = at::cuda::getCurrentDeviceProperties();
    std::string_view arch(prop->gcnArchName);
    if (arch.substr(0, arch.find(':')) != "gfx936" || prop->multiProcessorCount != 80)
        return nullptr;
    static thread_local std::map<std::pair<int, hipStream_t>, ScopedHandle> handles;
    const auto key = std::make_pair(device, stream);
    auto it = handles.find(key);
    if (it != handles.end()) return it->second.h;
    hipStreamCaptureStatus capture;
    TORCH_CHECK(hipStreamIsCapturing(stream, &capture) == hipSuccess);
    if (capture != hipStreamCaptureStatusNone) return nullptr;
    ScopedHandle handle;
    TORCH_CHECK(rocblas_create_handle(&handle.h) == rocblas_status_success);
    TORCH_CHECK(rocblas_set_stream(handle.h, stream) == rocblas_status_success);
    auto& entry = handles.try_emplace(key).first->second;
    std::swap(entry.h, handle.h);
    return entry.h;
}

// Only the M=80 grouped projection uses this 32x64 tile. Move BF16 bits
// unchanged from [8, 1024, 80] to [80, 8, 1024], including the final half tile.
__global__ void wo_castless_reorder(const uint16_t* __restrict__ input,
                                    uint16_t* __restrict__ output) {
    constexpr int rows = 32, cols = 64, m = 80, width = 8192;
    __shared__ __align__(8) uint16_t tile[cols][rows + 4];
    const int row0 = blockIdx.y * rows, col0 = blockIdx.x * cols;
#pragma unroll
    for (int z = threadIdx.x; z < rows * cols / 4; z += 256) {
        const int c = z / (rows / 4), r = (z % (rows / 4)) * 4;
        if (row0 + r < m)
            __builtin_memcpy(&tile[c][r], input + (col0 + c) * m + row0 + r, 4 * sizeof(uint16_t));
    }
    __syncthreads();
#pragma unroll
    for (int z = threadIdx.x; z < rows * cols / 4; z += 256) {
        const int r = z / (cols / 4), c = (z % (cols / 4)) * 4;
        if (row0 + r < m) {
            alignas(8) uint16_t v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = tile[c + i][r];
            __builtin_memcpy(output + (row0 + r) * width + col0 + c, v, sizeof(v));
        }
    }
}
}  // namespace

static std::optional<at::Tensor> project_impl(const at::Tensor& x, const at::Tensor& weight,
                                              int64_t solution, bool head, bool trans) {
    if (!x.is_cuda() || x.device() != weight.device() || !x.is_contiguous() ||
        !weight.is_contiguous() || x.scalar_type() != weight.scalar_type() ||
        (x.scalar_type() != at::kBFloat16 && x.scalar_type() != at::kFloat) ||
        (x.dim() != 2 && x.dim() != 3) || x.dim() != weight.dim() ||
        x.size(-1) != weight.size(trans ? -1 : -2) || x.size(0) < 1 ||
        x.size(0) > (head ? 640 : 80) || x.size(-1) < 1 || x.size(-1) > 16384 ||
        weight.size(-1) < 1 || weight.size(-1) > 32768 ||
        (x.dim() == 3 && (x.size(1) != 8 || weight.size(0) != 8)) || solution < 0 ||
        solution > INT32_MAX || ((uintptr_t(x.data_ptr()) | uintptr_t(weight.data_ptr())) & 15))
        return std::nullopt;
    c10::cuda::CUDAGuard guard(x.device());
    hipStream_t stream = at::cuda::getCurrentCUDAStream();
    auto h = current_handle(x.get_device(), stream);
    if (!h) return std::nullopt;
    int m = x.size(0), n = weight.size(trans ? -2 : -1), k = x.size(-1);
    const float alpha = 1.f, beta = 0.f;
    const auto dt =
        x.scalar_type() == at::kFloat ? rocblas_datatype_f32_r : rocblas_datatype_bf16_r;
    const auto nn = rocblas_operation_none;
    auto shape = x.sizes().vec();
    shape.back() = n;
    auto y = at::empty(shape, x.options());
    rocblas_status rc;
    if (x.dim() == 2) {
        rc = rocblas_gemm_ex(h, trans ? rocblas_operation_transpose : nn, nn, n, m, k, &alpha,
                             weight.data_ptr(), dt, trans ? k : n, x.data_ptr(), dt, k, &beta,
                             y.data_ptr(), dt, n, y.data_ptr(), dt, n, rocblas_datatype_f32_r,
                             rocblas_gemm_algo_solution_index, static_cast<int>(solution), 0);
    } else {
        rc = rocblas_gemm_strided_batched_ex(
            h, nn, nn, n, m, k, &alpha, weight.data_ptr(), dt, n, int64_t(n) * k, x.data_ptr(), dt,
            8 * k, k, &beta, y.data_ptr(), dt, 8 * n, n, y.data_ptr(), dt, 8 * n, n, 8,
            rocblas_datatype_f32_r, rocblas_gemm_algo_solution_index, static_cast<int>(solution),
            0);
    }
    if (rc != rocblas_status_success) return std::nullopt;
    return y;
}
std::optional<at::Tensor> project(const at::Tensor& x, const at::Tensor& weight, int64_t solution) {
    return project_impl(x, weight, solution, false, false);
}
std::optional<at::Tensor> project_head(const at::Tensor& x, const at::Tensor& weight,
                                       int64_t solution, bool trans) {
    if (x.dim() != 2 || weight.dim() != 2 || x.scalar_type() != at::kBFloat16 ||
        x.size(1) != 4096 || weight.size(trans ? 0 : 1) != 16384 || x.size(0) % 8 != 0)
        return std::nullopt;
    return project_impl(x, weight, solution, true, trans);
}

std::optional<at::Tensor> project_ordered(const at::Tensor& x, const at::Tensor& weight,
                                          int64_t solution, int64_t partitions, int64_t reorder) {
    if (!x.is_cuda() || x.device() != weight.device() || !x.is_contiguous() ||
        !weight.is_contiguous() || x.scalar_type() != weight.scalar_type() ||
        (x.scalar_type() != at::kBFloat16 && x.scalar_type() != at::kFloat) ||
        (x.dim() != 2 && x.dim() != 3) || x.dim() != weight.dim() ||
        x.size(-1) != weight.size(-1) || x.size(0) < 1 || x.size(0) > 80 || solution <= 0 ||
        solution > INT32_MAX || ((uintptr_t(x.data_ptr()) | uintptr_t(weight.data_ptr())) & 15))
        return std::nullopt;

    const bool grouped = x.dim() == 3;
    const auto m = x.size(0), n = weight.size(-2), k = x.size(-1);
    if (grouped) {
        if (x.size(1) != 8 || weight.size(0) != 8 || n != 1024 || k != 4096 ||
            x.scalar_type() != at::kBFloat16 || partitions != 0 ||
            (m != 65 && m != 70 && m != 75 && m != 80) || reorder != (m == 80 ? 3 : 0))
            return std::nullopt;
    } else if (reorder != 0 || (partitions != 2 && partitions != 4 && partitions != 8) || n < 1 ||
               n > 4096 || n % partitions || (k != 4096 && k != 8192)) {
        return std::nullopt;
    }

    c10::cuda::CUDAGuard guard(x.device());
    hipStream_t stream = at::cuda::getCurrentCUDAStream();
    auto h = current_handle(x.get_device(), stream);
    if (!h) return std::nullopt;

    // Column-major rocBLAS TN. For 2-D projections split the output channels,
    // broadcast X and write directly into disjoint slices of each output row.
    // Grouped projections swap A/B and produce contiguous [group, N, M].
    const int rows = grouped ? m : n / partitions;
    const int cols = grouped ? n : m;
    const int ld = grouped ? m : n;
    const int64_t stride = grouped ? m * n : rows;
    auto result = grouped ? at::empty({8, n, m}, x.options()) : at::empty({m, n}, x.options());
    const float one = 1.f, zero = 0.f;
    const auto dt =
        x.scalar_type() == at::kFloat ? rocblas_datatype_f32_r : rocblas_datatype_bf16_r;
    const auto status = rocblas_gemm_strided_batched_ex(
        h, rocblas_operation_transpose, rocblas_operation_none, rows, cols, k, &one,
        grouped ? x.data_ptr() : weight.data_ptr(), dt, grouped ? 8 * k : k, grouped ? k : rows * k,
        grouped ? weight.data_ptr() : x.data_ptr(), dt, k, grouped ? k * n : 0, &zero,
        result.data_ptr(), dt, ld, stride, result.data_ptr(), dt, ld, stride,
        grouped ? 8 : partitions, rocblas_datatype_f32_r, rocblas_gemm_algo_solution_index,
        static_cast<int>(solution), 0);
    if (status != rocblas_status_success) return std::nullopt;
    if (!grouped) return result;
    if (!reorder) return result.permute({2, 0, 1}).contiguous();

    auto out = at::empty({m, 8, n}, x.options());
    wo_castless_reorder<<<dim3(8192 / 64, (80 + 31) / 32), 256, 0, stream>>>(
        static_cast<const uint16_t*>(result.data_ptr()), static_cast<uint16_t*>(out.data_ptr()));
    TORCH_CHECK(hipGetLastError() == hipSuccess, "ordered BF16 projection reorder launch failed");
    return out;
}
}  // namespace lightop::nn_linear
