// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "communication.h"
#include "moe_int8_ipc.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <hip/hip_runtime.h>

#include <cmath>

namespace lightop::communication {
namespace {
using namespace moe_ipc;

constexpr int kGroup = 256;
constexpr int kItems = kGroup / kWave;
constexpr int kRowWaves = 4;
constexpr int kRowThreads = kRowWaves * kWave;
constexpr int kRowPacks = kHidden / (kRowThreads * kItems);
static_assert(kRowThreads * kItems * kRowPacks == kHidden);
using Bf16x4 = uint16_t __attribute__((ext_vector_type(4)));

__device__ __forceinline__ uint16_t bf16_bits(float value) {
    const uint32_t bits = __float_as_uint(value);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return 0x7fc0;
    }
    return (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
}

__device__ __forceinline__ float bf16_float(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

template <bool aligned>
__device__ __forceinline__ void send_row(const int64_t* peers, const uint16_t* down, int cap,
                                         int rank, int origin, int token, int local_row,
                                         float local_weight) {
    const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
    if (__ballot(local_row >= 0) == 0) return;
    float partial[kRowPacks][kItems] = {};
    for (int slot = 0; slot < kTopK; ++slot) {
        const int row = __shfl(local_row, slot, kWave);
        if (row >= 0) {
            const float weight = __shfl(local_weight, slot, kWave);
            const uint16_t* row_data = down + static_cast<int64_t>(row) * kHidden;
#pragma unroll
            for (int pack = 0; pack < kRowPacks; ++pack) {
                const int h = (tid + pack * kRowThreads) * kItems;
                Bf16x4 values;
                if constexpr (aligned) {
                    values = *reinterpret_cast<const Bf16x4*>(row_data + h);
                } else {
#pragma unroll
                    for (int i = 0; i < kItems; ++i) {
                        values[i] = row_data[h + i];
                    }
                }
#pragma unroll
                for (int i = 0; i < kItems; ++i) {
                    partial[pack][i] = fmaf(bf16_float(values[i]), weight, partial[pack][i]);
                }
            }
        }
    }

    // Round the FP32 weighted partial to BF16 before selecting the row scale.
    float maximum = 0.0f;
#pragma unroll
    for (int pack = 0; pack < kRowPacks; ++pack) {
#pragma unroll
        for (int i = 0; i < kItems; ++i) {
            partial[pack][i] = bf16_float(bf16_bits(partial[pack][i]));
            maximum = fmaxf(maximum, fabsf(partial[pack][i]));
        }
    }
    for (int offset = kWave / 2; offset > 0; offset /= 2) {
        maximum = fmaxf(maximum, __shfl_xor(maximum, offset, kWave));
    }
    __shared__ float wave_max[kRowWaves];
    if (lane == 0) {
        wave_max[wave] = maximum;
    }
    __syncthreads();
    maximum = fmaxf(fmaxf(wave_max[0], wave_max[1]), fmaxf(wave_max[2], wave_max[3]));
    const float scale = fmaxf(maximum / 127.0f, 1.0e-20f);
    const float inverse_scale = 1.0f / scale;

    auto* bytes = reinterpret_cast<uint8_t*>(peers[origin]);
    auto* scales = reinterpret_cast<float*>(bytes + static_cast<int64_t>(kRanks) * cap * kHidden);
    const int64_t destination = static_cast<int64_t>(rank) * cap + token;
#pragma unroll
    for (int pack = 0; pack < kRowPacks; ++pack) {
        uint32_t packed = 0;
#pragma unroll
        for (int i = 0; i < kItems; ++i) {
            const float value = partial[pack][i];
            const float absolute = fabsf(value);
            float shifted = fmaf(absolute, inverse_scale, 0.5f);
            // Recheck half-way cases against the division-based rounding rule.
            if (fabsf(shifted - nearbyintf(shifted)) <= 0x1p-14f) {
                shifted = absolute / scale + 0.5f;
            }
            const int magnitude = static_cast<int>(fminf(floorf(shifted), 127.0f));
            const auto quantized = static_cast<uint8_t>(value < 0 ? -magnitude : magnitude);
            packed |= static_cast<uint32_t>(quantized) << (i * 8);
        }
        const int h = (tid + pack * kRowThreads) * kItems;
        *reinterpret_cast<uint32_t*>(bytes + destination * kHidden + h) = packed;
    }
    if (tid == 0) {
        scales[destination] = scale;
    }
}

__global__ void publish_routes(Route* meta, const int64_t* ids, const float* weights, int tokens,
                               int capacity) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (!i) meta[capacity * kTopK] = {tokens, 0.f};
    if (i < tokens * kTopK) {
        const int64_t id = ids[i];
        meta[i] = {id >= 0 && id < kExperts ? static_cast<int>(id) : -1, weights[i]};
    }
}

// Each physical expert has a source-ordered list of (offset, count) pairs.
// Only the matching origin's segment is searched. A zero weight is a valid route.
template <int Lanes>
__device__ __forceinline__ int find_row(const int32_t* source, const int64_t* ranges, int capacity,
                                        int rank, int origin, int token, int physical, int lane) {
    const unsigned expert = static_cast<unsigned>(physical) - rank * kLocalExperts;
    if (expert >= kLocalExperts) return -1;
    const uint64_t segment = ranges[expert * kRanks + origin];
    const uint32_t count = static_cast<uint32_t>(segment);
    const uint32_t begin = segment >> 32;
    const unsigned stride = kRanks * capacity;
    if (count > static_cast<unsigned>(capacity) || begin > stride - count) return -1;

    const int first = expert * stride + begin;
    for (int j = lane; j < static_cast<int>(count); j += Lanes) {
        if (source[first + j] == token) return first + j;
    }
    return -1;
}

template <bool aligned, bool parallel>
__global__ void send_compact(const int64_t* metadata, const int64_t* peers, const uint16_t* down,
                             const int32_t* source, const int64_t* ranges, int cap, int rank) {
    const int origin = (blockIdx.x + rank) & (kRanks - 1);
    const auto* routes = reinterpret_cast<const Route*>(metadata[origin]);
    const int rows = min(cap, routes[cap * kTopK].expert);
    const int tid = threadIdx.x, lane = tid % kWave;
    __shared__ int matched[kTopK];
    __shared__ float weights[kTopK];
    // A rank with no local tokens may still have expert rows for other ranks.
    for (int token = blockIdx.y; token < rows; token += gridDim.y) {
        if constexpr (parallel) {
            // Eight lanes search a segment, then share its row with all four waves.
            if (tid < kWave) {
                const int s = lane / 8, sub = lane % 8;
                const auto route = routes[token * kTopK + (s < kTopK ? s : 0)];
                int row = s < kTopK ? find_row<8>(source, ranges, cap, rank, origin, token,
                                                  route.expert, sub)
                                    : -1;
#pragma unroll
                for (int d = 4; d; d /= 2) row = max(row, __shfl_down(row, d, 8));
                if (!sub && s < kTopK) {
                    matched[s] = row;
                    weights[s] = route.weight;
                }
            }
        } else if (tid < kTopK) {
            const auto route = routes[token * kTopK + tid];
            matched[tid] = find_row<1>(source, ranges, cap, rank, origin, token, route.expert, 0);
            weights[tid] = route.weight;
        }
        __syncthreads();
        send_row<aligned>(peers, down, cap, rank, origin, token, lane < kTopK ? matched[lane] : -1,
                          lane < kTopK ? weights[lane] : 0.0f);
        if (token + gridDim.y < rows) __syncthreads();
    }
}

}  // namespace

void moe_int8_combine_compact(const at::Tensor& peer_meta, const at::Tensor& peer_data,
                              const at::Tensor& peer_epoch, int64_t meta, int64_t data,
                              int64_t epoch, const at::Tensor& down, const at::Tensor& src,
                              const at::Tensor& ranges, const at::Tensor& ids,
                              const at::Tensor& weights, const at::Tensor& out, int64_t rank,
                              int64_t capacity, int64_t meta_bytes, int64_t data_bytes,
                              int64_t epoch_bytes, bool published) {
    using namespace moe_ipc;
    TORCH_CHECK(rank >= 0 && rank < kRanks && capacity > 0 && capacity <= kCapacity &&
                    down.is_cuda() && ids.dim() == 2 && ids.size(0) <= capacity,
                "Invalid EP8 compact combine rank, device, token count or capacity");
    const auto device = down.device();
    const auto tokens = ids.size(0);
    check_tensor(peer_meta, device, at::kLong, {kRanks}, "peer_meta");
    check_tensor(peer_data, device, at::kLong, {kRanks}, "peer_data");
    check_tensor(peer_epoch, device, at::kLong, {kRanks}, "peer_epoch");
    check_tensor(down, device, at::kBFloat16, {kExperts * capacity, kHidden}, "down");
    check_tensor(src, device, at::kInt, {kLocalExperts, kRanks * capacity}, "src");
    check_tensor(ranges, device, at::kLong, {kLocalExperts, kRanks}, "ranges");
    check_tensor(ids, device, at::kLong, {tokens, kTopK}, "ids");
    check_tensor(weights, device, at::kFloat, {tokens, kTopK}, "weights");
    check_tensor(out, device, at::kBFloat16, {tokens, kHidden}, "out");
    const auto required = kRanks * capacity * (kHidden + static_cast<int64_t>(sizeof(float)));
    check_disjoint({peer_meta, peer_data, peer_epoch, down, src, ranges, ids, weights, out,
                    Region::metadata(meta, meta_bytes, capacity),
                    Region(data, data_bytes, required, alignof(uint32_t)),
                    Region(epoch, epoch_bytes, 128, alignof(uint32_t))});

    const c10::cuda::CUDAGuard guard(device);
    const auto stream = at::cuda::getCurrentCUDAStream(down.get_device()).stream();
    // When paired, dispatch's system-scope barrier published the same immutable
    // routes and ordered the preceding receive before reuse of the INT8 buffer.
    if (!published) {
        const auto blocks = tokens ? (tokens * kTopK + 127) / 128 : 1;
        publish_routes<<<blocks, 128, 0, stream>>>(reinterpret_cast<Route*>(meta),
                                                   ids.data_ptr<int64_t>(),
                                                   weights.data_ptr<float>(), tokens, capacity);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        ipc_barrier(peer_epoch, epoch, rank);
    }

    const auto* values = reinterpret_cast<const uint16_t*>(down.data_ptr<at::BFloat16>());
    const auto* metadata = peer_meta.data_ptr<int64_t>();
    const auto* peers = peer_data.data_ptr<int64_t>();
    const auto* source = src.data_ptr<int32_t>();
    const auto* layout = ranges.data_ptr<int64_t>();
    const dim3 grid(kRanks, tokens ? tokens : 1);
    if (reinterpret_cast<uintptr_t>(values) % alignof(Bf16x4)) {
        send_compact<false, false><<<grid, kRowThreads, 0, stream>>>(
            metadata, peers, values, source, layout, capacity, rank);
    } else if (tokens >= 13 && tokens != 70) {
        send_compact<true, true><<<grid, kRowThreads, 0, stream>>>(metadata, peers, values, source,
                                                                   layout, capacity, rank);
    } else {
        send_compact<true, false><<<grid, kRowThreads, 0, stream>>>(metadata, peers, values, source,
                                                                    layout, capacity, rank);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    // Never elide this barrier. All peers must finish reading route metadata
    // and writing their rank partials before any rank consumes its contributions.
    ipc_barrier(peer_epoch, epoch, rank);
    moe_int8_combine_receive(data, ids, out, std::nullopt, 1.0, capacity, kLocalExperts, kTopK,
                             1024, true);
}

}  // namespace lightop::communication
