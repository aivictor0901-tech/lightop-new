// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifdef LIGHTOP_HAS_RCCL
#include "prefill_two_node_gather.h"

#include "prefill_peer_epoch.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstring>
#include <limits>

#if __has_include(<rccl/rccl.h>)
#include <rccl/rccl.h>
#else
#include <rccl.h>
#endif

namespace lightop::communication {
namespace {

constexpr int kThreads = 256;
constexpr int kVectorBytes = 16;

void check_rccl(ncclResult_t status) {
    TORCH_CHECK(status == ncclSuccess, "Two-node Prefill gather: ", ncclGetErrorString(status));
}

template <int Local, bool Interleave>
__global__ void pull_pairs(const int64_t* peers, uint4* output, int slot,
                           int count, int row, int local_rank) {
    constexpr int world = 2 * Local;
    const int rank = (blockIdx.y + local_rank) % world;
    const auto* source = reinterpret_cast<const uint4*>(peers[rank % Local])
                         + slot + (rank / Local) * count;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        const int target = Interleave ? (i / row * world + rank) * row + i % row
                                      : rank * count + i;
        output[target] = source[i];
    }
}

template <int Local>
void launch_pull(const int64_t* peers, uint4* output, int slot, int count, int row,
                 int rank, bool interleave, hipStream_t stream) {
    const dim3 grid(std::min(128, (count + kThreads - 1) / kThreads), 2 * Local);
    if (interleave) {
        pull_pairs<Local, true><<<grid, kThreads, 0, stream>>>(
            peers, output, slot, count, row, rank);
    } else {
        pull_pairs<Local, false><<<grid, kThreads, 0, stream>>>(
            peers, output, slot, count, row, rank);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace

std::string prefill_pair_unique_id() {
    ncclUniqueId id{};
    check_rccl(ncclGetUniqueId(&id));
    return {reinterpret_cast<const char*>(&id), sizeof(id)};
}

int64_t prefill_pair_open(const std::string& encoded_id, int64_t node, int64_t device) {
    TORCH_CHECK(encoded_id.size() == sizeof(ncclUniqueId) && (node == 0 || node == 1),
                "Invalid two-node Prefill gather communicator parameters");
    const c10::cuda::CUDAGuard guard(c10::Device(c10::kCUDA, device));
    ncclUniqueId id;
    std::memcpy(&id, encoded_id.data(), sizeof(id));
    ncclComm_t comm{};
    check_rccl(ncclCommInitRank(&comm, 2, id, static_cast<int>(node)));
    return reinterpret_cast<int64_t>(comm);
}

void prefill_pair_close(int64_t communicator) {
    TORCH_CHECK(communicator != 0, "Invalid two-node Prefill gather communicator");
    check_rccl(ncclCommDestroy(reinterpret_cast<ncclComm_t>(communicator)));
}

void prefill_two_node_gather(const at::Tensor& output, const at::Tensor& shard,
                             const at::Tensor& peers, const at::Tensor& flags,
                             int64_t communicator, int64_t staging_address,
                             int64_t flag_address, int64_t slot_bytes,
                             int64_t local_rank, bool interleave) {
    const int64_t local_size = peers.numel();
    const int64_t bytes = shard.nbytes();
    TORCH_CHECK(shard.is_cuda() && shard.is_contiguous() && shard.dim() > 0 && bytes > 0 &&
                output.device() == shard.device() && output.is_contiguous() &&
                shard.scalar_type() == output.scalar_type(),
                "Expected contiguous device shards and a matching output");
    TORCH_CHECK((local_size == 4 || local_size == 8) && local_rank >= 0 &&
                local_rank < local_size && output.numel() / (2 * local_size) == shard.numel() &&
                output.numel() % (2 * local_size) == 0 && peers.dim() == 1 &&
                peers.is_contiguous() && peers.scalar_type() == at::kLong &&
                peers.device() == shard.device() && flags.sizes() == peers.sizes() &&
                flags.is_contiguous() && flags.scalar_type() == at::kLong &&
                flags.device() == shard.device(),
                "Invalid two-node Prefill gather peer group or output shape");
    const int64_t row_bytes = interleave ? bytes / shard.size(0) : bytes;
    TORCH_CHECK(communicator != 0 && staging_address != 0 && flag_address != 0 &&
                flag_address % alignof(uint32_t) == 0 && slot_bytes >= 0 &&
                bytes <= std::numeric_limits<int>::max() / (2 * local_size) &&
                slot_bytes <= std::numeric_limits<int>::max() - 2 * bytes &&
                slot_bytes % kVectorBytes == 0 && staging_address % kVectorBytes == 0 &&
                bytes % kVectorBytes == 0 && row_bytes % kVectorBytes == 0 &&
                reinterpret_cast<uintptr_t>(shard.data_ptr()) % kVectorBytes == 0 &&
                reinterpret_cast<uintptr_t>(output.data_ptr()) % kVectorBytes == 0,
                "Invalid two-node Prefill gather capacity, slot, or alignment");

    const c10::cuda::CUDAGuard guard(shard.device());
    const auto stream = at::cuda::getCurrentCUDAStream(shard.get_device()).stream();
    auto* staging = reinterpret_cast<char*>(staging_address) + slot_bytes;
    check_rccl(ncclAllGather(shard.data_ptr(), staging, bytes, ncclUint8,
                             reinterpret_cast<ncclComm_t>(communicator), stream));
    prefill_peer_epoch(flags, flag_address, local_rank);
    const auto* addresses = peers.data_ptr<int64_t>();
    auto* target = reinterpret_cast<uint4*>(output.data_ptr());
    const int slot = slot_bytes / kVectorBytes;
    const int count = bytes / kVectorBytes;
    const int row = row_bytes / kVectorBytes;
    if (local_size == 4) {
        launch_pull<4>(addresses, target, slot, count, row, local_rank, interleave, stream);
    } else {
        launch_pull<8>(addresses, target, slot, count, row, local_rank, interleave, stream);
    }
}

} // namespace lightop::communication
#endif // LIGHTOP_HAS_RCCL
