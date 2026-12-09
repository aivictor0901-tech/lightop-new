# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Two-node RCCL exchange and node-local HIP IPC gather for Prefill."""

import socket

import torch
import torch.distributed as dist

from .. import op
from ._peer import PrefillPeerBuffer


class TwoNodePrefillGather:
    """Gather across two contiguous blocks of four or eight ranks.

    All group members must call gather in the same order with equal shard
    shapes. Each rank submits the pair exchange, local barrier and pull on
    its current stream.
    """

    @staticmethod
    def is_available():
        return hasattr(op, "prefill_two_node_gather")

    def __init__(self, cpu_group, device, max_bytes):
        if not self.is_available():
            raise RuntimeError("Two-node Prefill gather requires a LightOp build with RCCL")
        size = cpu_group.size()
        if size not in (8, 16) or max_bytes <= 0 or max_bytes % 16:
            raise ValueError("Expected CP8 or CP16 and a 16-byte-aligned capacity")
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("Two-node Prefill gather requires an HCU device")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.local_size = size // 2
        self.max_bytes = max_bytes
        node, self.local_rank = divmod(cpu_group.rank(), self.local_size)

        hosts = [None] * size
        dist.all_gather_object(hosts, socket.gethostname(), group=cpu_group)
        if (
            len(set(hosts[:self.local_size])) != 1
            or len(set(hosts[self.local_size:])) != 1
            or hosts[0] == hosts[-1]
        ):
            raise ValueError("Expected two contiguous, equally sized node-local rank blocks")
        ranks = dist.get_process_group_ranks(cpu_group)
        start = node * self.local_size
        local = dist.new_group(
            ranks[start:start + self.local_size],
            backend="gloo",
            use_local_synchronization=True,
        )
        self._ipc = PrefillPeerBuffer(
            local, max_bytes * 2, self.device, local, peer_sync=True, double_buffer=True
        )
        ids = [None] * size
        uid = op.prefill_pair_unique_id() if node == 0 else None
        dist.all_gather_object(ids, uid, group=cpu_group)
        self._comm = op.prefill_pair_open(ids[self.local_rank], node, self.device.index)
        self._slot = 0

    def gather(self, output, shard, *, interleave=False):
        if not self._comm:
            raise RuntimeError("Two-node Prefill gather communicator is closed")
        if not 0 < shard.nbytes <= self.max_bytes:
            raise ValueError("Shard exceeds the two-node Prefill gather capacity")
        ipc = self._ipc
        # Once every local peer has published N+1, no peer can still be
        # reading N. N+2 then reuses the slot from N.
        ipc.start()
        op.prefill_two_node_gather(
            output, shard, ipc.peers, ipc.flags, self._comm,
            ipc.storage.value, ipc.flag_storage.value, self._slot * ipc.size,
            self.local_rank, interleave,
        )
        ipc.finish()
        self._slot ^= 1

    def close(self):
        if self._comm:
            self._ipc.completed.synchronize()
            op.prefill_pair_close(self._comm)
            self._comm = 0
