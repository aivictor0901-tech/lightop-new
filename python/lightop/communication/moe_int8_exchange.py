# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Paired rowwise INT8 expert exchange for a single eight-rank IPC group."""

from typing import NamedTuple

import torch
import torch.distributed as dist

from .. import op
from .ipc_peer_buffer import IpcPeerBuffer


class _Partition(NamedTuple):
    peers: torch.Tensor
    address: int
    size: int


def _layout(capacity: int, page_bytes: int):
    # Dispatch has its own two slots and epoch. Combine needs a separate
    # epoch, a row-count sentinel and one FP32 scale per rank partial.
    sizes = (page_bytes, (6 * capacity + 1) * 8, 8 * capacity * (4096 + 4), 128)
    position, regions = 0, []
    for size in sizes:
        regions.append((position, size))
        position += (size + 255) & ~255
    return position, regions


class MoeInt8Exchange:
    """Collectively construct on one gfx936 host before capturing a graph.

    Each rank must call dispatch and combine in pairs, even with zero input
    tokens. Use one ordered stream per pair, no concurrent pairs or replays,
    and keep the object alive for all replays. The routes must contain distinct
    physical experts in [0, 512) or -1 for padding. Do not mutate routing
    tensors until combine completes. Only the counted expert rows are defined.

    All ranks must agree on capacity, group ordering and early_publish. With
    early_publish=False the same wire format is used, but the route metadata
    is published by combine with a separate barrier for comparison. The
    optional wave_prefix also uses the wave scan for batches of 40 or more.
    """

    def __init__(
        self,
        group,
        capacity: int,
        device: torch.device,
        *,
        control_group=None,
        early_publish: bool = True,
        wave_prefix: bool = False,
    ) -> None:
        device = torch.device(device)
        control = group if control_group is None else control_group
        if group.size() != 8 or control.size() != 8:
            raise ValueError("MoeInt8Exchange requires eight ranks")
        if device.type != "cuda":
            raise ValueError("Initialize the HCU exchange before graph capture")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                raise ValueError("Initialize the HCU exchange before graph capture")
            arch = getattr(torch.cuda.get_device_properties(device), "gcnArchName", "")
            page_bytes = op.moe_int8_dispatch_workspace_bytes()
            info = (
                arch.split(":")[0],
                capacity,
                bool(early_publish),
                page_bytes,
                bool(wave_prefix),
            )
            membership = [None] * 8
            dist.all_gather_object(membership, (group.rank(), info), group=control)
            if (
                membership != [(i, info) for i in range(8)]
                or info[0] != "gfx936"
                or not isinstance(capacity, int)
                or not 1 <= capacity <= 128
                or page_bytes <= 0
            ):
                raise ValueError("Expected matching gfx936 ranks, capacity 1..128 and IPC layout")
            self.device, self.rank = device, group.rank()
            self.capacity, self._early = capacity, bool(early_publish)
            self._wave_prefix = bool(wave_prefix)
            self._pending = None
            # The metadata fits one in-flight pair. Reuse it across layers.
            self._source = torch.empty((64, 8 * capacity), dtype=torch.int32, device=device)
            self._ranges = torch.empty((64, 8), dtype=torch.int64, device=device)
            size, regions = _layout(capacity, page_bytes)
            self._storage = IpcPeerBuffer(
                group, size, device, control_group=control, data_fine_grained=True
            )
            base, peers = self._storage.storage.value, self._storage.peers
            self._page, self._meta, self._data, self._epoch = (
                _Partition(peers + offset if offset else peers, base + offset, nbytes)
                for offset, nbytes in regions
            )
            self._storage.finish()

    def dispatch(self, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor):
        """Return ((INT8 payload, FP32 scales), INT32 counts) in physical expert order.

        x is contiguous BF16 [N,4096]. ids and weights are contiguous INT64 and
        FP32 [N,6]. N can differ between ranks, up to the configured capacity.
        """
        if self._storage is None or self._pending is not None:
            raise RuntimeError("Closed exchange or unmatched dispatch")
        if (
            x.ndim != 2
            or x.size(1) != 4096
            or x.size(0) > self.capacity
            or ids.shape != (x.size(0), 6)
            or weights.shape != ids.shape
            or x.dtype != torch.bfloat16
            or ids.dtype != torch.int64
            or weights.dtype != torch.float32
            or any(t.device != self.device or not t.is_contiguous() for t in (x, ids, weights))
        ):
            raise ValueError("Invalid input, physical expert IDs or route weights")
        stream = torch.cuda.current_stream(self.device).cuda_stream
        rows = self.capacity * 8
        payload = x.new_empty((64, rows, 4096), dtype=torch.int8)
        scales = x.new_empty((64, rows, 1), dtype=torch.float32)
        counts = x.new_empty((64,), dtype=torch.int32)
        self._storage.start()
        op.moe_int8_dispatch(
            self._page.peers,
            self._page.address,
            self.rank,
            x,
            ids,
            payload,
            scales,
            counts,
            self._source,
            self._ranges,
            weights if self._early else None,
            self._meta.address if self._early else 0,
            self._meta.size if self._early else 0,
            self._page.size,
            self._wave_prefix,
        )
        self._pending = stream, ids, weights
        return (payload, scales), counts

    def combine(self, down: torch.Tensor, *, out: torch.Tensor | None = None):
        """Combine BF16 expert outputs [64,8*capacity,4096] into BF16 [N,4096]."""
        if self._pending is None:
            raise RuntimeError("Combine requires a matching dispatch")
        stream, ids, weights = self._pending
        if torch.cuda.current_stream(self.device).cuda_stream != stream:
            raise RuntimeError("Dispatch and combine must execute on the same stream")
        if down.shape != (64, 8 * self.capacity, 4096) or not down.is_contiguous():
            raise ValueError("Expert rows must retain the dispatch layout")
        if out is None:
            out = down.new_empty((ids.size(0), 4096))
        op.moe_int8_combine_compact(
            self._meta.peers,
            self._data.peers,
            self._epoch.peers,
            self._meta.address,
            self._data.address,
            self._epoch.address,
            down.view(-1, 4096),
            self._source,
            self._ranges,
            ids,
            weights,
            out,
            self.rank,
            self.capacity,
            self._meta.size,
            self._data.size,
            self._epoch.size,
            self._early,
        )
        self._storage.finish()
        self._pending = None
        return out

    def close(self) -> None:
        """Collectively close once the last pair and all its replays are done."""
        if self._pending is not None:
            raise RuntimeError("Cannot release an exchange with unfinished expert work")
        if self._storage is not None:
            self._storage.close()
            self._storage = None
            self._source = self._ranges = None
            self._page = self._meta = self._data = self._epoch = None
