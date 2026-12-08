# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Pack W4A8 expert rank partials into INT8 before peer writes."""

from .. import op
from ._peer import PrefillPeerBuffer

class Int8RankPartials:
    """Float-weighted EP8 rank partials with groupwise INT8 transport.

    All ranks call send, barrier, receive, in the same order. Route and expert
    buffers belong to the caller and live through the receive on its stream.
    """

    BLOCK = 256

    def __init__(self, group, cap, hidden, device, *, peer_sync=True, control_group=None):
        if cap <= 0 or hidden <= 0 or hidden % self.BLOCK or group.size() != 8:
            raise ValueError("INT8 rank partials require EP8 and H divisible by 256")
        self.cap, self.hidden = cap, hidden
        self.ranks, self.rank = group.size(), group.rank()
        self.tiles = hidden // self.BLOCK
        nbytes = self.ranks * cap * (hidden + self.tiles * 4)
        self.buffer = PrefillPeerBuffer(
            group, nbytes, device, control_group=control_group,
            data_fine_grained=True, peer_sync=peer_sync,
        )

    def send(
        self, inverse, weights, down, topk, *, num_warps=4, groups_per_cta=32,
        skip_invalid_routes=False,
    ):
        self.buffer.start()
        # The native kernel skips invalid routes for either legacy tuning setting.
        op.prefill_int8_combine_send(
            self.buffer.peers, inverse, weights, down, self.cap, self.hidden,
            self.rank, topk, groups_per_cta, num_warps,
        )

    def barrier(self):
        """Make each rank's partial visible before receiving."""
        self.buffer.barrier()

    def receive(
        self, ids, output, local_experts, topk, *, receive_block=1024,
        routed_scaling_factor=1.0, shared_output=None,
    ):
        if output.shape[0]:
            op.prefill_int8_combine_receive(
                self.buffer.storage.value, ids, output, shared_output,
                routed_scaling_factor, self.cap, local_experts, topk, receive_block,
            )
        self.buffer.finish()
