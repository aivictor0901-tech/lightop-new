# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""HCU collectives and communication kernels for model inference."""

from ._peer import PrefillPeerBuffer

from .vocab import PrefillVocabExchange

from .moe import Int8RankPartials
from .two_node import TwoNodePrefillGather

__all__ = [
    "Int8RankPartials",
    "PrefillPeerBuffer",
    "PrefillVocabExchange",
    "TwoNodePrefillGather",
]
