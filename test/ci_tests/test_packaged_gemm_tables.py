# SPDX-License-Identifier: Apache-2.0
"""Validate explicit selection of the 80-CU Decode resources."""

import csv
from pathlib import Path

from lightop import tuning
from lightop.utils import resource_path


def test_packaged_gfx936_decode(monkeypatch):
    root = Path(resource_path("configs", "GEMM_Tunning", "gfx936_80cu", "x3_decode"))
    lightop_cfg = root / "lightop.csv"
    with (root / "rocblas.csv").open(newline="") as f:
        rows = list(csv.DictReader(f, strict=True))
    assert len(rows) == 75
    assert all(int(row["solution_index"]) >= 0 for row in rows)
    assert len(
        {tuple(v for k, v in r.items() if k != "solution_index") for r in rows}
    ) == len(rows)
    tuning._table.cache_clear()
    try:
        monkeypatch.delenv("LIGHTOP_GEMM_CONFIG", raising=False)
        monkeypatch.delenv("LIGHTOP_GFX936_GEMM_CONFIG", raising=False)
        assert tuning._table("gfx936", 80)[0] != lightop_cfg
        monkeypatch.setenv("LIGHTOP_GEMM_CONFIG", str(lightop_cfg))
        tuning._table.cache_clear()
        path, choices = tuning._table("gfx936", 80)
        assert path == lightop_cfg
        assert len(choices) == 97
        assert sum(k[0] == "mhc_projection" for k in choices) == 2
        assert not tuning._table("gfx938", 80)[1]
        assert not tuning._table("gfx936", 64)[1]
    finally:
        tuning._table.cache_clear()
