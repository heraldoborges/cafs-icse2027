#!/usr/bin/env python3
"""Step 01 -- build structural metrics from the DIMACS formulas.

Parses each LinuxX8664 DIMACS file, builds the option-level VIG and the
directed forcing-implication graph, computes all centralities/communities/
backbone flags, and caches one parquet per version under structure_dir.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cafs.config import load_config                       # noqa: E402
from cafs.experiments import available_versions           # noqa: E402
from cafs.structure import compute_structural_metrics     # noqa: E402


def main() -> int:
    cfg = load_config()
    versions = available_versions(cfg)
    if not versions:
        print("No versions with DIMACS files found. Run 00_download_data.py first.")
        return 1
    for v in versions:
        df = compute_structural_metrics(cfg, v, force="--force" in sys.argv)
        print(f"[{v}] {len(df)} options | "
              f"median impl_out_reach={df['impl_out_reach'].median():.0f} | "
              f"#communities={df['community_id'].nunique()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
