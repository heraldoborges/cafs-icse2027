#!/usr/bin/env python3
"""Step 02 -- RQ1: structure vs empirical importance / size effect."""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cafs.config import load_config            # noqa: E402
from cafs.experiments import run_rq1           # noqa: E402

if __name__ == "__main__":
    df = run_rq1(load_config())
    print(df[df["metric"] != "_backbone_summary"]
          .groupby("metric")["spearman_importance"].mean().round(3))
