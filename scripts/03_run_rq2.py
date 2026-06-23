#!/usr/bin/env python3
"""Step 03 -- RQ2: selector x predictor x seed comparison + significance."""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cafs.config import load_config            # noqa: E402
from cafs.experiments import run_rq2           # noqa: E402

if __name__ == "__main__":
    df = run_rq2(load_config())
    print(df.groupby("selector")["mape"].mean().sort_values().round(2))
