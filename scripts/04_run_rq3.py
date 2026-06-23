#!/usr/bin/env python3
"""Step 04 -- RQ3: stability (Nogueira) + cross-version transfer."""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cafs.config import load_config            # noqa: E402
from cafs.experiments import run_rq3           # noqa: E402

if __name__ == "__main__":
    out = run_rq3(load_config())
    print(out["stability"].groupby("selector")["stability"].mean().round(3))
