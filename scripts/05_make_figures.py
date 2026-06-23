#!/usr/bin/env python3
"""Step 05 -- render all paper figures and LaTeX tables from result CSVs."""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cafs.config import load_config            # noqa: E402
from cafs.plotting import make_all_figures     # noqa: E402

if __name__ == "__main__":
    make_all_figures(load_config())
    print("Figures and tables written.")
