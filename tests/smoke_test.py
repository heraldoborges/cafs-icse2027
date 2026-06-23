#!/usr/bin/env python3
"""End-to-end smoke test on synthetic data.

Runs the entire pipeline (structure -> RQ1 -> RQ2 -> RQ3 -> figures) against
the tiny synthetic world produced by ``make_synthetic.py``. This verifies that
every module imports, the data flow is correct, and all artifacts are written
-- without needing the multi-GB real datasets.

Exit code 0 == pipeline healthy.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main() -> int:
    # 1. (re)generate synthetic world
    subprocess.run([sys.executable, str(ROOT / "tests" / "make_synthetic.py")],
                   check=True)

    from cafs.config import load_config
    from cafs.experiments import (available_versions, run_rq1, run_rq2, run_rq3)
    from cafs.structure import compute_structural_metrics
    from cafs.plotting import make_all_figures

    cfg = load_config(ROOT / "config_smoke.yaml")
    versions = available_versions(cfg)
    assert versions, "no synthetic versions discovered"
    print(f"[smoke] versions: {versions}")

    # 2. structure
    for v in versions:
        s = compute_structural_metrics(cfg, v, force=True)
        assert len(s) > 0
        # Tseitin auxiliaries must have been filtered out
        assert not any(str(o).startswith("k!") for o in s.index)
        # hub OPT_0 must have positive forcing reach
        assert s.loc["OPT_0", "impl_out_reach"] > 0, "hub has no forcing reach"
        # OPT_25 must be flagged core (unit clause)
        assert bool(s.loc["OPT_25", "is_core"]), "backbone core not detected"
    print("[smoke] structure OK (Tseitin filtered, forcing-reach & backbone work)")

    # 3. RQ1
    rq1 = run_rq1(cfg, versions)
    assert not rq1.empty
    reach_rho = rq1[(rq1["metric"] == "impl_out_reach")]["spearman_importance"].mean()
    print(f"[smoke] RQ1 OK (mean rho impl_out_reach vs importance = {reach_rho:.3f})")

    # 4. RQ2
    rq2 = run_rq2(cfg, versions)
    assert not rq2.empty
    means = rq2.groupby("selector")["mape"].mean().sort_values()
    print("[smoke] RQ2 OK -- MAPE by selector:")
    print(means.round(3).to_string())

    # 5. RQ3
    out = run_rq3(cfg, versions)
    assert not out["stability"].empty
    assert not out["transfer"].empty
    print("[smoke] RQ3 OK -- stability by selector:")
    print(out["stability"].groupby("selector")["stability"].mean().round(3).to_string())

    # 6. figures
    make_all_figures(cfg)
    figs = list((cfg.figures_dir).glob("*.pdf"))
    tabs = list((cfg.figures_dir).glob("*.tex"))
    assert figs, "no figures produced"
    print(f"[smoke] figures OK -- {len(figs)} PDFs, {len(tabs)} LaTeX tables")

    print("\n[smoke] ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
