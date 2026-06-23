#!/usr/bin/env python3
"""Generate a tiny synthetic TuxKConfig x DIMACS world for the smoke test.

Creates, under ``data/synthetic/``:
  * cached TuxKConfig parquet frames for two fake versions (9.0, 9.1)
  * matching tiny DIMACS files (KMax) + cross-reference CSVs
  * a ``config_smoke.yaml`` at the repo root pointing at this world

The design encodes the paper's hypothesis so the pipeline produces sensible
output: a handful of "hub" options both (a) drive the synthetic binary size
and (b) sit at the centre of the constraint graph (they force many downstream
options on, giving them high forcing-reach).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
SYN = ROOT / "data" / "synthetic"
N_OPTIONS = 40
N_CONFIGS = 600
HUBS = [0, 1, 2, 3, 4]          # influential + structurally central
FORCES = {0: [5, 6, 7, 8], 1: [9, 10, 11], 2: [12, 13, 14, 15],
          3: [16, 17], 4: [18, 19, 20]}
MUTEX = [(21, 22), (23, 24)]
CORE_OPT = 25                    # made true by a unit clause -> backbone core


def _option_name(i: int) -> str:
    return f"OPT_{i}"


def make_tux_frame(seed: int) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    cols = {f"OPT_{i}": rng.randint(0, 2, N_CONFIGS) for i in range(N_OPTIONS)}
    X = pd.DataFrame(cols)
    # hubs drive size; downstream forced options add a little; noise on top
    size = 10.0 + np.zeros(N_CONFIGS)
    coefs = {0: 6.0, 1: 5.0, 2: 4.5, 3: 3.0, 4: 2.5}
    for h, c in coefs.items():
        size += c * X[f"OPT_{h}"].values
        for t in FORCES[h]:
            size += 0.4 * X[f"OPT_{t}"].values
    size += rng.normal(0, 0.8, N_CONFIGS)
    X.insert(0, "vmlinux", size)
    # a couple of decoy target/bookkeeping columns the loader should drop
    X["GZIP-vmlinux"] = size * 0.4
    X["Sum_Enabled_Options"] = X[[f"OPT_{i}" for i in range(N_OPTIONS)]].sum(axis=1)
    return X


def make_dimacs(path: Path) -> None:
    lines = []
    n_vars = N_OPTIONS + 3          # + 3 Tseitin auxiliaries
    clauses = []
    # comment map: var i (1-based) -> CONFIG_OPT_{i-1}
    for i in range(1, N_OPTIONS + 1):
        lines.append(f"c {i} CONFIG_{_option_name(i - 1)}")
    for j in range(N_OPTIONS + 1, n_vars + 1):
        lines.append(f"c {j} k!{j}")     # Tseitin auxiliaries (must be ignored)

    def var(opt_idx: int) -> int:
        return opt_idx + 1

    # forcing clauses {-hub, target}: hub -> target
    for h, targets in FORCES.items():
        for t in targets:
            clauses.append([-var(h), var(t)])
    # mutex clauses {-a, -b}
    for a, b in MUTEX:
        clauses.append([-var(a), -var(b)])
    # a few larger clauses to give the VIG some structure / clustering
    clauses.append([var(5), var(6), var(7)])
    clauses.append([var(9), var(10), var(11)])
    clauses.append([-var(12), var(13), var(14), var(15)])
    # link a Tseitin var in (it must be filtered out at option level)
    clauses.append([-var(0), N_OPTIONS + 1])
    # unit clause -> OPT_25 is core (backbone)
    clauses.append([var(CORE_OPT)])

    header = f"p cnf {n_vars} {len(clauses)}"
    body = "\n".join(" ".join(map(str, c)) + " 0" for c in clauses)
    path.write_text("\n".join(lines) + f"\n{header}\n" + body + "\n")


def make_xref(path: Path) -> None:
    rows = [{"Feature": f"CONFIG_{_option_name(i)}",
             "KConfigReaderId": i + 1, "KMaxId": i + 1}
            for i in range(N_OPTIONS)]
    pd.DataFrame(rows).to_csv(path, index=False)


def main() -> int:
    dimacs_dir = SYN / "dimacs_dataset" / "dimacs"
    xref_dir = SYN / "dimacs_dataset" / "features_and_variable_ids"
    cache_dir = SYN / "cache"
    for d in (dimacs_dir, xref_dir, cache_dir,
              SYN / "structure", SYN / "results", SYN / "figures"):
        d.mkdir(parents=True, exist_ok=True)

    versions = {"9.0": 0, "9.1": 1}
    for vname, seed in versions.items():
        tok = "LinuxX8664__" + vname.replace(".", "-")
        make_dimacs(dimacs_dir / f"{tok}__KMax.dimacs")
        make_xref(xref_dir / f"{tok}.csv")
        frame = make_tux_frame(seed)
        frame.to_parquet(cache_dir / f"tux_{vname.replace('.', '-')}.parquet")
        print(f"  synthetic {vname}: tux={frame.shape}, dimacs+xref written")

    # write a smoke config
    smoke = {
        "paths": {
            "dimacs_root": "data/synthetic/dimacs_dataset",
            "cache_dir": "data/synthetic/cache",
            "structure_dir": "data/synthetic/structure",
            "results_dir": "data/synthetic/results",
            "figures_dir": "data/synthetic/figures",
        },
        "versions": [
            {"name": "9.0", "openml_id": None, "dimacs_token": "LinuxX8664__9-0"},
            {"name": "9.1", "openml_id": None, "dimacs_token": "LinuxX8664__9-1"},
        ],
        "translator": "KMax",
        "target": "vmlinux",
        "target_columns": ["vmlinux", "GZIP-vmlinux"],
        "drop_columns": ["Sum_Enabled_Options", "Version"],
        "structure": {"max_arity_for_pairs": 64, "reach_cap": 500,
                      "exact_betweenness": True, "betweenness_pivots": 64,
                      "community_backend": "louvain", "backbone_mode": "unit",
                      "backbone_sat_var_limit": 5000},
        "composite_weights": {"pagerank": 1.0, "strength": 1.0,
                              "impl_out_reach": 1.0, "eigenvector": 0.5,
                              "kcore": 0.5},
        "experiment": {
            "n_seeds": 3, "test_size": 0.2, "base_seed": 42,
            "predictors": ["rf"],
            "selectors": ["all", "variance", "mutual_info", "lasso", "rf_sfm",
                          "shap", "struct_only", "cafs_filter", "cafs_prior",
                          "cafs_group", "cafs_combined"],
            "top_k": 8, "prefilter_p": 20,
            "alpha_grid": [0.0, 0.5, 1.0], "n_jobs": 1,
        },
        "predictor_params": {
            "rf": {"n_estimators": 40, "n_jobs": 1},
            "hgbr": {"max_iter": 100, "learning_rate": 0.1},
        },
        "logging": {"level": "INFO"},
    }
    with open(ROOT / "config_smoke.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump(smoke, fh, sort_keys=False)
    print("  wrote config_smoke.yaml")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
