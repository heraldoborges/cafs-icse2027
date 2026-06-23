#!/usr/bin/env python3
"""Step 00 -- data acquisition & validation.

* Resolves/Discovers the OpenML dataset id for each configured Linux version
  and downloads + caches the TuxKConfig matrices.
* Checks that the unzipped DIMACS dataset (Zenodo record 19259177) is present
  and that the required LinuxX8664 files exist for each version.

It does NOT download the 5.1 GB Zenodo archive automatically (that is a manual,
bandwidth-heavy step). Instructions are printed if files are missing.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cafs.config import load_config            # noqa: E402
from cafs.data import TuxKConfigLoader, dimacs_file  # noqa: E402

ZENODO_URL = "https://zenodo.org/records/19259177/files/dataset.zip?download=1"


def main() -> int:
    cfg = load_config()
    loader = TuxKConfigLoader(cfg)

    print("== DIMACS dataset check ==")
    if not (cfg.dimacs_root / "dimacs").exists():
        print(f"  [!] {cfg.dimacs_root}/dimacs not found.")
        print(f"      Download the dataset (5.1 GB) and unzip it:")
        print(f"        mkdir -p {cfg.dimacs_root}")
        print(f"        curl -L '{ZENODO_URL}' -o dataset.zip")
        print(f"        unzip dataset.zip -d {cfg.dimacs_root}")
        print(f"      (expects dimacs/, features_and_variable_ids/, summary.csv)")
    else:
        for v in cfg.versions:
            try:
                p = dimacs_file(cfg, v.name, cfg.translator)
                print(f"  [ok] {v.name:5s} -> {p.name}")
            except FileNotFoundError:
                print(f"  [miss] {v.name:5s} -> no {v.dimacs_token}__{cfg.translator}.dimacs")

    print("\n== TuxKConfig (OpenML) download/cache ==")
    for v in cfg.versions:
        try:
            X, y = loader.load(v.name)
            print(f"  [ok] {v.name:5s} -> X={X.shape}, y in [{y.min():.1f}, {y.max():.1f}] MB")
        except Exception as exc:  # noqa: BLE001
            print(f"  [skip] {v.name:5s} -> {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
