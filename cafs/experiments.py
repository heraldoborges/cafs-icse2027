"""Experiment drivers.

RQ1  Does formal constraint structure carry information predictive of
     performance? -> correlate structural metrics with empirical RF
     importance and with single-option size effects.

RQ2  Does constraint-aware selection improve prediction over data-driven
     baselines? -> selector x predictor x seed grid; Friedman + Nemenyi.

RQ3  Does it improve stability and cross-version transfer? -> Nogueira
     stability across seeds/versions; transfer MAPE matrix.

Each driver writes tidy CSVs under ``results/`` consumed by ``plotting.py``.
"""
from __future__ import annotations

import logging
from itertools import product
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .config import Config
from .data import TuxKConfigLoader
from .metrics import (cliffs_delta, cliffs_magnitude, friedman_test,
                      average_ranks, nemenyi_cd, nogueira_stability,
                      selection_matrix, wilcoxon)
from .modeling import evaluate_once, transfer_once
from .selection import PROPOSED, get_selector
from .structure import compute_structural_metrics
from .selection import _rf_importance  # reuse fitted-importance helper

LOG = logging.getLogger("cafs.experiments")


# --------------------------------------------------------------------------
# shared data access
# --------------------------------------------------------------------------
def _load_version(cfg: Config, loader: TuxKConfigLoader, version: str):
    X, y = loader.load(version)
    struct = compute_structural_metrics(cfg, version)
    return X, y, struct


def available_versions(cfg: Config) -> List[str]:
    """Versions for which both a TuxKConfig dataset and a DIMACS file exist."""
    from .data import dimacs_file
    ok = []
    for v in cfg.versions:
        try:
            dimacs_file(cfg, v.name, cfg.translator)
            ok.append(v.name)
        except FileNotFoundError:
            LOG.warning("skipping %s: DIMACS file not found", v.name)
    return ok


# ==========================================================================
# RQ1
# ==========================================================================
STRUCTURAL_METRICS_FOR_RQ1 = [
    "pagerank", "strength", "degree", "eigenvector", "kcore",
    "betweenness", "impl_out_degree", "impl_out_reach", "clause_count",
]


def run_rq1(cfg: Config, versions: List[str] | None = None) -> pd.DataFrame:
    loader = TuxKConfigLoader(cfg)
    versions = versions or available_versions(cfg)
    rows = []
    seed = int(cfg.get("experiment", "base_seed", default=42))
    for v in versions:
        LOG.info("RQ1: version %s", v)
        X, y, struct = _load_version(cfg, loader, v)
        common = [c for c in X.columns if c in struct.index]
        if len(common) < 10:
            LOG.warning("RQ1 %s: only %d aligned options; skipping", v, len(common))
            continue
        imp = _rf_importance(X[common], y, seed)
        # single-option size effect: mean(size | opt=1) - mean(size | opt=0)
        effects = {}
        for c in common:
            on = y[X[c] == 1]
            off = y[X[c] == 0]
            if len(on) > 0 and len(off) > 0:
                effects[c] = abs(on.mean() - off.mean())
            else:
                effects[c] = np.nan
        eff = pd.Series(effects)
        s = struct.loc[common]
        for metric in STRUCTURAL_METRICS_FOR_RQ1:
            if metric not in s.columns:
                continue
            rho_imp, p_imp = spearmanr(s[metric].values, imp.reindex(common).values,
                                       nan_policy="omit")
            mask = eff.reindex(common).notna().values
            if mask.sum() > 3:
                rho_eff, p_eff = spearmanr(s[metric].values[mask],
                                           eff.reindex(common).values[mask],
                                           nan_policy="omit")
            else:
                rho_eff, p_eff = np.nan, np.nan
            rows.append({
                "version": v, "metric": metric,
                "spearman_importance": rho_imp, "p_importance": p_imp,
                "spearman_size_effect": rho_eff, "p_size_effect": p_eff,
                "n_options": len(common),
            })
        # backbone vs constancy bookkeeping
        n_core = int(struct["is_core"].sum())
        n_dead = int(struct["is_dead"].sum())
        rows.append({"version": v, "metric": "_backbone_summary",
                     "n_core": n_core, "n_dead": n_dead,
                     "n_options": len(common)})
    df = pd.DataFrame(rows)
    out = cfg.results_dir / "rq1_structure_importance.csv"
    df.to_csv(out, index=False)
    LOG.info("RQ1 -> %s", out)
    return df


# ==========================================================================
# RQ2
# ==========================================================================
def run_rq2(cfg: Config, versions: List[str] | None = None) -> pd.DataFrame:
    loader = TuxKConfigLoader(cfg)
    versions = versions or available_versions(cfg)
    selectors = cfg.get("experiment", "selectors", default=[])
    predictors = cfg.get("experiment", "predictors", default=["rf"])
    n_seeds = int(cfg.get("experiment", "n_seeds", default=30))
    base = int(cfg.get("experiment", "base_seed", default=42))

    rows = []
    for v in versions:
        X, y, struct = _load_version(cfg, loader, v)
        for selector, predictor in product(selectors, predictors):
            for s in range(n_seeds):
                seed = base + s
                try:
                    res = evaluate_once(X, y, struct, selector, predictor, cfg, seed)
                except Exception as exc:  # noqa: BLE001
                    LOG.exception("RQ2 fail v=%s sel=%s pred=%s seed=%d: %s",
                                  v, selector, predictor, seed, exc)
                    continue
                res = {k: val for k, val in res.items() if k != "selected"}
                res["version"] = v
                rows.append(res)
            LOG.info("RQ2 %s | %-13s | %-7s done", v, selector, predictor)
    df = pd.DataFrame(rows)
    out = cfg.results_dir / "rq2_selection_raw.csv"
    df.to_csv(out, index=False)

    # aggregate + significance
    agg = (df.groupby(["version", "selector", "predictor"])
             .agg(mape_mean=("mape", "mean"), mape_std=("mape", "std"),
                  mae_mean=("mae", "mean"), r2_mean=("r2", "mean"),
                  nfeat_mean=("n_selected", "mean"))
             .reset_index())
    agg.to_csv(cfg.results_dir / "rq2_selection_agg.csv", index=False)
    _rq2_significance(cfg, df, predictors)
    LOG.info("RQ2 -> %s", out)
    return df


def _rq2_significance(cfg: Config, df: pd.DataFrame, predictors: List[str]) -> None:
    """Friedman across selectors (blocks = versions, averaged over seeds) and
    Nemenyi CD, plus Wilcoxon + Cliff's delta of each CAFS variant vs rf_sfm."""
    out_rows = []
    for predictor in predictors:
        sub = df[df["predictor"] == predictor]
        pivot = (sub.groupby(["version", "selector"])["mape"].mean()
                    .unstack("selector"))
        pivot = pivot.dropna(axis=1, how="any")
        if pivot.shape[1] < 3 or pivot.shape[0] < 2:
            continue
        stat, p = friedman_test(pivot)
        ranks = average_ranks(pivot, lower_better=True)
        cd = nemenyi_cd(pivot.shape[1], pivot.shape[0])
        ranks.to_frame("avg_rank").assign(predictor=predictor, friedman_stat=stat,
                                          friedman_p=p, nemenyi_cd=cd) \
             .to_csv(cfg.results_dir / f"rq2_ranks_{predictor}.csv")
        # pairwise vs rf_sfm
        if "rf_sfm" in pivot.columns:
            base_seedwise = sub[sub["selector"] == "rf_sfm"].sort_values(["version", "seed"])
            for sel in PROPOSED:
                if sel not in pivot.columns:
                    continue
                cand = sub[sub["selector"] == sel].sort_values(["version", "seed"])
                merged = base_seedwise.merge(cand, on=["version", "seed"],
                                             suffixes=("_base", "_cafs"))
                if merged.empty:
                    continue
                stat_w, p_w = wilcoxon(merged["mape_base"], merged["mape_cafs"])
                delta = cliffs_delta(merged["mape_cafs"], merged["mape_base"])
                out_rows.append({
                    "predictor": predictor, "selector": sel,
                    "median_mape_base": merged["mape_base"].median(),
                    "median_mape_cafs": merged["mape_cafs"].median(),
                    "wilcoxon_stat": stat_w, "wilcoxon_p": p_w,
                    "cliffs_delta": delta, "magnitude": cliffs_magnitude(delta),
                })
    if out_rows:
        pd.DataFrame(out_rows).to_csv(
            cfg.results_dir / "rq2_pairwise_vs_rf_sfm.csv", index=False)


# ==========================================================================
# RQ3
# ==========================================================================
def run_rq3(cfg: Config, versions: List[str] | None = None) -> Dict[str, pd.DataFrame]:
    loader = TuxKConfigLoader(cfg)
    versions = versions or available_versions(cfg)
    selectors = cfg.get("experiment", "selectors", default=[])
    predictor = (cfg.get("experiment", "predictors", default=["rf"]) or ["rf"])[0]
    n_seeds = int(cfg.get("experiment", "n_seeds", default=30))
    base = int(cfg.get("experiment", "base_seed", default=42))

    # ---- stability across seeds (per version) ----
    stab_rows = []
    selected_by_version: Dict[str, Dict[str, List[List[str]]]] = {}
    for v in versions:
        X, y, struct = _load_version(cfg, loader, v)
        selected_by_version[v] = {}
        universe = list(X.columns)
        for selector in selectors:
            if selector == "all":
                continue
            sets = []
            for s in range(n_seeds):
                seed = base + s
                res = evaluate_once(X, y, struct, selector, predictor, cfg, seed)
                sets.append(res["selected"])
            selected_by_version[v][selector] = sets
            Z = selection_matrix(sets, universe)
            phi = nogueira_stability(Z)
            stab_rows.append({"version": v, "selector": selector,
                              "stability": phi,
                              "mean_n_selected": float(np.mean([len(s) for s in sets]))})
            LOG.info("RQ3 stability %s | %-13s | phi=%.3f", v, selector, phi)
    stab = pd.DataFrame(stab_rows)
    stab.to_csv(cfg.results_dir / "rq3_stability.csv", index=False)

    # ---- cross-version stability (consistency of selected set across versions) ----
    xver_rows = []
    for selector in selectors:
        if selector == "all":
            continue
        # use seed=base set from each version; build matrix over union universe
        per_version_sets = []
        union: set = set()
        for v in versions:
            if selector in selected_by_version.get(v, {}):
                first = selected_by_version[v][selector][0]
                per_version_sets.append(first)
                union |= set(first)
        if len(per_version_sets) >= 2:
            Z = selection_matrix(per_version_sets, sorted(union))
            xver_rows.append({"selector": selector,
                              "cross_version_stability": nogueira_stability(Z)})
    pd.DataFrame(xver_rows).to_csv(
        cfg.results_dir / "rq3_cross_version_stability.csv", index=False)

    # ---- transfer MAPE matrix ----
    tr_rows = []
    cache = {v: _load_version(cfg, loader, v) for v in versions}
    for src in versions:
        for tgt in versions:
            if src == tgt:
                continue
            Xs, ys, struct_s = cache[src]
            Xt, yt, _ = cache[tgt]
            for selector in selectors:
                vals = []
                for s in range(min(n_seeds, 10)):
                    seed = base + s
                    try:
                        r = transfer_once(Xs, ys, Xt, yt, struct_s, selector,
                                          predictor, cfg, seed)
                        vals.append(r["mape"])
                    except Exception as exc:  # noqa: BLE001
                        LOG.exception("transfer %s->%s %s seed%d: %s",
                                      src, tgt, selector, seed, exc)
                if vals:
                    tr_rows.append({"source": src, "target": tgt,
                                    "selector": selector,
                                    "mape_mean": float(np.mean(vals)),
                                    "mape_std": float(np.std(vals))})
            LOG.info("RQ3 transfer %s -> %s done", src, tgt)
    transfer = pd.DataFrame(tr_rows)
    transfer.to_csv(cfg.results_dir / "rq3_transfer.csv", index=False)
    return {"stability": stab, "transfer": transfer}
