"""Selection layer.

A *selector* takes a training matrix ``X`` (canonical option columns), a
target ``y``, a fitted-once structural table ``struct`` (per-option metrics),
and a random ``seed``; it returns the list of selected option columns.

All selectors share the signature::

    select(X, y, struct, cfg, seed) -> List[str]

Baselines:  all, variance, mutual_info, lasso, rf_sfm, shap, struct_only.
Proposed :  cafs_filter, cafs_prior, cafs_group, cafs_combined.

The proposed family injects the formal constraint structure (from DIMACS)
into otherwise data-driven selection in four complementary ways.
"""
from __future__ import annotations

import logging
from typing import Callable, Dict, List

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import (SelectFromModel, mutual_info_regression)
from sklearn.linear_model import LassoCV
from sklearn.model_selection import cross_val_score

from .config import Config
from .structure import composite_score

LOG = logging.getLogger("cafs.selection")


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _rf_importance(X: pd.DataFrame, y: pd.Series, seed: int,
                   n_estimators: int = 100, n_jobs: int = -1) -> pd.Series:
    rf = RandomForestRegressor(n_estimators=n_estimators, random_state=seed,
                               n_jobs=n_jobs)
    rf.fit(X.values, y.values)
    return pd.Series(rf.feature_importances_, index=X.columns)


def _topk(scores: pd.Series, k: int) -> List[str]:
    k = min(k, len(scores))
    return list(scores.sort_values(ascending=False).head(k).index)


def _struct_for(struct: pd.DataFrame, columns: List[str], cfg: Config) -> pd.Series:
    """Composite structural score aligned to the given option columns (0 for
    options absent from the DIMACS encoding)."""
    s = composite_score(struct, cfg)
    return s.reindex(columns).fillna(s.min() if len(s) else 0.0)


# ==========================================================================
# Baselines
# ==========================================================================
def sel_all(X, y, struct, cfg, seed) -> List[str]:
    return list(X.columns)


def sel_variance(X, y, struct, cfg, seed) -> List[str]:
    k = int(cfg.get("experiment", "top_k", default=130))
    var = X.var(axis=0)
    return _topk(var, k)


def sel_mutual_info(X, y, struct, cfg, seed) -> List[str]:
    k = int(cfg.get("experiment", "top_k", default=130))
    mi = mutual_info_regression(X.values, y.values, random_state=seed)
    return _topk(pd.Series(mi, index=X.columns), k)


def sel_lasso(X, y, struct, cfg, seed) -> List[str]:
    model = LassoCV(cv=3, random_state=seed, n_jobs=cfg.get("experiment", "n_jobs", default=-1),
                    max_iter=5000)
    model.fit(X.values, (y.values - y.values.mean()) / (y.values.std() + 1e-9))
    coef = pd.Series(np.abs(model.coef_), index=X.columns)
    nz = coef[coef > 0]
    if nz.empty:
        return _topk(coef, int(cfg.get("experiment", "top_k", default=130)))
    return list(nz.index)


def sel_rf_sfm(X, y, struct, cfg, seed) -> List[str]:
    """Random-Forest SelectFromModel with the 'mean' importance threshold.
    This is the TuxKConfig (EASE'25) / Acher et al. (SPLC'22) baseline."""
    rf = RandomForestRegressor(n_estimators=cfg.get("predictor_params", "rf", "n_estimators", default=100),
                               random_state=seed, n_jobs=cfg.get("experiment", "n_jobs", default=-1))
    sfm = SelectFromModel(rf, threshold="mean")
    sfm.fit(X.values, y.values)
    return list(X.columns[sfm.get_support()])


def sel_shap(X, y, struct, cfg, seed) -> List[str]:
    """Top-k by mean |TreeSHAP|. Falls back to RF impurity importance if the
    `shap` package is unavailable."""
    k = int(cfg.get("experiment", "top_k", default=130))
    rf = RandomForestRegressor(n_estimators=100, random_state=seed,
                               n_jobs=cfg.get("experiment", "n_jobs", default=-1))
    # subsample rows for tractable SHAP on large frames
    n = min(len(X), 2000)
    idx = np.random.RandomState(seed).choice(len(X), n, replace=False)
    Xs, ys = X.iloc[idx], y.iloc[idx]
    rf.fit(Xs.values, ys.values)
    try:
        import shap
        expl = shap.TreeExplainer(rf)
        vals = expl.shap_values(Xs.values, check_additivity=False)
        imp = pd.Series(np.abs(vals).mean(axis=0), index=X.columns)
    except Exception as exc:  # noqa: BLE001
        LOG.warning("shap unavailable (%s); using impurity importance", exc)
        imp = pd.Series(rf.feature_importances_, index=X.columns)
    return _topk(imp, k)


# ==========================================================================
# Structure-only (ablation): rank purely by the DIMACS composite score
# ==========================================================================
def sel_struct_only(X, y, struct, cfg, seed) -> List[str]:
    k = int(cfg.get("experiment", "top_k", default=130))
    s = _struct_for(struct, list(X.columns), cfg)
    return _topk(s, k)


# ==========================================================================
# PROPOSED: Constraint-Aware Feature Selection
# ==========================================================================
def sel_cafs_filter(X, y, struct, cfg, seed) -> List[str]:
    """CAFS-Filter: cheaply pre-filter to the top-P structurally salient
    options, then refine with RF importance to top-k. Structure narrows the
    candidate set so RF is fit on a far smaller, less collinear matrix."""
    k = int(cfg.get("experiment", "top_k", default=130))
    P = int(cfg.get("experiment", "prefilter_p", default=1000))
    s = _struct_for(struct, list(X.columns), cfg)
    pre = _topk(s, max(P, k))
    imp = _rf_importance(X[pre], y, seed,
                         n_estimators=cfg.get("predictor_params", "rf", "n_estimators", default=100),
                         n_jobs=cfg.get("experiment", "n_jobs", default=-1))
    return _topk(imp, k)


def sel_cafs_prior(X, y, struct, cfg, seed) -> List[str]:
    """CAFS-Prior: combine empirical RF importance with the structural score
    via a rank-aggregated geometric mean ``imp^alpha * struct^(1-alpha)``.
    ``alpha`` is chosen by inner 3-fold CV (negative MAPE on an RF)."""
    k = int(cfg.get("experiment", "top_k", default=130))
    imp = _rf_importance(X, y, seed,
                         n_estimators=cfg.get("predictor_params", "rf", "n_estimators", default=100),
                         n_jobs=cfg.get("experiment", "n_jobs", default=-1))
    s = _struct_for(struct, list(X.columns), cfg)
    # rank-normalise both signals to [0,1] (robust to scale)
    imp_r = imp.rank(pct=True)
    s_r = s.rank(pct=True)

    alpha_grid = cfg.get("experiment", "alpha_grid", default=[0.0, 0.5, 1.0])
    best_alpha, best_score = 1.0, -np.inf
    rng = np.random.RandomState(seed)
    sub = rng.choice(len(X), min(len(X), 3000), replace=False)
    Xc, yc = X.iloc[sub], y.iloc[sub]
    for a in alpha_grid:
        combined = (imp_r ** a) * (s_r ** (1.0 - a))
        cols = _topk(combined, k)
        rf = RandomForestRegressor(n_estimators=60, random_state=seed, n_jobs=-1)
        # CV with negative MAPE
        scores = cross_val_score(rf, Xc[cols].values, yc.values, cv=3,
                                 scoring="neg_mean_absolute_percentage_error")
        m = float(np.mean(scores))
        if m > best_score:
            best_score, best_alpha = m, a
    combined = (imp_r ** best_alpha) * (s_r ** (1.0 - best_alpha))
    LOG.debug("cafs_prior chose alpha=%.2f", best_alpha)
    return _topk(combined, k)


def sel_cafs_group(X, y, struct, cfg, seed) -> List[str]:
    """CAFS-Group: formal-structure collinearity control. Within each
    constraint community, keep only the single highest-RF-importance option
    (one representative per tightly-coupled group), then top-k across groups.
    This is the formal analogue of Acher et al.'s empirical collinearity
    grouping, but driven by the DIMACS community structure."""
    k = int(cfg.get("experiment", "top_k", default=130))
    imp = _rf_importance(X, y, seed,
                         n_estimators=cfg.get("predictor_params", "rf", "n_estimators", default=100),
                         n_jobs=cfg.get("experiment", "n_jobs", default=-1))
    comm = struct["community_id"].reindex(X.columns)
    # options absent from DIMACS get unique singleton communities
    next_id = int(pd.to_numeric(comm, errors="coerce").max() or 0) + 1
    reps: Dict[int, str] = {}
    rep_score: Dict[int, float] = {}
    singleton = next_id
    for opt in X.columns:
        c = comm.get(opt)
        if pd.isna(c) or c == -1:
            cid = singleton
            singleton += 1
        else:
            cid = int(c)
        sc = float(imp.get(opt, 0.0))
        if cid not in reps or sc > rep_score[cid]:
            reps[cid] = opt
            rep_score[cid] = sc
    rep_series = pd.Series(rep_score)  # index = community id
    chosen_communities = list(rep_series.sort_values(ascending=False).head(k).index)
    return [reps[c] for c in chosen_communities]


def sel_cafs_combined(X, y, struct, cfg, seed) -> List[str]:
    """CAFS-Combined: apply the structural prior (cafs_prior) to score options,
    then enforce community-level non-redundancy (cafs_group) on top. Picks the
    best representative per community ranked by the prior-adjusted score."""
    k = int(cfg.get("experiment", "top_k", default=130))
    imp = _rf_importance(X, y, seed,
                         n_estimators=cfg.get("predictor_params", "rf", "n_estimators", default=100),
                         n_jobs=cfg.get("experiment", "n_jobs", default=-1))
    s = _struct_for(struct, list(X.columns), cfg)
    adj = (imp.rank(pct=True) ** 0.5) * (s.rank(pct=True) ** 0.5)
    comm = struct["community_id"].reindex(X.columns)
    reps: Dict[int, str] = {}
    rep_score: Dict[int, float] = {}
    singleton = int(pd.to_numeric(comm, errors="coerce").max() or 0) + 1
    for opt in X.columns:
        c = comm.get(opt)
        if pd.isna(c) or c == -1:
            cid = singleton
            singleton += 1
        else:
            cid = int(c)
        sc = float(adj.get(opt, 0.0))
        if cid not in reps or sc > rep_score[cid]:
            reps[cid] = opt
            rep_score[cid] = sc
    rep_series = pd.Series(rep_score)
    chosen = list(rep_series.sort_values(ascending=False).head(k).index)
    return [reps[c] for c in chosen]


# --------------------------------------------------------------------------
# registry
# --------------------------------------------------------------------------
SELECTORS: Dict[str, Callable] = {
    "all": sel_all,
    "variance": sel_variance,
    "mutual_info": sel_mutual_info,
    "lasso": sel_lasso,
    "rf_sfm": sel_rf_sfm,
    "shap": sel_shap,
    "struct_only": sel_struct_only,
    "cafs_filter": sel_cafs_filter,
    "cafs_prior": sel_cafs_prior,
    "cafs_group": sel_cafs_group,
    "cafs_combined": sel_cafs_combined,
}

PROPOSED = {"cafs_filter", "cafs_prior", "cafs_group", "cafs_combined"}


def get_selector(name: str) -> Callable:
    if name not in SELECTORS:
        raise KeyError(f"unknown selector {name!r}; options: {sorted(SELECTORS)}")
    return SELECTORS[name]
