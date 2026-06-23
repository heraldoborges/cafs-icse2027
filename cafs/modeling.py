"""Modeling layer: predictors, within-version evaluation, cross-version transfer.

The evaluation protocol is deliberately leakage-free: feature selection is
fit on the *training* split only, then the predictor is fit and scored on the
held-out split restricted to the selected columns.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import (HistGradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.model_selection import train_test_split

from .config import Config
from .selection import get_selector

LOG = logging.getLogger("cafs.modeling")


# --------------------------------------------------------------------------
# Predictor factory
# --------------------------------------------------------------------------
def make_predictor(name: str, cfg: Config, seed: int):
    pp = cfg.get("predictor_params", default={})
    if name == "rf":
        p = pp.get("rf", {})
        return RandomForestRegressor(
            n_estimators=int(p.get("n_estimators", 100)),
            random_state=seed, n_jobs=int(p.get("n_jobs", -1)))
    if name == "hgbr":
        p = pp.get("hgbr", {})
        return HistGradientBoostingRegressor(
            max_iter=int(p.get("max_iter", 300)),
            learning_rate=float(p.get("learning_rate", 0.1)),
            random_state=seed)
    if name == "xgboost":
        from xgboost import XGBRegressor
        p = pp.get("xgboost", {})
        return XGBRegressor(n_estimators=int(p.get("n_estimators", 400)),
                            max_depth=int(p.get("max_depth", 8)),
                            learning_rate=float(p.get("learning_rate", 0.1)),
                            random_state=seed, n_jobs=-1, tree_method="hist")
    if name == "lightgbm":
        from lightgbm import LGBMRegressor
        p = pp.get("lightgbm", {})
        return LGBMRegressor(n_estimators=int(p.get("n_estimators", 400)),
                             learning_rate=float(p.get("learning_rate", 0.1)),
                             random_state=seed, n_jobs=-1)
    if name == "tabpfn":
        from tabpfn import TabPFNRegressor  # optional; v2 API
        return TabPFNRegressor()
    raise KeyError(f"unknown predictor {name!r}")


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    denom = np.where(np.abs(yt) < 1e-9, 1e-9, yt)
    return float(np.mean(np.abs((yp - yt) / denom)) * 100.0)


def regression_metrics(y_true, y_pred) -> Dict[str, float]:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    err = yp - yt
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((yt - yt.mean()) ** 2)) or 1e-9
    return {
        "mape": mape(yt, yp),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "r2": 1.0 - ss_res / ss_tot,
    }


# --------------------------------------------------------------------------
# Within-version evaluation
# --------------------------------------------------------------------------
def evaluate_once(X: pd.DataFrame, y: pd.Series, struct: pd.DataFrame,
                  selector: str, predictor: str, cfg: Config,
                  seed: int) -> Dict:
    """One (selector, predictor, seed) evaluation on one version.

    Returns metrics + selected feature list + fit/selection wall time.
    """
    import time
    test_size = float(cfg.get("experiment", "test_size", default=0.2))
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size,
                                          random_state=seed)
    sel_fn = get_selector(selector)
    t0 = time.perf_counter()
    cols = sel_fn(Xtr, ytr, struct, cfg, seed)
    t_sel = time.perf_counter() - t0
    cols = [c for c in cols if c in X.columns] or list(X.columns)

    model = make_predictor(predictor, cfg, seed)
    t1 = time.perf_counter()
    model.fit(Xtr[cols].values, ytr.values)
    pred = model.predict(Xte[cols].values)
    t_fit = time.perf_counter() - t1

    m = regression_metrics(yte.values, pred)
    m.update({
        "selector": selector, "predictor": predictor, "seed": seed,
        "n_selected": len(cols), "select_time_s": t_sel, "fit_time_s": t_fit,
        "selected": cols,
    })
    return m


# --------------------------------------------------------------------------
# Cross-version transfer
# --------------------------------------------------------------------------
def transfer_once(Xs: pd.DataFrame, ys: pd.Series,
                  Xt: pd.DataFrame, yt: pd.Series,
                  struct_s: pd.DataFrame, selector: str, predictor: str,
                  cfg: Config, seed: int) -> Dict:
    """Train on the source version using features selected on the source, then
    predict on the target version. Only features shared by both versions are
    usable; selection is performed on the source and intersected with the
    target's columns."""
    common = [c for c in Xs.columns if c in Xt.columns]
    Xs_c, Xt_c = Xs[common], Xt[common]
    sel_fn = get_selector(selector)
    cols = sel_fn(Xs_c, ys, struct_s, cfg, seed)
    cols = [c for c in cols if c in common] or common

    model = make_predictor(predictor, cfg, seed)
    model.fit(Xs_c[cols].values, ys.values)
    pred = model.predict(Xt_c[cols].values)
    m = regression_metrics(yt.values, pred)
    m.update({"selector": selector, "predictor": predictor, "seed": seed,
              "n_selected": len(cols), "n_common": len(common)})
    return m
