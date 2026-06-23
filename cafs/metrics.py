"""Stability metric (Nogueira et al., JMLR 2018) and statistical tests for
comparing selectors across versions/seeds (Demsar, JMLR 2006 protocol).
"""
from __future__ import annotations

import itertools
import logging
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

LOG = logging.getLogger("cafs.metrics")


# --------------------------------------------------------------------------
# Nogueira stability index
# --------------------------------------------------------------------------
def nogueira_stability(Z: np.ndarray) -> float:
    """Nogueira-Sechidis-Brown stability estimator.

    Parameters
    ----------
    Z : array (M, d) binary
        M feature-selection outcomes over d features (1 = selected).

    Returns 1.0 for perfect agreement, ~0 for random selection.
    """
    Z = np.asarray(Z, dtype=float)
    M, d = Z.shape
    if M < 2:
        return float("nan")
    p = Z.mean(axis=0)
    s2 = (M / (M - 1.0)) * p * (1.0 - p)        # per-feature unbiased variance
    kbar = Z.sum(axis=1).mean()
    denom = (kbar / d) * (1.0 - kbar / d)
    if denom <= 0:
        return 1.0
    return float(1.0 - s2.mean() / denom)


def selection_matrix(selected_sets: Sequence[Sequence[str]],
                     universe: Sequence[str]) -> np.ndarray:
    """Build the M x d binary matrix from a list of selected-feature sets."""
    idx = {f: i for i, f in enumerate(universe)}
    Z = np.zeros((len(selected_sets), len(universe)), dtype=np.int8)
    for r, sset in enumerate(selected_sets):
        for f in sset:
            j = idx.get(f)
            if j is not None:
                Z[r, j] = 1
    return Z


# --------------------------------------------------------------------------
# Statistical comparison
# --------------------------------------------------------------------------
def friedman_test(table: pd.DataFrame) -> Tuple[float, float]:
    """Friedman test across selectors. ``table`` has rows = datasets/blocks,
    columns = selectors, cells = metric (lower better). Returns (stat, p)."""
    from scipy.stats import friedmanchisquare
    arrays = [table[c].values for c in table.columns]
    stat, p = friedmanchisquare(*arrays)
    return float(stat), float(p)


def average_ranks(table: pd.DataFrame, lower_better: bool = True) -> pd.Series:
    """Average rank of each selector across blocks (rank 1 = best)."""
    ranks = table.rank(axis=1, ascending=lower_better)
    return ranks.mean(axis=0).sort_values()


def nemenyi_cd(n_models: int, n_datasets: int, alpha: float = 0.05) -> float:
    """Critical difference for the Nemenyi post-hoc test."""
    # q_alpha values (studentized range / sqrt(2)) for alpha=0.05
    q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949,
           8: 3.031, 9: 3.102, 10: 3.164, 11: 3.219, 12: 3.268}
    q = q05.get(n_models, 3.268)
    return float(q * np.sqrt(n_models * (n_models + 1) / (6.0 * n_datasets)))


def nemenyi_posthoc(table: pd.DataFrame) -> pd.DataFrame:
    """Pairwise Nemenyi p-values. Uses scikit-posthocs if available."""
    try:
        import scikit_posthocs as sp
        return sp.posthoc_nemenyi_friedman(table.values)
    except Exception as exc:  # noqa: BLE001
        LOG.warning("scikit-posthocs unavailable (%s); returning rank diffs", exc)
        ranks = average_ranks(table)
        cols = list(table.columns)
        out = pd.DataFrame(index=cols, columns=cols, dtype=float)
        for a, b in itertools.product(cols, cols):
            out.loc[a, b] = abs(ranks.get(a, np.nan) - ranks.get(b, np.nan))
        return out


def wilcoxon(a: Sequence[float], b: Sequence[float]) -> Tuple[float, float]:
    from scipy.stats import wilcoxon as _w
    stat, p = _w(a, b)
    return float(stat), float(p)


def cliffs_delta(a: Sequence[float], b: Sequence[float]) -> float:
    """Cliff's delta effect size in [-1, 1]."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    gt = sum(1 for x in a for y in b if x > y)
    lt = sum(1 for x in a for y in b if x < y)
    n = len(a) * len(b)
    return (gt - lt) / n if n else 0.0


def cliffs_magnitude(delta: float) -> str:
    d = abs(delta)
    if d < 0.147:
        return "negligible"
    if d < 0.33:
        return "small"
    if d < 0.474:
        return "medium"
    return "large"


def holm_correction(pvals: Dict[str, float], alpha: float = 0.05) -> Dict[str, bool]:
    """Holm-Bonferroni: returns {key: rejected?}."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    rejected: Dict[str, bool] = {}
    for i, (k, p) in enumerate(items):
        thresh = alpha / (m - i)
        rejected[k] = p < thresh
    return rejected
