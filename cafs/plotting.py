"""Figure + LaTeX-table generation from the result CSVs.

Run after the RQ drivers. Produces, under ``paper/figures/``:
  fig_rq1_correlation.pdf     structural metric vs empirical importance
  fig_rq2_boxplot.pdf         MAPE per selector
  fig_rq2_cd.pdf              critical-difference (Nemenyi) diagram
  fig_rq3_stability.pdf       Nogueira stability per selector
  fig_rq3_transfer.pdf        transfer MAPE heatmap
  tab_*.tex                   LaTeX tables included by the paper
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .config import Config
from .metrics import average_ranks, nemenyi_cd  # noqa: F401

LOG = logging.getLogger("cafs.plotting")

# pretty names for selectors in figures/tables
PRETTY = {
    "all": "All features", "variance": "Variance", "mutual_info": "Mutual Info",
    "lasso": "Lasso", "rf_sfm": "RF-SFM (baseline)", "shap": "SHAP",
    "struct_only": "Structure-only", "cafs_filter": "CAFS-Filter",
    "cafs_prior": "CAFS-Prior", "cafs_group": "CAFS-Group",
    "cafs_combined": "CAFS-Combined",
}


def _read(cfg: Config, name: str) -> pd.DataFrame:
    p = cfg.results_dir / name
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


# --------------------------------------------------------------------------
# RQ1
# --------------------------------------------------------------------------
def fig_rq1(cfg: Config) -> None:
    df = _read(cfg, "rq1_structure_importance.csv")
    if df.empty:
        return
    df = df[df["metric"] != "_backbone_summary"]
    metrics = ["impl_out_reach", "pagerank", "strength", "clause_count"]
    fig, axes = plt.subplots(1, len(metrics), figsize=(13, 3.2), sharey=True)
    for ax, metric in zip(axes, metrics):
        sub = df[df["metric"] == metric]
        ax.bar(range(len(sub)), sub["spearman_importance"], color="#3b6fb6")
        ax.axhline(0, color="grey", lw=0.6)
        ax.set_title(metric, fontsize=9)
        ax.set_xticks(range(len(sub)))
        ax.set_xticklabels(sub["version"], rotation=45, fontsize=7)
        ax.set_ylim(-0.2, 1.0)
    axes[0].set_ylabel(r"Spearman $\rho$ vs importance")
    fig.tight_layout()
    fig.savefig(cfg.figures_dir / "fig_rq1_correlation.pdf")
    plt.close(fig)

    # LaTeX table of mean correlations
    piv = (df.groupby("metric")[["spearman_importance", "spearman_size_effect"]]
             .mean().round(3))
    piv.to_latex(cfg.figures_dir / "tab_rq1_correlation.tex",
                 caption="Mean Spearman correlation across versions between each "
                         "structural metric and (i) RF feature importance and "
                         "(ii) single-option size effect.",
                 label="tab:rq1", escape=True)


# --------------------------------------------------------------------------
# RQ2
# --------------------------------------------------------------------------
def fig_rq2_boxplot(cfg: Config) -> None:
    raw = _read(cfg, "rq2_selection_raw.csv")
    if raw.empty:
        return
    predictor = (cfg.get("experiment", "predictors", default=["rf"]) or ["rf"])[0]
    raw = raw[raw["predictor"] == predictor]
    order = [s for s in cfg.get("experiment", "selectors", default=[])
             if s in raw["selector"].unique()]
    data = [raw[raw["selector"] == s]["mape"].values for s in order]
    fig, ax = plt.subplots(figsize=(9, 4))
    bp = ax.boxplot(data, labels=[PRETTY.get(s, s) for s in order],
                    patch_artist=True, showfliers=False)
    for i, box in enumerate(bp["boxes"]):
        sel = order[i]
        box.set_facecolor("#d98a3d" if sel.startswith("cafs") else "#cdd6e3")
    ax.set_ylabel("MAPE (%)")
    ax.set_title(f"vmlinux size prediction MAPE by selector ({predictor.upper()})")
    plt.xticks(rotation=35, ha="right", fontsize=8)
    fig.tight_layout()
    fig.savefig(cfg.figures_dir / "fig_rq2_boxplot.pdf")
    plt.close(fig)


def fig_rq2_cd(cfg: Config) -> None:
    predictor = (cfg.get("experiment", "predictors", default=["rf"]) or ["rf"])[0]
    ranks_df = _read(cfg, f"rq2_ranks_{predictor}.csv")
    if ranks_df.empty:
        return
    ranks_df = ranks_df.rename(columns={ranks_df.columns[0]: "selector"})
    ranks = ranks_df.set_index("selector")["avg_rank"].sort_values()
    cd = float(ranks_df["nemenyi_cd"].iloc[0])
    _draw_cd_diagram(ranks, cd, cfg.figures_dir / "fig_rq2_cd.pdf",
                     title=f"Critical-difference diagram (Nemenyi, {predictor.upper()})")


def _draw_cd_diagram(ranks: pd.Series, cd: float, path: Path, title: str = "") -> None:
    names = [PRETTY.get(s, s) for s in ranks.index]
    vals = ranks.values
    lo, hi = np.floor(vals.min()), np.ceil(vals.max())
    fig, ax = plt.subplots(figsize=(9, 0.5 * len(vals) + 1.5))
    ax.hlines(range(len(vals)), lo, vals, color="grey", lw=0.8)
    ax.plot(vals, range(len(vals)), "o", color="#3b6fb6")
    for i, (n, v) in enumerate(zip(names, vals)):
        ax.text(v + 0.03, i, f"{n} ({v:.2f})", va="center", fontsize=8)
    ax.plot([lo, lo + cd], [-0.8, -0.8], color="black", lw=2)
    ax.text(lo + cd / 2, -1.1, f"CD = {cd:.2f}", ha="center", fontsize=8)
    ax.set_yticks([])
    ax.set_xlabel("Average rank (lower is better)")
    ax.set_title(title)
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def tab_rq2_main(cfg: Config) -> None:
    agg = _read(cfg, "rq2_selection_agg.csv")
    if agg.empty:
        return
    predictor = (cfg.get("experiment", "predictors", default=["rf"]) or ["rf"])[0]
    sub = agg[agg["predictor"] == predictor]
    piv = sub.pivot_table(index="selector", columns="version",
                          values="mape_mean")
    order = [s for s in cfg.get("experiment", "selectors", default=[])
             if s in piv.index]
    piv = piv.reindex(order)
    piv["mean"] = piv.mean(axis=1)
    piv = piv.round(2)
    piv.index = [PRETTY.get(s, s) for s in piv.index]
    piv.to_latex(cfg.figures_dir / "tab_rq2_main.tex",
                 caption=f"Mean MAPE (\\%) for vmlinux size prediction across "
                         f"Linux versions ({predictor.upper()}, "
                         f"{cfg.get('experiment','n_seeds',default=30)} seeds). "
                         f"Lower is better.",
                 label="tab:rq2-main", escape=False)


# --------------------------------------------------------------------------
# RQ3
# --------------------------------------------------------------------------
def fig_rq3_stability(cfg: Config) -> None:
    stab = _read(cfg, "rq3_stability.csv")
    if stab.empty:
        return
    piv = stab.pivot_table(index="selector", values="stability", aggfunc="mean")
    order = [s for s in cfg.get("experiment", "selectors", default=[])
             if s in piv.index]
    piv = piv.reindex(order)
    fig, ax = plt.subplots(figsize=(8, 4))
    colors = ["#d98a3d" if s.startswith("cafs") else "#cdd6e3" for s in piv.index]
    ax.barh([PRETTY.get(s, s) for s in piv.index], piv["stability"], color=colors)
    ax.set_xlabel(r"Nogueira stability $\hat{\Phi}$ (higher is better)")
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(cfg.figures_dir / "fig_rq3_stability.pdf")
    plt.close(fig)


def fig_rq3_transfer(cfg: Config) -> None:
    tr = _read(cfg, "rq3_transfer.csv")
    if tr.empty:
        return
    # show the best CAFS variant vs rf_sfm side by side as heatmaps
    for selector in ["rf_sfm", "cafs_combined"]:
        sub = tr[tr["selector"] == selector]
        if sub.empty:
            continue
        piv = sub.pivot_table(index="source", columns="target", values="mape_mean")
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        im = ax.imshow(piv.values, cmap="viridis_r", aspect="auto")
        ax.set_xticks(range(len(piv.columns)))
        ax.set_xticklabels(piv.columns, rotation=45, fontsize=8)
        ax.set_yticks(range(len(piv.index)))
        ax.set_yticklabels(piv.index, fontsize=8)
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                val = piv.values[i, j]
                if not np.isnan(val):
                    ax.text(j, i, f"{val:.0f}", ha="center", va="center",
                            color="white", fontsize=7)
        ax.set_title(f"Transfer MAPE (%) -- {PRETTY.get(selector, selector)}")
        ax.set_xlabel("target version")
        ax.set_ylabel("source version")
        fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        fig.savefig(cfg.figures_dir / f"fig_rq3_transfer_{selector}.pdf")
        plt.close(fig)


def tab_rq2_pairwise(cfg: Config) -> None:
    pw = _read(cfg, "rq2_pairwise_vs_rf_sfm.csv")
    if pw.empty:
        return
    pw = pw.copy()
    pw["selector"] = pw["selector"].map(lambda s: PRETTY.get(s, s))
    keep = ["selector", "predictor", "median_mape_base", "median_mape_cafs",
            "wilcoxon_p", "cliffs_delta", "magnitude"]
    keep = [c for c in keep if c in pw.columns]
    pw = pw[keep].round(3)
    pw.columns = [{"selector": "Selector", "predictor": "Learner",
                   "median_mape_base": "MAPE RF-SFM",
                   "median_mape_cafs": "MAPE CAFS",
                   "wilcoxon_p": "Wilcoxon $p$", "cliffs_delta": "Cliff's $\\delta$",
                   "magnitude": "Effect"}.get(c, c) for c in pw.columns]
    pw.to_latex(cfg.figures_dir / "tab_rq2_pairwise.tex", index=False,
                caption="RQ2: paired comparison of each CAFS variant against the "
                        "RF-SFM baseline (median MAPE \\%, Wilcoxon signed-rank "
                        "$p$, Cliff's $\\delta$). Holm-corrected across the family.",
                label="tab:rq2-pairwise", escape=False)


def make_all_figures(cfg: Config) -> None:
    fig_rq1(cfg)
    fig_rq2_boxplot(cfg)
    fig_rq2_cd(cfg)
    tab_rq2_main(cfg)
    tab_rq2_pairwise(cfg)
    fig_rq3_stability(cfg)
    fig_rq3_transfer(cfg)
    LOG.info("All figures/tables written to %s", cfg.figures_dir)
