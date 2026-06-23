"""Data layer.

Three responsibilities:

1. ``TuxKConfigLoader`` -- fetch a TuxKConfig version from OpenML, split the
   binary option matrix ``X`` from the performance target ``y`` (vmlinux MB),
   and cache it as parquet.

2. ``parse_dimacs`` -- stream a (possibly multi-GB) DIMACS file from the
   Zenodo dataset into (a) a ``var_id -> kconfig_name`` comment map and
   (b) a clause iterator. Tseitin (``k!N``) and visibility-guard variables
   are flagged.

3. ``FeatureMapping`` -- reconcile the two namespaces. TuxKConfig columns are
   bare option names (e.g. ``DEBUG_INFO``); DIMACS comment names are
   ``CONFIG_*`` possibly with translator-specific suffixes (``_y``/``_m`` for
   KconfigReader, ``==m`` for KMax). We collapse every variable to a *base
   option* so that one TuxKConfig column corresponds to one structural node.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import Config, VersionSpec

LOG = logging.getLogger("cafs.data")

# --------------------------------------------------------------------------
# Name normalisation
# --------------------------------------------------------------------------
TSEITIN_RE = re.compile(r"^k!\d+$")
GUARD_PREFIX = "__VISIBILITY__"

# KconfigReader value/state suffixes and KMax equality suffixes.
_KCR_SUFFIXES = ("_y", "_m", "_n", "_nonempty", "_0", "_1")
_KMAX_EQ_RE = re.compile(r"==.*$")


def canonical_option(name: str, translator: str = "KMax") -> Optional[str]:
    """Collapse a raw DIMACS variable name to its base Kconfig option.

    Returns ``None`` for Tseitin auxiliaries and visibility guards, which do
    not correspond to a configurable option and must not become graph nodes
    at the option level.

    The returned form is *uppercase without the ``CONFIG_`` prefix*, matching
    the TuxKConfig column convention (``DEBUG_INFO``, ``PCI``, ...).

    Suffix handling is *translator-specific*:

    * **KMax** encodes a tristate option ``X`` as the variable ``CONFIG_X``
      plus ``CONFIG_X==m``; we strip the ``==...`` part only. We must NOT
      strip ``_y``/``_m``/``_0``/``_1`` here, or legitimately-named options
      such as ``CONFIG_OPT_0`` would be corrupted/merged.
    * **KConfigReader** splits a tristate into ``CONFIG_X_y`` and
      ``CONFIG_X_m`` and encodes non-Boolean values as ``CONFIG_X_0``,
      ``CONFIG_X_1``, ``CONFIG_X_nonempty``; we strip those state/value
      suffixes to recover the base option.
    """
    if name is None:
        return None
    n = name.strip()
    if not n or TSEITIN_RE.match(n):
        return None
    if n.startswith(GUARD_PREFIX):
        # __VISIBILITY__CONFIG_FOO -> drop (structural artifact of KMax)
        return None
    t = translator.lower()
    if t.startswith("kmax"):
        # KMax equality variables: CONFIG_FOO==m -> CONFIG_FOO
        n = _KMAX_EQ_RE.sub("", n)
    if n.startswith("CONFIG_"):
        n = n[len("CONFIG_"):]
    if t.startswith("kconfig"):
        for suf in _KCR_SUFFIXES:
            if n.endswith(suf) and len(n) > len(suf):
                n = n[: -len(suf)]
                break
    return n.upper() if n else None


def normalize_tux_column(col: str) -> str:
    """Normalise a TuxKConfig column to the canonical option key."""
    c = col.strip()
    if c.startswith("CONFIG_"):
        c = c[len("CONFIG_"):]
    return c.upper()


# --------------------------------------------------------------------------
# TuxKConfig (OpenML)
# --------------------------------------------------------------------------
class TuxKConfigLoader:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._id_cache: Dict[str, int] = {}

    # ---- OpenML id discovery ---------------------------------------------
    def resolve_openml_id(self, vspec: VersionSpec) -> int:
        if vspec.openml_id is not None:
            return int(vspec.openml_id)
        if vspec.name in self._id_cache:
            return self._id_cache[vspec.name]
        self._discover_ids()
        if vspec.name not in self._id_cache:
            raise RuntimeError(
                f"Could not resolve OpenML id for TuxKConfig {vspec.name}. "
                f"Set it explicitly in config.yaml (versions[].openml_id)."
            )
        return self._id_cache[vspec.name]

    def _discover_ids(self) -> None:
        try:
            import openml
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("openml package required for id discovery") from exc
        LOG.info("Discovering TuxKConfig dataset ids on OpenML ...")
        df = openml.datasets.list_datasets(output_format="dataframe")
        cand = df[df["name"].str.contains("tuxkconfig", case=False, na=False)]
        for _, row in cand.iterrows():
            # dataset names look like 'tuxkconfig_5_8' or contain the version
            m = re.search(r"(\d+)[._](\d+)", str(row["name"]))
            if m:
                ver = f"{int(m.group(1))}.{int(m.group(2))}"
                # keep the highest id (latest upload) for each version
                did = int(row["did"])
                if ver not in self._id_cache or did > self._id_cache[ver]:
                    self._id_cache[ver] = did
        LOG.info("Discovered ids: %s", self._id_cache)

    # ---- loading ----------------------------------------------------------
    def load(self, version: str, force: bool = False) -> Tuple[pd.DataFrame, pd.Series]:
        """Return (X, y) for a version. X has canonical option columns, y is
        the vmlinux size in MB. Cached as parquet under cache_dir."""
        vspec = self.cfg.version(version)
        cache = self.cfg.cache_dir / f"tux_{version.replace('.', '-')}.parquet"
        if cache.exists() and not force:
            df = pd.read_parquet(cache)
        else:
            df = self._download(vspec)
            df.to_parquet(cache)
            LOG.info("Cached TuxKConfig %s -> %s (%d rows)", version, cache, len(df))
        return self._split_xy(df)

    def _download(self, vspec: VersionSpec) -> pd.DataFrame:
        import openml
        did = self.resolve_openml_id(vspec)
        LOG.info("Fetching TuxKConfig %s from OpenML (did=%d) ...", vspec.name, did)
        ds = openml.datasets.get_dataset(did)
        X, _, _, _ = ds.get_data(dataset_format="dataframe")
        return X

    def _split_xy(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        target = self.cfg.target
        if target not in df.columns:
            raise KeyError(f"target column {target!r} not in TuxKConfig frame")
        y = pd.to_numeric(df[target], errors="coerce")
        drop = set(self.cfg.target_columns) | set(self.cfg.drop_columns)
        feat_cols = [c for c in df.columns if c not in drop]
        X = df[feat_cols].copy()
        # coerce to numeric 0/1; binarise anything tristate-ish defensively
        X = X.apply(pd.to_numeric, errors="coerce").fillna(0)
        X = (X > 0).astype(np.int8)
        # canonicalise column names; collapse accidental duplicates
        X.columns = [normalize_tux_column(c) for c in X.columns]
        X = X.loc[:, ~X.columns.duplicated()]
        mask = y.notna()
        X, y = X.loc[mask].reset_index(drop=True), y.loc[mask].reset_index(drop=True)
        # drop constant columns (zero predictive content; mirrors TuxKConfig)
        nunique = X.nunique(axis=0)
        const_cols = nunique[nunique <= 1].index.tolist()
        if const_cols:
            LOG.info("Dropping %d constant option columns", len(const_cols))
            X = X.drop(columns=const_cols)
        return X, y


# --------------------------------------------------------------------------
# DIMACS parsing
# --------------------------------------------------------------------------
@dataclass
class DimacsHeader:
    n_vars: int
    n_clauses: int
    var_to_name: Dict[int, str]          # all commented variables
    tseitin_vars: set                    # k!N
    guard_vars: set                      # __VISIBILITY__*


_COMMENT_RE = re.compile(r"^c\s+(\d+)\s+(.+?)\s*$")


def parse_dimacs_header(path: Path) -> DimacsHeader:
    """Parse only the comment block + ``p cnf`` line (cheap; no clauses)."""
    var_to_name: Dict[int, str] = {}
    tseitin, guard = set(), set()
    n_vars = n_clauses = 0
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("c"):
                m = _COMMENT_RE.match(line)
                if m:
                    vid, name = int(m.group(1)), m.group(2)
                    var_to_name[vid] = name
                    if TSEITIN_RE.match(name):
                        tseitin.add(vid)
                    elif name.startswith(GUARD_PREFIX):
                        guard.add(vid)
            elif line.startswith("p"):
                parts = line.split()
                if len(parts) >= 4:
                    n_vars, n_clauses = int(parts[2]), int(parts[3])
                break
    return DimacsHeader(n_vars, n_clauses, var_to_name, tseitin, guard)


def iter_clauses(path: Path) -> Iterator[List[int]]:
    """Yield clauses as lists of signed ints (the trailing 0 is stripped)."""
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        buf: List[int] = []
        for line in fh:
            if not line or line[0] in "cp%":
                continue
            for tok in line.split():
                try:
                    v = int(tok)
                except ValueError:
                    continue
                if v == 0:
                    if buf:
                        yield buf
                        buf = []
                else:
                    buf.append(v)
        if buf:
            yield buf


# --------------------------------------------------------------------------
# Feature mapping
# --------------------------------------------------------------------------
@dataclass
class FeatureMapping:
    """Mapping between the three namespaces for one model version."""
    version: str
    translator: str
    var_to_option: Dict[int, str]        # DIMACS var id -> canonical option
    option_to_vars: Dict[str, List[int]] # canonical option -> [var ids]
    shared_features: pd.DataFrame        # Feature, KConfigReaderId, KMaxId

    @property
    def options(self) -> List[str]:
        return list(self.option_to_vars.keys())


def build_feature_mapping(cfg: Config, version: str,
                          header: Optional[DimacsHeader] = None) -> FeatureMapping:
    """Build the var<->option mapping from the DIMACS comment block, and load
    the per-version cross-reference CSV (shared features)."""
    vspec = cfg.version(version)
    translator = cfg.translator
    dimacs_path = dimacs_file(cfg, version, translator)
    if header is None:
        header = parse_dimacs_header(dimacs_path)

    var_to_option: Dict[int, str] = {}
    option_to_vars: Dict[str, List[int]] = {}
    for vid, name in header.var_to_name.items():
        opt = canonical_option(name, translator)
        if opt is None:
            continue
        var_to_option[vid] = opt
        option_to_vars.setdefault(opt, []).append(vid)

    # cross-reference CSV (shared features only)
    csv_path = cfg.dimacs_root / "features_and_variable_ids" / f"{vspec.dimacs_token}.csv"
    if csv_path.exists():
        shared = pd.read_csv(csv_path)
    else:
        LOG.warning("cross-reference CSV missing: %s", csv_path)
        shared = pd.DataFrame(columns=["Feature", "KConfigReaderId", "KMaxId"])
    return FeatureMapping(version, translator, var_to_option, option_to_vars, shared)


def dimacs_file(cfg: Config, version: str, translator: str) -> Path:
    """Resolve the DIMACS file path for a version/translator, tolerating the
    capitalisation variants used in the Zenodo archive."""
    vspec = cfg.version(version)
    root = cfg.dimacs_root / "dimacs"
    for tr in _translator_variants(translator):
        cand = root / f"{vspec.dimacs_token}__{tr}.dimacs"
        if cand.exists():
            return cand
    # fall back to a glob so a missing version fails loudly with context
    matches = sorted(root.glob(f"{vspec.dimacs_token}__*.dimacs"))
    if matches:
        return matches[0]
    raise FileNotFoundError(
        f"No DIMACS file for {vspec.dimacs_token} ({translator}) under {root}. "
        f"Did you unzip the Zenodo dataset into paths.dimacs_root?"
    )


def _translator_variants(translator: str) -> List[str]:
    t = translator.lower()
    if t in ("kmax",):
        return ["KMax", "Kmax", "KMAX"]
    return ["KConfigReader", "KconfigReader", "Kconfigreader"]


def align_options(tux_columns: List[str], mapping: FeatureMapping) -> Tuple[List[str], List[str]]:
    """Intersect the TuxKConfig option columns with the options present in the
    DIMACS encoding. Returns (common, tux_only)."""
    dimacs_opts = set(mapping.option_to_vars.keys())
    common = [c for c in tux_columns if c in dimacs_opts]
    tux_only = [c for c in tux_columns if c not in dimacs_opts]
    LOG.info("Option alignment %s: %d/%d TuxKConfig options found in DIMACS (%d unmatched)",
             mapping.version, len(common), len(tux_columns), len(tux_only))
    return common, tux_only
