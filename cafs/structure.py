"""Structure layer.

Turns a DIMACS formula into per-option *structural metrics* that summarise
how each Kconfig option sits inside the constraint network:

* **VIG metrics** (undirected variable-interaction graph): degree, weighted
  strength, PageRank, eigenvector centrality, k-core number, clustering,
  community membership/size, (optional) betweenness.
* **Implication metrics** (directed graph extracted from binary clauses):
  forcing out-degree and forcing reach -- a cheap, language-agnostic proxy
  for how much code enabling an option pulls in (the mechanism behind binary
  size), plus mutex degree.
* **Backbone flags**: whether the option is core/dead.

The output is one tidy ``DataFrame`` per version, indexed by canonical option
name, cached as parquet. This is the only artifact the selection layer needs.
"""
from __future__ import annotations

import logging
from collections import defaultdict, deque
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .config import Config
from .data import (DimacsHeader, FeatureMapping, build_feature_mapping,
                   dimacs_file, iter_clauses, parse_dimacs_header)

LOG = logging.getLogger("cafs.structure")

STRUCTURAL_COLUMNS = [
    "degree", "strength", "pagerank", "eigenvector", "kcore", "clustering",
    "community_id", "community_size", "betweenness",
    "impl_out_degree", "impl_out_reach", "impl_in_degree", "mutex_degree",
    "clause_count", "is_core", "is_dead",
]


# ==========================================================================
# Graph construction (single streaming pass over clauses)
# ==========================================================================
def _accumulate_graphs(cfg: Config, mapping: FeatureMapping,
                       path: Path) -> Tuple[dict, dict, dict, dict, dict, dict]:
    """Single pass building option-level VIG edges and implication edges.

    Returns
    -------
    vig_edges      : {(u,v): weight}     undirected co-occurrence
    clause_count   : {option: int}       #clauses the option appears in
    force_edges    : {(u,v): weight}     u active -> v active (binary clauses)
    mutex_edges    : {(u,v): weight}     u and v mutually exclusive
    in_force       : {option: int}       #incoming forcing edges
    out_force_adj  : {option: set}       forcing adjacency (for reach BFS)
    """
    max_arity = int(cfg.get("structure", "max_arity_for_pairs", default=64))
    v2o = mapping.var_to_option

    vig_edges: Dict[Tuple[str, str], int] = defaultdict(int)
    clause_count: Dict[str, int] = defaultdict(int)
    force_edges: Dict[Tuple[str, str], int] = defaultdict(int)
    mutex_edges: Dict[Tuple[str, str], int] = defaultdict(int)
    out_force_adj: Dict[str, set] = defaultdict(set)
    in_force: Dict[str, int] = defaultdict(int)

    n_clauses = 0
    for clause in iter_clauses(path):
        n_clauses += 1
        # map literals to (option, polarity), dropping unmapped (Tseitin/guard)
        lits = []
        opts = set()
        for lit in clause:
            opt = v2o.get(abs(lit))
            if opt is None:
                continue
            lits.append((opt, lit > 0))
            opts.add(opt)
        if not opts:
            continue
        for o in opts:
            clause_count[o] += 1

        # --- undirected VIG ---
        if 2 <= len(opts) <= max_arity:
            for a, b in combinations(sorted(opts), 2):
                vig_edges[(a, b)] += 1
        # (clauses with arity > max_arity still counted above, edges skipped)

        # --- directed implication structure from BINARY clauses ---
        if len(lits) == 2:
            (oa, pa), (ob, pb) = lits[0], lits[1]
            if oa == ob:
                continue
            # clause (la v lb) == (~la -> lb) and (~lb -> la)
            # "enabling A forces B": needs ~A -> +B  i.e. la=~A (pa False) and lb=+B (pb True)
            if (not pa) and pb:        # {~A, B}: A -> B (forcing)
                force_edges[(oa, ob)] += 1
                out_force_adj[oa].add(ob)
                in_force[ob] += 1
            if (not pb) and pa:        # {A, ~B}: B -> A (forcing)
                force_edges[(ob, oa)] += 1
                out_force_adj[ob].add(oa)
                in_force[oa] += 1
            if (not pa) and (not pb):  # {~A, ~B}: mutual exclusion
                key = tuple(sorted((oa, ob)))
                mutex_edges[key] += 1

    LOG.info("[%s] streamed %d clauses -> %d VIG edges, %d forcing edges",
             mapping.version, n_clauses, len(vig_edges), len(force_edges))
    return vig_edges, clause_count, force_edges, mutex_edges, in_force, out_force_adj


# ==========================================================================
# Centrality computation on the sparse VIG
# ==========================================================================
def _build_sparse(vig_edges: Dict[Tuple[str, str], int],
                  nodes: List[str]) -> sp.csr_matrix:
    idx = {n: i for i, n in enumerate(nodes)}
    rows, cols, data = [], [], []
    for (a, b), w in vig_edges.items():
        i, j = idx[a], idx[b]
        rows += [i, j]
        cols += [j, i]
        data += [w, w]
    A = sp.csr_matrix((data, (rows, cols)), shape=(len(nodes), len(nodes)),
                      dtype=np.float64)
    return A


def _pagerank_sparse(A: sp.csr_matrix, damping: float = 0.85,
                     max_iter: int = 200, tol: float = 1e-9) -> np.ndarray:
    n = A.shape[0]
    if n == 0:
        return np.zeros(0)
    deg = np.asarray(A.sum(axis=1)).ravel()
    deg[deg == 0] = 1.0
    # column-stochastic transition via row normalisation of symmetric A
    M = A.multiply(1.0 / deg[:, None]).tocsr()
    r = np.full(n, 1.0 / n)
    teleport = np.full(n, 1.0 / n)
    for _ in range(max_iter):
        r_new = damping * (M.T @ r) + (1.0 - damping) * teleport
        if np.abs(r_new - r).sum() < tol:
            r = r_new
            break
        r = r_new
    return r / r.sum() if r.sum() > 0 else r


def _eigenvector_sparse(A: sp.csr_matrix, max_iter: int = 300,
                        tol: float = 1e-9) -> np.ndarray:
    n = A.shape[0]
    if n == 0:
        return np.zeros(0)
    x = np.full(n, 1.0 / np.sqrt(n))
    for _ in range(max_iter):
        x_new = A @ x
        norm = np.linalg.norm(x_new)
        if norm == 0:
            return np.zeros(n)
        x_new /= norm
        if np.abs(x_new - x).sum() < tol:
            x = x_new
            break
        x = x_new
    return np.abs(x)


def _kcore_and_clustering(vig_edges, nodes, max_arity_nodes=200_000):
    """Compute k-core number, clustering coefficient and communities via
    networkx. Falls back gracefully if networkx is unavailable."""
    try:
        import networkx as nx
    except ImportError:  # pragma: no cover
        z = {n: 0 for n in nodes}
        return z, {n: 0.0 for n in nodes}, {n: 0 for n in nodes}

    G = nx.Graph()
    G.add_nodes_from(nodes)
    for (a, b), w in vig_edges.items():
        G.add_edge(a, b, weight=w)
    core = nx.core_number(G) if G.number_of_edges() else {n: 0 for n in nodes}
    # clustering can be expensive; only on graphs of moderate size
    if G.number_of_nodes() <= 50_000:
        clustering = nx.clustering(G)
    else:
        clustering = {n: 0.0 for n in nodes}
    return core, clustering, G


def _communities(G, backend: str = "louvain") -> Dict[str, int]:
    try:
        import networkx as nx
    except ImportError:  # pragma: no cover
        return {}
    if G is None or G.number_of_nodes() == 0:
        return {}
    if backend == "louvain":
        try:
            import community as community_louvain  # python-louvain
            part = community_louvain.best_partition(G, weight="weight")
            return part
        except Exception as exc:  # noqa: BLE001
            LOG.warning("louvain unavailable (%s); using label propagation", exc)
    # fallback: networkx label propagation
    from networkx.algorithms.community import asyn_lpa_communities
    part: Dict[str, int] = {}
    for cid, comm in enumerate(asyn_lpa_communities(G, weight="weight", seed=0)):
        for node in comm:
            part[node] = cid
    return part


def _betweenness(G, cfg: Config) -> Dict[str, float]:
    try:
        import networkx as nx
    except ImportError:  # pragma: no cover
        return {}
    if G is None or G.number_of_nodes() == 0:
        return {}
    exact = bool(cfg.get("structure", "exact_betweenness", default=False))
    if exact and G.number_of_nodes() <= 5000:
        return nx.betweenness_centrality(G, weight="weight", normalized=True)
    k = min(int(cfg.get("structure", "betweenness_pivots", default=256)),
            G.number_of_nodes())
    return nx.betweenness_centrality(G, k=k, weight="weight",
                                     normalized=True, seed=0)


def _forcing_reach(out_force_adj: Dict[str, set], nodes: List[str],
                   reach_cap: int) -> Dict[str, int]:
    """Number of options reachable by following forcing edges (BFS, capped).
    Captures 'enabling this option transitively pulls in N options'."""
    reach: Dict[str, int] = {}
    for src in nodes:
        if src not in out_force_adj:
            reach[src] = 0
            continue
        seen = set()
        dq = deque([src])
        while dq and len(seen) < reach_cap:
            cur = dq.popleft()
            for nxt in out_force_adj.get(cur, ()):  # noqa: A001
                if nxt not in seen and nxt != src:
                    seen.add(nxt)
                    dq.append(nxt)
        reach[src] = len(seen)
    return reach


# ==========================================================================
# Backbone (core/dead) detection
# ==========================================================================
def _unit_backbone(path: Path, header: DimacsHeader) -> Tuple[set, set]:
    """Sound-but-incomplete backbone via iterated unit propagation.

    Repeatedly assigns forced literals from unit clauses and simplifies.
    Returns (core_vars, dead_vars) as sets of variable ids.
    """
    # Represent clauses as sets of signed literals; iterate to a fixpoint.
    clauses = [set(c) for c in iter_clauses(path)]
    assign: Dict[int, bool] = {}
    changed = True
    while changed:
        changed = False
        new_clauses = []
        for c in clauses:
            sat = False
            lits = []
            for lit in c:
                v, pos = abs(lit), lit > 0
                if v in assign:
                    if assign[v] == pos:
                        sat = True
                        break
                    # else literal false -> drop it
                else:
                    lits.append(lit)
            if sat:
                continue
            if len(lits) == 1:
                lit = lits[0]
                v, pos = abs(lit), lit > 0
                if v not in assign:
                    assign[v] = pos
                    changed = True
                continue
            new_clauses.append(set(lits))
        clauses = new_clauses
    core = {v for v, p in assign.items() if p}
    dead = {v for v, p in assign.items() if not p}
    return core, dead


def _sat_backbone(path: Path, header: DimacsHeader) -> Tuple[set, set]:
    """Complete backbone via PySAT (expensive). Falls back to unit backbone
    if PySAT is unavailable or the formula exceeds the configured size."""
    try:
        from pysat.formula import CNF
        from pysat.solvers import Cadical153 as Solver  # type: ignore
    except Exception as exc:  # noqa: BLE001
        LOG.warning("PySAT unavailable (%s); using unit backbone", exc)
        return _unit_backbone(path, header)

    cnf = CNF(from_clauses=[list(c) for c in iter_clauses(path)])
    core: set = set()
    dead: set = set()
    with Solver(bootstrap_with=cnf.clauses) as s:
        if not s.solve():
            return core, dead  # UNSAT formula: undefined backbone
        model = s.get_model()
        candidates = list(model)
        for lit in candidates:
            v = abs(lit)
            # test the opposite polarity: if UNSAT, lit is backbone
            if not s.solve(assumptions=[-lit]):
                if lit > 0:
                    core.add(v)
                else:
                    dead.add(v)
    return core, dead


def compute_backbone(cfg: Config, path: Path, header: DimacsHeader) -> Tuple[set, set]:
    mode = cfg.get("structure", "backbone_mode", default="unit")
    if mode == "summary_only":
        return set(), set()
    if mode == "sat":
        limit = int(cfg.get("structure", "backbone_sat_var_limit", default=5000))
        if header.n_vars <= limit:
            return _sat_backbone(path, header)
        LOG.info("Formula has %d vars > limit; using unit backbone", header.n_vars)
    return _unit_backbone(path, header)


# ==========================================================================
# Public entry point
# ==========================================================================
def compute_structural_metrics(cfg: Config, version: str,
                               force: bool = False) -> pd.DataFrame:
    """Compute (or load from cache) the per-option structural metrics table."""
    out = cfg.structure_dir / f"struct_{version.replace('.', '-')}_{cfg.translator}.parquet"
    if out.exists() and not force:
        LOG.info("Loading cached structure: %s", out)
        return pd.read_parquet(out)

    path = dimacs_file(cfg, version, cfg.translator)
    LOG.info("[%s] parsing header of %s", version, path.name)
    header = parse_dimacs_header(path)
    mapping = build_feature_mapping(cfg, version, header)

    (vig_edges, clause_count, force_edges, mutex_edges,
     in_force, out_force_adj) = _accumulate_graphs(cfg, mapping, path)

    nodes = sorted(mapping.option_to_vars.keys())
    LOG.info("[%s] %d option nodes", version, len(nodes))

    # --- VIG centralities ---
    A = _build_sparse(vig_edges, nodes)
    degree = np.asarray((A > 0).sum(axis=1)).ravel().astype(float)
    strength = np.asarray(A.sum(axis=1)).ravel().astype(float)
    pagerank = _pagerank_sparse(A)
    eigenvector = _eigenvector_sparse(A)
    core, clustering, G = _kcore_and_clustering(vig_edges, nodes)
    communities = _communities(G, cfg.get("structure", "community_backend", default="louvain"))
    betweenness = _betweenness(G, cfg)

    # community sizes
    comm_size_map: Dict[int, int] = defaultdict(int)
    for n in nodes:
        comm_size_map[communities.get(n, -1)] += 1

    # --- implication metrics ---
    out_deg = {n: len(out_force_adj.get(n, ())) for n in nodes}
    reach_cap = int(cfg.get("structure", "reach_cap", default=5000))
    reach = _forcing_reach(out_force_adj, nodes, reach_cap)
    mutex_deg: Dict[str, int] = defaultdict(int)
    for (a, b), w in mutex_edges.items():
        mutex_deg[a] += 1
        mutex_deg[b] += 1

    # --- backbone ---
    core_vars, dead_vars = compute_backbone(cfg, path, header)
    core_opts = {mapping.var_to_option[v] for v in core_vars if v in mapping.var_to_option}
    dead_opts = {mapping.var_to_option[v] for v in dead_vars if v in mapping.var_to_option}

    rows = []
    for i, n in enumerate(nodes):
        rows.append({
            "option": n,
            "degree": degree[i],
            "strength": strength[i],
            "pagerank": pagerank[i] if i < len(pagerank) else 0.0,
            "eigenvector": eigenvector[i] if i < len(eigenvector) else 0.0,
            "kcore": float(core.get(n, 0)),
            "clustering": float(clustering.get(n, 0.0)),
            "community_id": int(communities.get(n, -1)),
            "community_size": int(comm_size_map.get(communities.get(n, -1), 0)),
            "betweenness": float(betweenness.get(n, 0.0)),
            "impl_out_degree": float(out_deg.get(n, 0)),
            "impl_out_reach": float(reach.get(n, 0)),
            "impl_in_degree": float(in_force.get(n, 0)),
            "mutex_degree": float(mutex_deg.get(n, 0)),
            "clause_count": float(clause_count.get(n, 0)),
            "is_core": bool(n in core_opts),
            "is_dead": bool(n in dead_opts),
        })
    df = pd.DataFrame(rows).set_index("option")
    df.to_parquet(out)
    LOG.info("[%s] wrote structural metrics -> %s", version, out)
    return df


def composite_score(df: pd.DataFrame, cfg: Config) -> pd.Series:
    """Z-scored weighted sum of structural metrics -> single salience score."""
    weights = cfg.get("composite_weights", default={}) or {}
    score = pd.Series(0.0, index=df.index)
    for metric, w in weights.items():
        if metric not in df.columns:
            continue
        col = df[metric].astype(float)
        sd = col.std(ddof=0)
        z = (col - col.mean()) / sd if sd > 0 else col * 0.0
        score = score + float(w) * z
    return score
