"""Typed configuration loader.

Loads ``config.yaml`` once and exposes it as a lightweight object with
attribute access and resolved (absolute) paths. All scripts/modules call
``load_config()`` so there is a single source of truth.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

LOG = logging.getLogger("cafs")


@dataclass
class VersionSpec:
    name: str
    dimacs_token: str
    openml_id: Optional[int] = None


@dataclass
class Config:
    raw: Dict[str, Any]
    root: Path

    # resolved paths
    dimacs_root: Path = field(init=False)
    cache_dir: Path = field(init=False)
    structure_dir: Path = field(init=False)
    results_dir: Path = field(init=False)
    figures_dir: Path = field(init=False)

    versions: List[VersionSpec] = field(init=False)

    def __post_init__(self) -> None:
        p = self.raw["paths"]
        self.dimacs_root = self._abs(p["dimacs_root"])
        self.cache_dir = self._abs(p["cache_dir"])
        self.structure_dir = self._abs(p["structure_dir"])
        self.results_dir = self._abs(p["results_dir"])
        self.figures_dir = self._abs(p["figures_dir"])
        for d in (self.cache_dir, self.structure_dir, self.results_dir, self.figures_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.versions = [
            VersionSpec(name=str(v["name"]), dimacs_token=v["dimacs_token"],
                        openml_id=v.get("openml_id"))
            for v in self.raw["versions"]
        ]

    def _abs(self, rel: str) -> Path:
        path = Path(rel)
        return path if path.is_absolute() else (self.root / path)

    # convenience accessors -------------------------------------------------
    @property
    def translator(self) -> str:
        return self.raw["translator"]

    @property
    def target(self) -> str:
        return self.raw["target"]

    @property
    def target_columns(self) -> List[str]:
        return list(self.raw["target_columns"])

    @property
    def drop_columns(self) -> List[str]:
        return list(self.raw["drop_columns"])

    def get(self, *keys: str, default: Any = None) -> Any:
        node: Any = self.raw
        for k in keys:
            if not isinstance(node, dict) or k not in node:
                return default
            node = node[k]
        return node

    def version(self, name: str) -> VersionSpec:
        for v in self.versions:
            if v.name == name:
                return v
        raise KeyError(f"unknown version {name!r}")


def load_config(path: str | os.PathLike | None = None) -> Config:
    """Load configuration. Defaults to ``config.yaml`` at the repo root."""
    if path is None:
        # repo root = parent of the package directory
        root = Path(__file__).resolve().parent.parent
        path = root / "config.yaml"
    else:
        path = Path(path).resolve()
        root = path.parent
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    cfg = Config(raw=raw, root=root)
    _setup_logging(cfg.get("logging", "level", default="INFO"))
    return cfg


def _setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, str(level).upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
