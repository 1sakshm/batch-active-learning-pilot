"""PV-Lab observed-only replay and Matbench virtual-laboratory builders."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold


def _hash_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def manifest_dataset(path: Path, role: str = "input") -> dict:
    """Create a local data manifest entry."""
    return {
        "path": str(path),
        "sha256": _hash_file(path) if path.exists() else None,
        "role": role,
        "bytes": path.stat().st_size if path.exists() else 0,
    }


def build_virtual_lab_versions(
    x: np.ndarray,
    y: np.ndarray,
    versions: list[str] | None = None,
    seed: int = 0,
) -> dict[str, RandomForestRegressor]:
    """Train predeclared emulator versions before any acquisition comparison."""
    versions = versions or ["rf_depth6", "rf_depth12", "rf_depth20"]
    models: dict[str, RandomForestRegressor] = {}
    for v in versions:
        depth = int(v.split("depth")[-1])
        m = RandomForestRegressor(max_depth=depth, n_estimators=100, random_state=seed, n_jobs=1)
        m.fit(x, y)
        models[v] = m
    return models


def median_oracle(models: dict[str, RandomForestRegressor], x: np.ndarray) -> np.ndarray:
    """Frozen common oracle: pointwise median across admissible virtual labs."""
    preds = np.stack([m.predict(x) for m in models.values()], axis=0)
    return np.median(preds, axis=0)


def load_synthetic_matbench_proxy(n: int = 200, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Composition-only proxy when remote Matbench download is unavailable."""
    rng = np.random.default_rng(seed)
    x = rng.dirichlet(np.ones(5), size=n)
    # Simple composition-property proxy
    y = 2.0 * x[:, 0] + 1.5 * x[:, 2] - 0.5 * x[:, 4] + rng.normal(0, 0.05, n)
    return x, y


FROZEN_PROXY_HASHES = {
    "matbench_expt_gap.csv": "cefb70e398701604b141c0a813c09c6da22edee8d40619376485e15482478bcc",
    "matbench_steels.csv": "40a959a731834878f50b86c290ce200b7122998bb5d9351a475f51a44552bae9",
    "pvlab_proxy.csv": "5c9c3ff1b21332f933f3096c272c36e9fe12bfbe72f169a15a88b89a423d1182",
}


def verify_frozen_hash(path: Path, expected: str) -> str:
    """Return sha256; raise if it does not match the frozen proxy digest."""
    got = _hash_file(path)
    if got != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}: got {got}, expected {expected}")
    return got


def load_study_b_dataset(name: str, data_dir: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """Load a frozen Study B table. Existing CSVs are synthetic Dirichlet proxies, not public dumps."""
    data_dir.mkdir(parents=True, exist_ok=True)
    cache = data_dir / f"{name}.csv"
    public = data_dir / "public" / f"{name}.csv"
    source = cache
    kind = "synthetic_dirichlet_proxy"
    if public.exists():
        source = public
        kind = "hashed_public"
    if not source.exists():
        raise FileNotFoundError(
            f"Study B table missing: {source}. Do not silently synthesise; fetch or copy a hashed file."
        )
    expected = FROZEN_PROXY_HASHES.get(source.name)
    digest = _hash_file(source)
    if kind == "synthetic_dirichlet_proxy" and expected is not None:
        verify_frozen_hash(source, expected)
    df = pd.read_csv(source)
    y = df.pop("y").to_numpy()
    x = df.to_numpy()
    manifest = manifest_dataset(source)
    manifest["kind"] = kind
    manifest["public"] = kind == "hashed_public"
    manifest["sha256"] = digest
    return x, y, manifest
