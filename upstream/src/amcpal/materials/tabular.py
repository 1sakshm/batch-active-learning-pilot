"""Public experimental materials tables as exact discrete oracles (PV-Lab benchmarking set, MIT licence).

Each unique measured condition is one candidate; `true_response` is the replicate mean (sign-flipped for
minimised objectives) and observation noise is the pooled within-condition replicate standard deviation.
Inputs are min-max normalised to the unit box so that every strategy (GP lengthscale bounds, Mondrian cut
at 0.5, Sobol prefixes) sees the same coordinate system as the synthetic families; raw ranges are kept in
`describe()`. Files are SHA-256 frozen in data/pvlab/HASHES.json and are never regenerated.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "pvlab"
HASHES = DATA_DIR / "HASHES.json"

# name -> (file, objective column, maximise?) ; input columns are every other column.
PVLAB_DATASETS: dict[str, tuple[str, str, bool]] = {
    "pvlab_crossed_barrel": ("Crossed_barrel_dataset.csv", "toughness", True),
    "pvlab_p3ht": ("P3HT_dataset.csv", "Conductivity (measured) (S/cm)", True),
    "pvlab_agnp": ("AgNP_dataset.csv", "loss", False),
    "pvlab_perovskite": ("Perovskite_dataset.csv", "Instability index", False),
    "pvlab_autoam": ("AutoAM_dataset.csv", "Score", True),
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_table(name: str, data_dir: Path = DATA_DIR) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Raw rows (x, y, input column names) with hash verification against HASHES.json."""
    fname, ycol, _ = PVLAB_DATASETS[name]
    path = data_dir / fname
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run experiments/fetch_public_oracles.py (no synthetic fallback)")
    frozen = json.loads(HASHES.read_text())["files"] if HASHES.exists() else {}
    if fname in frozen and sha256_file(path) != frozen[fname]:
        raise ValueError(f"{fname} hash mismatch against {HASHES}")
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    xcols = [c for c in rows[0].keys() if c != ycol]
    x = np.array([[float(r[c]) for c in xcols] for r in rows], dtype=float)
    y = np.array([float(r[ycol]) for r in rows], dtype=float)
    return x, y, xcols


def aggregate_replicates(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Unique conditions, replicate means, pooled within-condition std, replicate counts."""
    ux, inv = np.unique(np.round(x, 9), axis=0, return_inverse=True)
    inv = inv.ravel()
    counts = np.bincount(inv, minlength=len(ux)).astype(float)
    means = np.bincount(inv, weights=y, minlength=len(ux)) / counts
    resid = y - means[inv]
    dof = float(len(y) - len(ux))
    pooled = float(np.sqrt(np.sum(resid**2) / dof)) if dof > 0 else 0.0
    return ux, means, pooled, counts


class TabularPoolLandscape:
    """Frozen discrete oracle over measured conditions; the candidate pool is the table itself."""

    discrete_pool = True
    noise_scale = 0.0  # not used by apply_noise_multiplier for real oracles

    def __init__(self, name: str, data_dir: Path = DATA_DIR):
        if name not in PVLAB_DATASETS:
            raise KeyError(f"unknown PV-Lab dataset {name!r}")
        x, y, self.columns = load_table(name, data_dir)
        _, _, maximise = PVLAB_DATASETS[name]
        ux, means, pooled, counts = aggregate_replicates(x, y)
        self.name = name
        self.dim = int(ux.shape[1])
        self.raw_lo, self.raw_hi = ux.min(axis=0), ux.max(axis=0)
        scale = np.where(self.raw_hi > self.raw_lo, self.raw_hi - self.raw_lo, 1.0)
        self._x = (ux - self.raw_lo) / scale  # unit-box coordinates
        self._y = means if maximise else -means  # always maximise internally
        self.replicate_std = float(pooled)
        self.n_rows = int(len(y))
        self.n_unique = int(len(ux))
        self.mean_replicates = float(counts.mean())
        self.bounds = (np.zeros(self.dim), np.ones(self.dim))

    def candidate_pool(self) -> np.ndarray:
        return self._x.copy()

    def to_raw(self, x: np.ndarray) -> np.ndarray:
        """Unit-box coordinates back to the table's physical units."""
        return self.raw_lo + np.atleast_2d(x) * (self.raw_hi - self.raw_lo)

    def _row_index(self, x: np.ndarray) -> np.ndarray:
        """Nearest pool row (exact for pool points)."""
        xn = np.atleast_2d(x)
        return np.argmin(np.linalg.norm(self._x[None, :, :] - xn[:, None, :], axis=-1), axis=1)

    def true_response(self, x: np.ndarray) -> np.ndarray:
        return self._y[self._row_index(x)]

    def noise_std(self, x: np.ndarray) -> np.ndarray:
        return np.full(np.atleast_2d(x).shape[0], self.replicate_std)

    def is_feasible(self, x: np.ndarray) -> np.ndarray:
        return np.ones(np.atleast_2d(x).shape[0], dtype=bool)

    def regime(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(x)
        return (x[:, 0] > np.median(self._x[:, 0])).astype(int)

    def optimum_value(self) -> float:
        return float(np.max(self._y))

    def optimum_location(self) -> np.ndarray:
        return self._x[int(np.argmax(self._y))]

    def verify_optimum_grid(self, n: int = 50) -> dict:
        return {"grid_max": self.optimum_value(), "declared_opt": self.optimum_value(), "abs_gap": 0.0}

    def describe(self) -> dict:
        """Provenance block for run payloads."""
        fname = PVLAB_DATASETS[self.name][0]
        return {
            "dataset": self.name,
            "file": fname,
            "sha256": sha256_file(DATA_DIR / fname),
            "n_rows": self.n_rows,
            "n_unique": self.n_unique,
            "mean_replicates": self.mean_replicates,
            "replicate_std": self.replicate_std,
            "maximise": PVLAB_DATASETS[self.name][2],
            "inputs": self.columns,
            "raw_lo": self.raw_lo.tolist(),
            "raw_hi": self.raw_hi.tolist(),
            "input_scaling": "min-max to unit box",
        }
