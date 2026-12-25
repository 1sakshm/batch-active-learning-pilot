"""Shared datatypes for campaigns, logs, and conformal state."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class CampaignConfig:
    """Fixed campaign settings shared across all strategies."""

    n_init: int = 8
    budget: int = 20
    seed: int = 0
    task: str = "regression"  # regression | classification
    noise_std: float = 0.0
    heteroscedastic: bool = False
    init_window: float | None = None  # relative side of a legacy sub-box for the warm start; None = full box


@dataclass
class CycleLog:
    """One append-only cycle record for reconstruction and audits."""

    cycle: int
    x: list[float]
    y: float
    y_true: float
    cell: int | str
    interval_lo: float | None
    interval_hi: float | None
    set_size: float | None
    covered: bool | None
    propensity: float
    alpha_cell: float | None
    acquisition: str
    strategy: str
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CampaignResult:
    """Aggregated outputs from one strategy run."""

    strategy: str
    seed: int
    xs: np.ndarray
    ys: np.ndarray
    y_trues: np.ndarray
    logs: list[CycleLog]
    metrics: dict[str, Any]
