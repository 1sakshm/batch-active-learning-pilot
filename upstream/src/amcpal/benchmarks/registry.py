"""Versioned benchmark family registry. v1 piecewise is locked; v2 families are distinct classes."""

from __future__ import annotations

from amcpal.benchmarks.base import REGISTRY_VERSION
from amcpal.benchmarks.families import (
    AnisotropicSubspace,
    DisconnectedFeasible,
    HeteroscedasticProcess,
    MixedComposition,
    Multimodal,
    PhaseBoundary,
    RareTarget,
    SmoothProcess,
)
from amcpal.benchmarks.piecewise import PiecewiseSmooth2D

FAMILIES = {
    "piecewise_smooth": PiecewiseSmooth2D,
    "smooth_process": SmoothProcess,
    "anisotropic_subspace": AnisotropicSubspace,
    "multimodal": Multimodal,
    "phase_boundary": PhaseBoundary,
    "heteroscedastic": HeteroscedasticProcess,
    "mixed_composition": MixedComposition,
    "disconnected_feasible": DisconnectedFeasible,
    "rare_target": RareTarget,
}


def make_landscape(family: str, **kwargs):
    """Instantiate a registered landscape. v2 families accept dim=; pvlab_* are frozen public tables."""
    if family.startswith("pvlab_"):
        from amcpal.materials.tabular import TabularPoolLandscape

        return TabularPoolLandscape(family)
    if family not in FAMILIES:
        raise KeyError(f"Unknown family: {family}")
    cls = FAMILIES[family]
    if cls is PiecewiseSmooth2D:
        kwargs.pop("dim", None)
        return cls(**{k: v for k, v in kwargs.items() if k in {"heteroscedastic", "noise_scale"}})
    return cls(**kwargs)
