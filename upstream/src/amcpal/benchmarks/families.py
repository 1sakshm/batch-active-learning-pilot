"""Mechanism-distinct nonlinear landscapes (registry v2.0). Extra dims are scientific, not aliases."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from amcpal.benchmarks.base import UnitBoxLandscape


@dataclass
class SmoothProcess(UnitBoxLandscape):
    """One broad nonlinear optimum; all coordinates active with similar coupling."""

    name: str = "smooth_process"

    def true_response(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(x)
        z = x - self._opt
        quad = -np.sum(z * z, axis=1)
        couple = 0.15 * np.sin(4.0 * np.pi * x[:, 0]) * np.sin(2.0 * np.pi * x[:, 1])
        if self.dim > 2:
            couple = couple + 0.05 * self.extra_dim_scale() * np.sum(np.sin(2.0 * np.pi * x[:, 2:]), axis=1)
        return quad + couple


@dataclass
class AnisotropicSubspace(UnitBoxLandscape):
    """Narrow high-value ridge in an active 2D subspace; remaining coords are distractors."""

    name: str = "anisotropic_subspace"

    def true_response(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(x)
        a = x[:, 0] - self._opt[0]
        b = x[:, 1] - self._opt[1]
        ridge = 4.0 * np.exp(-(a * a / 0.004 + b * b / 0.02))
        distractor = (
            -0.02 * self.extra_dim_scale() * np.sum((x[:, 2:] - 0.5) ** 2, axis=1) if self.dim > 2 else 0.0
        )
        return ridge + distractor - 0.3 * (a * a + 4.0 * b * b)


@dataclass
class Multimodal(UnitBoxLandscape):
    """Several nonlinear peaks; a deceptive local maximum and a narrower global peak."""

    name: str = "multimodal"

    def _default_optimum(self) -> np.ndarray:
        loc = np.full(self.dim, 0.5)
        loc[0], loc[1] = 0.82, 0.18
        return loc

    def true_response(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(x)
        peaks = (
            2.2 * np.exp(-((x[:, 0] - 0.22) ** 2 + (x[:, 1] - 0.78) ** 2) / 0.03)
            + 1.6 * np.exp(-((x[:, 0] - 0.55) ** 2 + (x[:, 1] - 0.55) ** 2) / 0.04)
            + 3.4 * np.exp(-((x[:, 0] - 0.82) ** 2 + (x[:, 1] - 0.18) ** 2) / 0.008)
        )
        if self.dim > 2:
            peaks = peaks * (1.0 - 0.08 * self.extra_dim_scale() * np.sum((x[:, 2:] - 0.5) ** 2, axis=1))
        return peaks


@dataclass
class PhaseBoundary(UnitBoxLandscape):
    """Two processing regimes split at x0=0.5, each with a different nonlinear map."""

    name: str = "phase_boundary"

    def _default_optimum(self) -> np.ndarray:
        loc = np.full(self.dim, 0.5)
        loc[0], loc[1] = 0.78, 0.62
        return loc

    def true_response(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(x)
        left = -((x[:, 0] - 0.25) ** 2 + 3.0 * (x[:, 1] - 0.4) ** 2) + 0.4 * np.sin(6.0 * np.pi * x[:, 1])
        right = (
            -1.5 * ((x[:, 0] - 0.75) ** 2 + (x[:, 1] - 0.6) ** 2)
            + 3.2 * np.exp(-((x[:, 0] - 0.78) ** 2 + (x[:, 1] - 0.62) ** 2) / 0.003)
        )
        if self.dim > 2:
            # Extra dims couple only in the high-x0 regime.
            right = right - 0.4 * self.extra_dim_scale() * np.sum((x[:, 2:] - 0.35) ** 2, axis=1)
        return np.where(x[:, 0] <= 0.5, left, right)


@dataclass
class HeteroscedasticProcess(SmoothProcess):
    """Same nonlinear mean as smooth_process; noise grows away from the optimum."""

    name: str = "heteroscedastic"
    heteroscedastic: bool = True
    noise_scale: float = 0.08


@dataclass
class MixedComposition(UnitBoxLandscape):
    """Simplex composition (first 3 coords renormalised) plus nonlinear process settings."""

    name: str = "mixed_composition"

    def _default_optimum(self) -> np.ndarray:
        loc = np.full(self.dim, 0.5)
        mix = np.array([0.55, 0.30, 0.15][: self.dim])
        loc[: len(mix)] = mix
        if self.dim > 3:
            loc[3] = 0.7
        return loc

    def _composition(self, x: np.ndarray) -> np.ndarray:
        c = np.abs(x[:, : min(3, x.shape[1])]) + 1e-8
        return c / c.sum(axis=1, keepdims=True)

    def true_response(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(x)
        c = self._composition(x)
        mix = 4.0 * c[:, 0] * (c[:, 1] if c.shape[1] > 1 else 1.0)
        if c.shape[1] > 2:
            mix = mix - 1.2 * c[:, 2] + 0.8 * np.log(c[:, 0] + 0.05)
        else:
            mix = mix + 0.8 * np.log(c[:, 0] + 0.05)
        if self.dim > 3:
            mix = mix - 2.0 * (x[:, 3] - 0.7) ** 2
        if self.dim > 4:
            mix = mix - 0.3 * self.extra_dim_scale() * np.sum((x[:, 4:] - 0.5) ** 2, axis=1)
        return mix

    def is_feasible(self, x: np.ndarray) -> np.ndarray:
        base = super().is_feasible(x)
        x = np.atleast_2d(x)
        if x.shape[1] < 3:
            return base
        s = x[:, :3].sum(axis=1)
        return base & (s > 0.7) & (s < 1.3)


@dataclass
class DisconnectedFeasible(UnitBoxLandscape):
    """Two feasible islands in the first two coordinates; smooth inside, masked outside."""

    name: str = "disconnected_feasible"

    def true_response(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(x)
        y = 2.5 * np.exp(-((x[:, 0] - 0.25) ** 2 + (x[:, 1] - 0.25) ** 2) / 0.02)
        y = y + 3.6 * np.exp(-((x[:, 0] - 0.78) ** 2 + (x[:, 1] - 0.72) ** 2) / 0.015)
        if self.dim > 2:
            y = y - 0.2 * self.extra_dim_scale() * np.sum((x[:, 2:] - 0.5) ** 2, axis=1)
        return np.where(self.is_feasible(x), y, -8.0)

    def is_feasible(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(x)
        in_box = super().is_feasible(x)
        d1 = (x[:, 0] - 0.25) ** 2 + (x[:, 1] - 0.25) ** 2
        d2 = (x[:, 0] - 0.78) ** 2 + (x[:, 1] - 0.72) ** 2
        return in_box & ((d1 < 0.06) | (d2 < 0.06))

    def _default_optimum(self) -> np.ndarray:
        loc = np.full(self.dim, 0.5)
        loc[0], loc[1] = 0.78, 0.72
        return loc


@dataclass
class RareTarget(UnitBoxLandscape):
    """Rough background plus a tiny high-performance needle (imbalanced discovery)."""

    name: str = "rare_target"

    def _default_optimum(self) -> np.ndarray:
        loc = np.full(self.dim, 0.5)
        loc[0], loc[1] = 0.88, 0.12
        return loc

    def true_response(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(x)
        bg = 0.3 * np.sin(8.0 * np.pi * x[:, 0]) * np.cos(6.0 * np.pi * x[:, 1])
        needle = 5.0 * np.exp(-((x[:, 0] - 0.88) ** 2 + (x[:, 1] - 0.12) ** 2) / 0.0015)
        if self.dim > 2:
            bg = bg + 0.05 * self.extra_dim_scale() * np.sum(np.sin(4.0 * np.pi * x[:, 2:]), axis=1)
        return bg + needle
