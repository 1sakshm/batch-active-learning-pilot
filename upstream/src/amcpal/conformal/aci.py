"""Adaptive Conformal Inference (ACI) alpha updates."""

from __future__ import annotations


def aci_update(alpha: float, covered: bool, gamma: float = 0.05) -> float:
    """Online miscoverage level adjustment after one revealed outcome."""
    err = 0.0 if covered else 1.0
    return float(min(0.5, max(0.001, alpha + gamma * (err - alpha))))
