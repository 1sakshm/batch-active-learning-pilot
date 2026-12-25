"""Surrogate models with a common predict interface."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from amcpal.gp import GPConfig, GPRPosterior


@dataclass
class EnsembleSurrogate:
    """RF bootstrap ensemble plus optional GP for ALMLBO."""

    n_estimators: int = 50
    gp_config: GPConfig | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> EnsembleSurrogate:
        x = np.atleast_2d(x)
        y = np.asarray(y, dtype=float).ravel()
        self.rf_ = RandomForestRegressor(
            n_estimators=self.n_estimators, random_state=0, n_jobs=1
        )
        self.rf_.fit(x, y)
        self.gp_ = GPRPosterior.fit(x, y, self.gp_config or GPConfig())
        self.y_train_ = y
        return self

    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Mean and ensemble std across tree predictions."""
        x = np.atleast_2d(x)
        preds = np.stack([t.predict(x) for t in self.rf_.estimators_], axis=0)
        return preds.mean(axis=0), preds.std(axis=0)

    def gp_predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.gp_.predict(x)


def rf_predict(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray) -> np.ndarray:
    """Simple RF point predictor for cross-fitting."""
    model = RandomForestRegressor(n_estimators=30, random_state=0, n_jobs=1)
    model.fit(x_train, y_train)
    return model.predict(np.atleast_2d(x_test)).ravel()
