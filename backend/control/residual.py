"""Learned correction of the MPC's junction-temperature predictions: hybrid physics + ML.

The physics surrogate is fast because it is simplified (frozen properties, 5 s exponential-Euler
steps, an ideal valve loop), and a real plant drifts away from any model: a thermal interface ages,
a sensor sits differently. The MPC's offset-free bias only corrects a constant offset seen at one
point of the last plan. This model learns how the surrogate's error depends on the operating point
and on how far ahead it predicts, from the plans the MPC already made and the temperatures that
followed, and adds that error to new predictions.

* Features are physically meaningful and scaled to O(1), so a small linear model with ridge
  regularisation is enough and stays explainable (its weights are reported).
* None of the features depends on the candidate being evaluated (supply temperature, flow). The
  correction shifts all candidates' predictions alike, so the physics alone decides how a decision
  changes the outcome. An error model that sees the decisions would be queried far from its data by
  the optimiser and steer it with extrapolations.
* Exponential forgetting lets it follow a plant that changes (a fault appears, gets repaired).
* Every sample is scored before the model learns from it (prequential evaluation), so the reported
  hybrid error is out-of-sample. The correction is only applied while the physics is materially wrong
  and the learned model beats it by a clear margin; otherwise it runs in shadow mode. On a healthy
  plant the surrogate is within a few tenths of a kelvin and nothing is gained by second-guessing it.
"""

from collections import deque
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

FEATURE_NAMES = (
    # planned IT power / nameplate: an error that scales with heat flux, such as a thermal
    # resistance the model gets wrong. There is deliberately no constant term: constant offsets
    # are the offset-free bias's job, and a power-proportional prior extrapolates to loads the
    # model has not seen yet on the safe side.
    "load",
    # the same, growing along the plan: 1 - exp(-h / 60 s)
    "load_x_horizon",
    # planned power minus power now: transients the surrogate smooths over
    "load_step",
    # power times (hot-spot ratio - 1): what the hot-spot scaling misses
    "load_x_hot_spot",
)
HORIZON_SCALE_S = 60.0


def residual_features(
    horizon_s: ArrayLike, load_w: ArrayLike, load_now_w: float, hotspot_ratio: float, nameplate_w: float
) -> np.ndarray:
    """Feature tensor with a trailing axis of len(FEATURE_NAMES); horizon and load broadcast together."""
    horizon, load = np.broadcast_arrays(
        1.0 - np.exp(-np.asarray(horizon_s, dtype=float) / HORIZON_SCALE_S),
        np.asarray(load_w, dtype=float) / nameplate_w,
    )
    return np.stack(
        [load, load * horizon, load - load_now_w / nameplate_w, load * (hotspot_ratio - 1.0)],
        axis=-1,
    )


@dataclass(frozen=True)
class ResidualStatus:
    samples: int
    trusted: bool
    rmse_physics_k: float
    rmse_hybrid_k: float
    weights: dict[str, float]

    def to_dict(self) -> dict:
        return {
            "samples": self.samples,
            "trusted": self.trusted,
            "rmse_physics_k": round(self.rmse_physics_k, 3),
            "rmse_hybrid_k": round(self.rmse_hybrid_k, 3),
            "weights": {name: round(value, 3) for name, value in self.weights.items()},
        }


class ResidualModel:
    def __init__(
        self,
        forgetting: float = 0.998,
        ridge: float = 1.0,
        min_samples: int = 80,
        window: int = 400,
        min_improvement: float = 0.3,
        min_physics_rmse_k: float = 0.75,
        clip_k: tuple[float, float] = (-2.0, 8.0),
    ):
        n_features = len(FEATURE_NAMES)
        self.forgetting = forgetting
        self.ridge = ridge
        self.min_samples = min_samples
        self.min_improvement = min_improvement
        self.min_physics_rmse_k = min_physics_rmse_k
        # under-predicting the junction is the dangerous direction, so the model may add more than it removes
        self.clip_k = clip_k
        self.gram = np.zeros((n_features, n_features))
        self.moment = np.zeros(n_features)
        self.weights = np.zeros(n_features)
        self.samples = 0
        self.physics_errors: deque[float] = deque(maxlen=window)
        self.hybrid_errors: deque[float] = deque(maxlen=window)
        self._trusted = False

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Learned error for the given features, whether or not it is trusted yet."""
        return np.clip(np.asarray(features) @ self.weights, *self.clip_k)

    def correction(self, features: np.ndarray) -> np.ndarray:
        """What to add to the physics prediction: the learned error once trusted, zero before."""
        if not self.trusted:
            return np.zeros(np.shape(features)[:-1])
        return self.predict(features)

    def learn(self, features: ArrayLike, errors: ArrayLike) -> None:
        """Score a batch of (features, observed error) with the current weights, then learn from it."""
        rows = np.atleast_2d(np.asarray(features, dtype=float))
        targets = np.atleast_1d(np.asarray(errors, dtype=float))
        if targets.size == 0:
            return
        self.physics_errors.extend(targets.tolist())
        self.hybrid_errors.extend((targets - self.predict(rows)).tolist())

        decay = self.forgetting ** targets.size
        self.gram = decay * self.gram + rows.T @ rows
        self.moment = decay * self.moment + rows.T @ targets
        self.weights = np.linalg.solve(self.gram + self.ridge * np.eye(len(FEATURE_NAMES)), self.moment)
        self.samples += targets.size
        self._update_trust()

    def _update_trust(self) -> None:
        # hysteresis, so the MPC does not see its correction switch on and off from one plan to the next
        physics, hybrid = self.rmse_physics_k, self.rmse_hybrid_k
        if not self._trusted:
            self._trusted = (
                self.samples >= self.min_samples
                and physics > self.min_physics_rmse_k
                and hybrid < (1.0 - self.min_improvement) * physics
            )
        elif physics < 0.5 * self.min_physics_rmse_k or hybrid > (1.0 - 0.3 * self.min_improvement) * physics:
            self._trusted = False

    @property
    def rmse_physics_k(self) -> float:
        return _rms(self.physics_errors)

    @property
    def rmse_hybrid_k(self) -> float:
        return _rms(self.hybrid_errors)

    @property
    def trusted(self) -> bool:
        return self._trusted

    def status(self) -> ResidualStatus:
        return ResidualStatus(
            samples=self.samples,
            trusted=self.trusted,
            rmse_physics_k=self.rmse_physics_k,
            rmse_hybrid_k=self.rmse_hybrid_k,
            weights=dict(zip(FEATURE_NAMES, self.weights.tolist(), strict=True)),
        )


def _rms(values: deque[float]) -> float:
    return float(np.sqrt(np.mean(np.square(values)))) if values else 0.0
