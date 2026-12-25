"""Growth curves and the quantities a trial should compare."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Curve:
    """A growth curve f(t, theta) with named parameters."""

    names: tuple[str, ...]
    f: Callable[[np.ndarray, np.ndarray], np.ndarray]

    def jacobian(self, t, theta) -> np.ndarray:
        """Derivatives with respect to the parameters by central differences."""
        t, theta = np.asarray(t, float), np.asarray(theta, float)
        h = 1e-5 * np.maximum(1e-3, np.abs(theta))
        E = np.diag(h)
        return np.stack(
            [(self.f(t, theta + e) - self.f(t, theta - e)) / (2 * s) for e, s in zip(E, h)], 1
        )


def _logistic(t, p):
    return p[0] * np.exp(-np.logaddexp(0, -p[1] * (t - p[2])))


def _gompertz(t, p):
    return p[0] * np.exp(-np.exp(np.minimum(-p[1] * (t - p[2]), 50)))


def _plateau(t, p):
    # straight line up to the plateau p[0], which is reached at p[2]; slope p[1]
    return p[0] - p[1] * np.logaddexp(0, 4 * (p[2] - t)) / 4


LOGISTIC = Curve(("final size", "rate", "midpoint"), _logistic)
GOMPERTZ = Curve(("final size", "rate", "inflection"), _gompertz)
PLATEAU = Curve(("plateau", "slope", "time of plateau"), _plateau)


def largest_growth(p) -> float:
    """Highest growth rate of the logistic curve, A k / 4."""
    return p[0] * p[1] / 4


def time_to_share(p, share: float = 0.95) -> float:
    """Day on which the logistic curve reaches this share of its final size."""
    return p[2] + np.log(share / (1 - share)) / p[1]


def gradient(g: Callable, theta) -> np.ndarray:
    theta = np.asarray(theta, float)
    h = 1e-6 * np.maximum(1e-3, np.abs(theta))
    return np.array([(g(theta + e) - g(theta - e)) / (2 * s) for e, s in zip(np.diag(h), h)])
