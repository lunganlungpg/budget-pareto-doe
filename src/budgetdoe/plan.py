"""What a plan costs and how precisely it compares treatments."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .growth import LOGISTIC, Curve, gradient


@dataclass(frozen=True)
class Costs:
    """All in the same currency. Replace every number by your own."""

    plot: float = 12.0  # marking, sowing, labels: per plot
    area: float = 1.5  # inputs and land: per m2
    visit: float = 40.0  # travel and set-up of one day of hand sampling
    sample: float = 2.5  # one hand sample in one plot
    flight: float = 90.0  # one drone flight over the whole trial
    drone_setup: float = 250.0  # once, if a drone is used at all
    drone_plot: float = 0.2  # image processing, per plot and flight


@dataclass(frozen=True)
class Situation:
    """The crop, the noise and the question.

    theta: rows are plausible parameter values; the criterion is averaged over them.
    between_cv: coefficient of variation of the parameters between plots of 1 m2. It falls
    with the plot area x like x^(-smith / 2) (Fairfield Smith's law).
    hand_sd, drone_sd: SD of one hand sample and of one drone value of a plot, in units of
    the measured size.
    drone_bias: SD of an error that all plots of a treatment share in one flight, because
    varieties look different at the same size. More replicates do not reduce it.
    targets: functions of theta that the trial compares between treatments, and weights.
    """

    treatments: int = 8
    theta: np.ndarray = field(default_factory=lambda: np.array([[100.0, 0.12, 50.0]]))
    curve: Curve = LOGISTIC
    between_cv: tuple[float, ...] = (0.25, 0.20, 0.08)
    smith: float = 0.5
    hand_sd: float = 9.0
    drone_sd: float = 7.0
    drone_bias: float = 3.0
    days: tuple[float, ...] = tuple(range(14, 113, 7))
    targets: tuple = ()
    costs: Costs = field(default_factory=Costs)

    def __post_init__(self):
        theta = np.atleast_2d(np.asarray(self.theta, float))
        object.__setattr__(self, "theta", theta)
        k = theta.shape[1]
        targets = self.targets or tuple(
            (name, lambda p, i=i: p[i], 1.0) for i, name in enumerate(self.curve.names)
        )
        object.__setattr__(self, "targets", targets)
        w = np.array([t[2] for t in targets], float)
        J, L = [], []
        for th in theta:
            J.append(self.curve.jacobian(np.array(self.days, float), th))
            # rows of L: relative change of each target, scaled by its weight
            L.append(np.array([gradient(g, th) / g(th) for _, g, _ in targets]))
        object.__setattr__(self, "J", np.stack(J))
        object.__setattr__(self, "L", np.stack(L))
        object.__setattr__(self, "w", w / w.sum())
        if len(self.between_cv) != k:
            raise ValueError("between_cv needs one value for each parameter")


@dataclass(frozen=True)
class Plan:
    replicates: int
    area: float
    samples: int  # hand samples per plot on each hand day
    hand: tuple[int, ...]  # indices of days
    drone: tuple[int, ...]


def cost(p: Plan, s: Situation) -> float:
    c, plots = s.costs, p.replicates * s.treatments
    total = plots * (c.plot + c.area * p.area)
    total += len(p.hand) * (c.visit + plots * p.samples * c.sample)
    if p.drone:
        total += c.drone_setup + len(p.drone) * (c.flight + plots * c.drone_plot)
    return float(total)


def visit_precision(s: Situation, r: int, samples: int) -> tuple[float, float]:
    """Information of one hand day and one flight about the size of a treatment mean."""
    return r * samples / s.hand_sd**2, 1 / (s.drone_sd**2 / r + s.drone_bias**2)


def target_variances(p: Plan, s: Situation) -> np.ndarray:
    """Squared relative standard error of a treatment difference, per target.

    Rows: parameter values, columns: targets. The mean curve of a treatment is estimated
    with covariance Omega(x) / r + (J' P J)^-1, where P holds the precisions of the
    visits. A difference of two treatments has twice that. inf if the days cannot
    identify the curve.
    """
    n = len(s.days)
    hand, drone = visit_precision(s, p.replicates, p.samples)
    precision = np.zeros(n)
    precision[list(p.hand)] += hand
    precision[list(p.drone)] += drone
    F = np.einsum("aij,i,aik->ajk", s.J, precision, s.J)
    scale = np.abs(s.theta)
    F = F * scale[:, :, None] * scale[:, None, :]  # relative parameters: well scaled
    out = np.full((len(s.theta), len(s.w)), np.inf)
    omega = np.diag(np.square(s.between_cv)) * p.area**-s.smith
    for a in range(len(F)):
        if np.linalg.eigvalsh(F[a])[0] < 1e-9 * np.trace(F[a]) or np.trace(F[a]) == 0:
            continue
        V = 2 * (omega / p.replicates + np.linalg.inv(F[a]))
        G = s.L[a] * scale[a]
        out[a] = np.einsum("ij,jk,ik->i", G, V, G)
    return out


def criterion(p: Plan, s: Situation) -> float:
    """Weighted average of the squared relative standard errors over targets and theta."""
    return float(np.mean(target_variances(p, s) @ s.w))


def relative_se(p: Plan, s: Situation) -> dict[str, float]:
    """Relative standard error of a treatment difference, per target."""
    v = np.sqrt(target_variances(p, s).mean(0))
    return {t[0]: float(x) for t, x in zip(s.targets, v)}
