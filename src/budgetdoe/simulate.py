"""Simulated trials with real curve fits, to check the formulas."""

from __future__ import annotations

import numpy as np

from .plan import Plan, Situation, visit_precision


def simulate(
    p: Plan, s: Situation, rng: np.random.Generator, trials: int = 200, per_plot: bool = False
) -> np.ndarray:
    """Relative SE of each target from fitted curves (one treatment pair per trial).

    Every plot gets its own parameters and a measured curve. The curve is fitted to the
    treatment means, or with per_plot to every plot, averaging the fitted targets. The SE
    is half the width of the central 68 % of the differences, because a few curves with
    bad luck give wild estimates.
    """
    theta = s.theta[0]
    hand, drone = visit_precision(s, p.replicates, p.samples)
    visits = [(d, "hand") for d in p.hand] + [(d, "drone") for d in p.drone]
    t = np.array([s.days[d] for d, _ in visits], float)
    by_hand = np.array([k == "hand" for _, k in visits])
    w = np.where(by_hand, hand, drone) / p.replicates
    noise = np.where(by_hand, s.hand_sd / np.sqrt(p.samples), s.drone_sd)
    bias = np.where(by_hand, 0.0, s.drone_bias)
    sd = np.abs(theta) * np.array(s.between_cv) * p.area ** (-s.smith / 2)
    truth = np.array([g(theta) for _, g, _ in s.targets])
    diffs = []
    for _ in range(trials):
        mean = []
        for _ in range(2):
            shared = bias * rng.normal(size=len(t))
            own = theta + sd * rng.normal(size=(p.replicates, len(theta)))
            y = (
                np.array([s.curve.f(t, q) for q in own])
                + shared
                + noise * rng.normal(size=(p.replicates, len(t)))
            )
            if not per_plot:
                y, own = y.mean(0, keepdims=True), theta[None]
            fits = [_fit(s.curve, t, z, w, q) for z, q in zip(y, own)]
            est = [[g(q) / g0 for (_, g, _), g0 in zip(s.targets, truth)] for q in fits]
            mean.append(np.mean(est, 0))
        diffs.append(mean[0] - mean[1])
    low, high = np.quantile(diffs, [0.1587, 0.8413], axis=0)
    return (high - low) / 2


def _fit(curve, t, y, w, start, steps: int = 30) -> np.ndarray:
    """Weighted least squares by damped Gauss-Newton steps, within 1/4 to 4 times the start."""
    x = np.array(start, float)
    low, high = np.minimum(x / 4, x * 4), np.maximum(x / 4, x * 4)
    r = y - curve.f(t, x)
    loss, damp = w @ r**2, 1e-6
    for _ in range(steps):
        J = curve.jacobian(t, x)
        A = J.T @ (w[:, None] * J)
        ridge = np.diag(damp * np.diag(A) + 1e-12 * np.trace(A))
        new = np.clip(x + np.linalg.solve(A + ridge, J.T @ (w * r)), low, high)
        q = y - curve.f(t, new)
        if w @ q**2 < loss:
            done = loss - w @ q**2 < 1e-9 * loss
            x, r, loss, damp = new, q, w @ q**2, damp / 5
            if done:
                break
        else:
            damp = max(damp * 10, 1e-4)
    return x
