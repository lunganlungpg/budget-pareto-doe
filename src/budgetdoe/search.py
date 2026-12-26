"""The best plans for every budget."""

from __future__ import annotations

from collections.abc import Iterable
from itertools import combinations

import numpy as np

from .plan import Plan, Situation, cost, criterion, relative_se, visit_precision


class _Fast:
    """Criterion of many schedules for fixed replication, area and samples."""

    def __init__(self, s: Situation):
        self.s = s
        n = len(s.days)
        scale = np.abs(s.theta)
        J = s.J * scale[:, None, :]
        unit = np.einsum("aij,aik->iajk", J, J)  # information of one visit of precision 1
        self.unit = np.concatenate([unit, unit])  # hand days, then drone days
        self.G = np.einsum("aij,i,aik->ajk", s.L * scale[:, None, :], s.w, s.L * scale[:, None, :])
        self.n = n

    def value(self, F: np.ndarray, r: int, area: float) -> np.ndarray:
        """Criterion for a stack of information matrices F[..., a, k, k]."""
        k = F.shape[-1]
        omega = np.diag(np.square(self.s.between_cv)) * area**-self.s.smith
        ok = np.linalg.eigvalsh(F)[..., 0] > 1e-9 * np.trace(F, axis1=-2, axis2=-1)
        safe = np.where(ok[..., None, None], F, np.eye(k))
        v = np.einsum("ajk,...akj->...a", self.G, omega / r + np.linalg.inv(safe))
        return np.where(ok.all(-1), 2 * v.mean(-1), np.inf)


def _exchange(chosen: list[int], U, n: int, value) -> tuple[list[int], float]:
    """Move one day at a time to the best free day until nothing helps."""
    F = U[chosen].sum(0)
    now, improved = value(F), True
    while improved:
        improved = False
        for i, d in enumerate(chosen):
            pool = range(n) if d < n else range(n, 2 * n)
            free = [x for x in pool if x not in chosen]
            if not free:
                continue
            v = value(F - U[d] + U[free])
            k = int(np.argmin(v))
            if v[k] < now - 1e-15:
                F = F - U[d] + U[free[k]]
                chosen[i], now, improved = free[k], v[k], True
    return chosen, float(now)


def schedule_path(
    s: Situation,
    r: int,
    area: float,
    samples: int,
    max_visits: int = 10,
    fast=None,
    starts: int = 4,
):
    """Good schedules of growing size for fixed replication, plot area and samples.

    For every number of hand days and flights: one evenly spread start and a few random
    ones, each improved by exchanging days.
    """
    fast = _Fast(s) if fast is None else fast
    n = fast.n
    rng = np.random.default_rng(0)
    hand_p, drone_p = visit_precision(s, r, samples)
    U = fast.unit * np.r_[np.full(n, hand_p), np.full(n, drone_p)][:, None, None, None]
    for total in range(2, max_visits + 1):
        for flights in range(total + 1):
            hand = total - flights
            if hand > n or flights > n:
                continue
            best = None
            for k in range(starts):
                if k == 0:
                    a = [round(x) for x in np.linspace(0, n - 1, hand)]
                    b = [round(x) for x in np.linspace(0, n - 1, flights + 2)[1:-1]]
                else:
                    a = rng.choice(n, hand, replace=False).tolist()
                    b = rng.choice(n, flights, replace=False).tolist()
                if len(set(a)) < hand or len(set(b)) < flights:
                    continue
                q = _exchange([*a, *(n + x for x in b)], U, n, lambda F: fast.value(F, r, area))
                if best is None or q[1] < best[1]:
                    best = q
            if best is not None and np.isfinite(best[1]):
                h = tuple(sorted(x for x in best[0] if x < n))
                yield Plan(r, area, samples, h, tuple(sorted(x - n for x in best[0] if x >= n)))


def candidates(
    s: Situation, replicates: Iterable[int] = range(2, 11), areas=(2, 4, 8, 16), samples=(1, 2, 4), max_visits: int = 8
) -> list[tuple[Plan, float, float]]:  # fmt: skip
    """(plan, cost, criterion) for good schedules under all combinations of the rest."""
    fast, out, seen = _Fast(s), [], set()
    for r in replicates:
        for area in areas:
            for m in samples:
                for p in schedule_path(s, r, float(area), m, max_visits, fast):
                    if not p.hand:  # the number of hand samples does not matter
                        p = Plan(p.replicates, p.area, 1, p.hand, p.drone)
                    if p not in seen:
                        seen.add(p)
                        out.append((p, cost(p, s), criterion(p, s)))
    return out


def pareto(plans: list[tuple[Plan, float, float]]) -> list[tuple[Plan, float, float]]:
    """Plans that no cheaper or equally expensive plan matches, from cheap to dear."""
    front, best = [], np.inf
    for q in sorted(plans, key=lambda q: (q[1], q[2])):
        if q[2] < best * (1 - 1e-12):
            front.append(q)
            best = q[2]
    return front


def best_plan(plans, budget: float) -> tuple[Plan, float, float] | None:
    """The most precise plan within the budget, or None."""
    ok = [q for q in plans if q[1] <= budget]
    return min(ok, key=lambda q: q[2]) if ok else None


def cheapest_plan(
    plans, s: Situation, se: float | dict[str, float]
) -> tuple[Plan, float, float] | None:
    """The cheapest plan that is precise enough, or None. The question a sponsor asks.

    se: largest allowed relative standard error of a treatment difference, one number for all
    targets or a dictionary {target: limit}. Targets that are not named are free. To find a
    difference of x with 80% power at the 5% level, the standard error may be about x / 2.8.
    """
    names = [t[0] for t in s.targets]
    limits = dict.fromkeys(names, se) if np.isscalar(se) else dict(se)
    unknown = set(limits) - set(names)
    if unknown or not limits:
        raise ValueError(f"targets are {names}, not {sorted(unknown)}")
    for q in sorted(plans, key=lambda q: (q[1], q[2])):
        have = relative_se(q[0], s)
        if all(have[k] <= x for k, x in limits.items()):
            return q
    return None


def brute_force(s: Situation, r: int, area: float, samples: int, hand: int, flights: int) -> Plan:
    """The best schedule by trying all of them. For checks."""
    n = range(len(s.days))
    return min(
        (
            Plan(r, area, samples, h, d)
            for h in combinations(n, hand)
            for d in combinations(n, flights)
        ),
        key=lambda p: criterion(p, s),
    )
