import numpy as np
import pytest

import budgetdoe as B

THETA = np.array([[100, 0.12, 50], [100, 0.09, 55], [100, 0.15, 45]])


@pytest.fixture
def s():
    return B.Situation(theta=THETA, days=tuple(range(14, 113, 14)))


@pytest.mark.parametrize("curve", [B.LOGISTIC, B.GOMPERTZ])
def test_curves(curve):
    p = np.array([100, 0.1, 50.0])
    t = np.linspace(0, 200, 50)
    y = curve.f(t, p)
    assert np.all(np.diff(y) > 0) and y[-1] == pytest.approx(100, rel=1e-3)
    J = curve.jacobian(t, p)
    assert np.allclose(J[:, 0], y / 100, atol=1e-6)


def test_derived_targets():
    p = [100, 0.12, 50]
    t = B.time_to_share(p, 0.95)
    assert B.LOGISTIC.f(t, p) == pytest.approx(95)
    slope = (B.LOGISTIC.f(50.001, p) - B.LOGISTIC.f(49.999, p)) / 0.002
    assert B.largest_growth(p) == pytest.approx(slope, rel=1e-4)


def test_plateau_curve():
    p = [80, 2.0, 40]
    assert B.PLATEAU.f(np.array([90.0]), p)[0] == pytest.approx(80, abs=0.01)
    assert np.diff(B.PLATEAU.f(np.array([10.0, 11.0]), p))[0] == pytest.approx(2, abs=0.01)


def test_cost_by_hand(s):
    p = B.Plan(replicates=3, area=4, samples=2, hand=(1, 3), drone=(5,))
    plots = 24
    expected = plots * (12 + 1.5 * 4) + 2 * (40 + plots * 2 * 2.5) + 250 + 90 + plots * 0.2
    assert B.cost(p, s) == pytest.approx(expected)


def test_variance_matches_linear_model(s):
    """Generalised least squares on the treatment mean, written out."""
    p = B.Plan(4, 4, 2, (1, 3, 5), (3, 6))
    th = THETA[0]
    days = np.array([s.days[i] for i in (1, 3, 5, 3, 6)], float)
    J = B.LOGISTIC.jacobian(days, th)
    V = np.diag([81 / 2 / 4] * 3 + [49 / 4 + 9] * 2)
    O = np.diag((np.array(s.between_cv) * th) ** 2) / 2 / 4  # area 4, Smith 0.5: factor 1/2
    S = np.linalg.inv(J.T @ np.linalg.inv(J @ O @ J.T + V) @ J)
    assert B.target_variances(p, s)[0] == pytest.approx(2 * np.diag(S) / th**2, rel=1e-5)


def test_too_few_days_are_refused(s):
    assert B.criterion(B.Plan(4, 4, 1, (2, 5), ()), s) == np.inf


def test_replicates_do_not_remove_the_drone_bias(s):
    many = B.relative_se(B.Plan(10**6, 4, 1, (), (2, 3, 4, 7)), s)
    assert min(many.values()) > 0.01
    hand = B.relative_se(B.Plan(10**6, 4, 1, (2, 3, 4, 7), ()), s)
    assert max(hand.values()) < 0.001


def test_schedules_are_close_to_the_best(s):
    path = {(len(p.hand), len(p.drone)): p for p in B.schedule_path(s, 4, 4.0, 1, 5)}
    for hand, flights in ((3, 0), (2, 1), (0, 4), (3, 2)):
        best = B.brute_force(s, 4, 4.0, 1, hand, flights)
        assert B.criterion(path[hand, flights], s) <= 1.02 * B.criterion(best, s)


def test_front_and_budget(s):
    c = B.candidates(s, replicates=(2, 4, 6), areas=(4,), samples=(1, 2), max_visits=5)
    front = B.pareto(c)
    k, v = np.array([q[1] for q in front]), np.array([q[2] for q in front])
    assert np.all(np.diff(k) > 0) and np.all(np.diff(v) < 0)
    b = B.best_plan(c, 1500)
    assert b[1] <= 1500 and b[2] == min(q[2] for q in c if q[1] <= 1500)
    assert B.best_plan(c, 10) is None
    for p, money, value in c[::50]:
        assert B.cost(p, s) == money and B.criterion(p, s) == pytest.approx(value)


def test_simulation_agrees_when_data_are_good():
    s = B.Situation(
        theta=THETA[:1], hand_sd=3.0, drone_sd=3.0, drone_bias=1.0, between_cv=(0.1, 0.1, 0.05)
    )
    p = B.Plan(4, 4, 2, (2, 5, 8, 14), (4, 6))
    se = B.simulate(p, s, np.random.default_rng(1), 400)
    assert se == pytest.approx(np.sqrt(B.target_variances(p, s)[0]), rel=0.15)


def test_weights_and_bad_input():
    s = B.Situation(
        theta=THETA, targets=(("growth", B.largest_growth, 1.0), ("ripe", B.time_to_share, 3.0))
    )
    assert set(B.relative_se(B.Plan(4, 4, 1, (2, 5, 7, 14), ()), s)) == {"growth", "ripe"}
    assert s.w.tolist() == [0.25, 0.75]
    with pytest.raises(ValueError):
        B.Situation(between_cv=(0.1, 0.1))


def test_cheapest_plan_for_a_wanted_precision(s):
    plans = B.candidates(s, range(2, 7), (2, 8), (1, 2), 4)
    name = s.targets[0][0]
    for limit in ({name: 0.15}, {name: 0.2, s.targets[2][0]: 0.05}, 0.3):
        q = B.cheapest_plan(plans, s, limit)
        want = limit if isinstance(limit, dict) else dict.fromkeys([t[0] for t in s.targets], limit)
        good = [p for p in plans if all(B.relative_se(p[0], s)[k] <= x for k, x in want.items())]
        assert q[1] == min(p[1] for p in good)
        assert B.best_plan(plans, q[1])[2] <= q[2]
    costs = [B.cheapest_plan(plans, s, {name: x})[1] for x in (0.12, 0.15, 0.2, 0.3)]
    assert costs == sorted(costs, reverse=True) and costs[0] > costs[-1]
    assert B.cheapest_plan(plans, s, 1e-6) is None
    with pytest.raises(ValueError, match="yield"):
        B.cheapest_plan(plans, s, {"yield": 0.1})
