"""Worked examples. `python examples/run.py` rewrites results/ and assets/.

--quick runs small versions and does not touch the stored files.
"""

import sys

import figstyle as fs
import numpy as np

import budgetdoe as B

QUICK = "--quick" in sys.argv
if QUICK:
    fs.save = lambda fig, name: fs.plt.close(fig)
    fs.table = lambda name, rows, digits=5: print(name, rows[0])

THETA = np.array([[100, 0.12, 50], [100, 0.09, 55], [100, 0.15, 45]])
GRID = dict(replicates=(2, 4, 6), areas=(4,), samples=(1,), max_visits=4) if QUICK else dict(
    replicates=range(2, 13), areas=(1, 2, 4, 8, 16), samples=(1, 2, 4), max_visits=8)  # fmt: skip


def row(q, s):
    p, money, v = q
    return dict(cost=round(money), relative_se=100 * v**0.5, replicates=p.replicates, plot_m2=p.area,
                hand_samples=p.samples if p.hand else 0, hand_days=" ".join(str(s.days[d]) for d in p.hand),
                flight_days=" ".join(str(s.days[d]) for d in p.drone))  # fmt: skip


def main():
    s = B.Situation(theta=THETA)
    c = B.candidates(s, **GRID)
    front = B.pareto(c)
    print(len(c), "plans,", len(front), "on the front")
    fs.table(
        "budgets",
        [
            dict(budget=b, **row(B.best_plan(c, b), s))
            for b in ([1000, 2000] if QUICK else [600, 1000, 1500, 2000, 3000, 5000, 8000])
        ],
        3,
    )

    # habits compared with the best plan for the same money
    every = tuple(range(len(s.days)))
    habits = {
        "weekly hand sampling, 4 replicates": B.Plan(4, 8, 1, every, ()),
        "weekly flights, 4 replicates": B.Plan(4, 8, 1, (), every),
        "5 even hand days, 3 replicates of 16 m2": B.Plan(3, 16, 2, (0, 4, 7, 10, 14), ()),
        "5 even hand days, 8 replicates of 2 m2": B.Plan(8, 2, 1, (0, 4, 7, 10, 14), ()),
    }
    rows = []
    for name, p in habits.items():
        b = B.best_plan(c, B.cost(p, s))
        # the small grid of --quick may hold no plan that precise
        cheap = min(
            (q for q in c if q[2] <= B.criterion(p, s)), key=lambda q: q[1], default=(None, 0.0)
        )
        rows.append(dict(habit=name, cost=round(B.cost(p, s)), relative_se=100 * B.criterion(p, s) ** 0.5,
                         best_for_same_cost=100 * b[2] ** 0.5, cost_for_same_precision=round(cheap[1]) or "none"))  # fmt: skip
    fs.table("habits", rows, 3)

    # when does the drone pay?
    rows = []
    for v in (4, 40) if QUICK else (4, 8, 16, 40, 100):
        t = B.Situation(theta=THETA, treatments=v)
        k = B.candidates(t, **GRID)
        hand = [q for q in k if not q[0].drone]
        for per in (100, 250):  # budget for each treatment
            a, b = B.best_plan(hand, per * v), B.best_plan(k, per * v)
            if a and b:
                rows.append(dict(treatments=v, budget=per * v, hand_only=100 * a[2] ** 0.5, drone_allowed=100 * b[2] ** 0.5,
                                 flights=len(b[0].drone), hand_days=len(b[0].hand)))  # fmt: skip
    fs.table("drone", rows, 3)

    # formulas against fitted curves
    rng, rows = np.random.default_rng(1), []
    for money in (1000, 2000) if QUICK else (1000, 1500, 2000, 3000, 5000):
        p = B.best_plan(c, money)[0]
        m = 20 if QUICK else 1000
        means, plots = B.simulate(p, s, rng, m), B.simulate(p, s, rng, m, per_plot=True)
        formula = np.sqrt(B.target_variances(p, s)[0])
        for k, (name, _, _) in enumerate(s.targets):
            rows.append(
                dict(budget=money, target=name, formula=100 * float(formula[k]),
                     fit_to_means=100 * float(means[k]), fit_to_plots=100 * float(plots[k]))
            )  # fmt: skip
    fs.table("simulation", rows, 3)

    fig, ax = fs.plt.subplots(1, 2, figsize=(10.5, 3.9), width_ratios=[1.1, 1])
    for kind, color, label in (
        (lambda p: not p.drone, fs.ORANGE, "hand sampling only"),
        (lambda p: bool(p.drone) and not p.hand, fs.GREEN, "flights only"),
        (lambda p: bool(p.drone) and bool(p.hand), fs.BLUE, "both"),
    ):
        f = B.pareto([q for q in c if kind(q[0])])
        ax[0].plot([q[1] for q in f], [100 * q[2] ** 0.5 for q in f], color=color, label=label)
    for i, (_name, p) in enumerate(habits.items()):
        ax[0].plot(
            B.cost(p, s),
            100 * B.criterion(p, s) ** 0.5,
            "x",
            color=fs.GREY,
            ms=7,
            mew=2,
            label="common habits" if i == 0 else None,
        )
    ax[0].set(
        xlim=(400, 8000),
        ylim=(0, 30),
        xlabel="cost of the trial",
        ylabel="relative standard error (%)",
    )
    ax[0].legend()
    day = np.arange(0, 121)
    for th in THETA:
        ax[1].plot(day, s.curve.f(day, th), color="#c9c9c9", lw=1.5)
    y = -8
    for money in (1000, 2000) if QUICK else (1000, 2000, 3000, 5000):
        p = B.best_plan(c, money)[0]
        for d in s.days:
            ax[1].plot(d, y, "|", color="#d5d5d5", ms=7)
        ax[1].plot([s.days[d] for d in p.hand], [y] * len(p.hand), "o", color=fs.ORANGE, ms=7)
        ax[1].plot(
            [s.days[d] for d in p.drone],
            [y] * len(p.drone),
            "^",
            color=fs.BLUE,
            ms=7,
            mfc="none",
            mew=1.8,
        )
        ax[1].text(121, y, f"{money}: {p.replicates} × {p.area:g} m²", va="center", fontsize=8.5)
        y -= 12
    ax[1].plot([], [], "o", color=fs.ORANGE, label="hand sampling")
    ax[1].plot([], [], "^", color=fs.BLUE, mfc="none", mew=1.8, label="flight")
    ax[1].set(
        xlabel="day",
        ylabel="size",
        xlim=(0, 155),
        ylim=(y + 2, 108),
        yticks=[0, 50, 100],
        xticks=[0, 30, 60, 90, 120],
    )
    ax[1].set_title("Best days for four budgets (budget: replicates × plot size)", fontsize=10)
    ax[1].legend(loc="upper left")
    fs.save(fig, "budget")


if __name__ == "__main__":
    main()
