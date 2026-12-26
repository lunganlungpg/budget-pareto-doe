![budget-pareto-doe](assets/banner.svg)

[![tests](https://github.com/lunganlungpg/budget-pareto-doe/actions/workflows/tests.yml/badge.svg)](https://github.com/lunganlungpg/budget-pareto-doe/actions/workflows/tests.yml)

More replicates or bigger plots? More visits to the field, or a drone? They all cost money, so they have to be chosen together. This package puts prices on all of them, searches the combinations for trials that measure growth curves, and draws the line of best plans: what each extra unit of money buys.

**[Put in your own prices in the browser](https://lunganlungpg.github.io/budget-pareto-doe/)** · [Maths](docs/methods.md)

![Cost against precision, and the best visiting days](assets/budget.svg)

## Quick start

```bash
git clone https://github.com/lunganlungpg/budget-pareto-doe
cd budget-pareto-doe
pip install -e ".[dev]"
pytest
python examples/run.py      # rebuilds results/ and assets/ (some minutes)
```

```python
import budgetdoe as B

s = B.Situation(
    treatments=8,
    theta=[[100, 0.12, 50], [100, 0.09, 55], [100, 0.15, 45]],  # plausible size, rate, midpoint
    costs=B.Costs(plot=12, area=1.5, visit=40, sample=2.5, flight=90, drone_setup=250),
)
plans = B.candidates(s)
front = B.pareto(plans)  # the best plan at every cost
plan, money, value = B.best_plan(plans, budget=2000)
print(plan, money, B.relative_se(plan, s))

# or the other way round: how much money for a standard error of 8% of the final size?
print(B.cheapest_plan(plans, s, {"final size": 0.08}))
```

Other curves are `GOMPERTZ` and `PLATEAU`. `targets` can be any function of the curve, such as `largest_growth` or the day on which 95 % of the final size is reached.

## What came out

All numbers use the example prices in `Costs`, which are invented. **Replace them by your own before you believe any of this.** The error is the standard error of the difference between two varieties, relative to the mean, averaged over final size, rate and midpoint.

| Budget | Error | Replicates × plot | Hand sampling | Flights on day |
| ---: | ---: | --- | --- | --- |
| 600 | 22.6 % | 2 × 2 m² | 2 samples on days 35, 56, 112 | – |
| 1000 | 16.0 % | 2 × 8 m² | 4 samples on days 35, 56, 112 | – |
| 2000 | 11.1 % | 3 × 16 m² | 4 samples on days 28, 35, 56, 112 | – |
| 3000 | 8.9 % | 8 × 8 m² | 2 samples on days 28, 35, 56, 112 | – |
| 5000 | 6.8 % | 12 × 8 m² | 4 samples on days 35, 56 | 70, 98, 105, 112 |
| 8000 | 5.4 % | 12 × 16 m² | 4 samples on days 28, 35, 56, 112 | 63, 70 |

- **Few visits on the right days beat many visits.** Weekly sampling with four replicates costs 2568. The same precision is available for 1848, or a fifth less error for the same money. Days near the start of growth, the midpoint and the end carry the information.
- **Evenly spread days cost the most.** Two plans with five even days could be matched for 984 instead of 1664 and for 1176 instead of 1960.
- **The drone pays with size.** With 4 or 8 varieties no best plan at these budgets uses it. With 40 varieties and a budget of 4000 it cuts the error from 17.6 to 14.4 %, with 100 varieties and 10 000 from 16.7 to 13.7 %.
- **There is a floor.** Differences between plots remain however often you visit. Beyond four to six visits the money belongs in plots.

**Are the formulas right?** 1000 simulated trials for each budget, relative standard error of the growth rate, which is the hardest of the three:

| Budget | Formula | Curves fitted to the variety means | Curves fitted to every plot, then averaged |
| ---: | ---: | ---: | ---: |
| 1000 | 20.9 % | 19.6 % | 25.2 % |
| 2000 | 14.5 % | 14.9 % | 16.0 % |
| 3000 | 11.9 % | 11.7 % | 25.0 % |
| 5000 | 8.7 % | 8.4 % | 11.9 % |

The formula holds when the curves are fitted to the means (within 7 % for all targets and budgets). Fitting a curve to every single plot can double the error of the rate, because four noisy points do not determine a curve. **Analyse the means or use a mixed model.**

```mermaid
flowchart LR
  A[Prices] --> D[Search over replicates, plot size, samples, days, flights]
  B[Plausible growth curves] --> D
  C[Noise of plots, samples and drone] --> D
  D --> E[Line of best plans]
  E -->|budget| F[One plan]
  F --> G[Check by simulated trials]
```

## Limits

- Noise and prices decide the answer. The example values are plausible, not measured. Use a pilot trial or last year's data.
- The model has plots as replicates and no blocks. In a blocked trial read the plot variance as the variance within blocks.
- Costs are linear. A second person or a second day in the field needs its own rule.
- The search is a heuristic for the days and a grid for the rest. In the tests it came within 2 % of full enumeration.

## References

- Atkinson, A. C., Donev, A. N. and Tobias, R. D. (2007). *Optimum Experimental Designs, with SAS*. Oxford University Press.
- Mentré, F., Mallet, A. and Baccar, D. (1997). Optimal design in random-effects regression models. *Biometrika* 84, 429–442.
- Smith, H. F. (1938). An empirical law describing heterogeneity in the yields of agricultural crops. *Journal of Agricultural Science* 28, 1–23. [doi:10.1017/S0021859600050516](https://doi.org/10.1017/s0021859600050516)

MIT licence. To cite, see [CITATION.cff](CITATION.cff).
