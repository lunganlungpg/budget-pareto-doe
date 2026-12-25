# Methods

## Growth and noise

Variety $j$ has the mean curve $f(t, \theta_j)$. The default is the logistic curve $f = A/(1 + e^{-k(t-m)})$ with final size $A$, rate $k$ and midpoint $m$. Gompertz and line-plateau curves are included.

| Source of variation | Model |
| --- | --- |
| plots differ | the parameters of a plot of area $x$ vary around $\theta_j$ with coefficients of variation $\omega\thinspace x^{-b/2}$ (Fairfield Smith's law with exponent $b$; default 0.5) |
| hand sample | independent error with SD $\sigma_h$; $m$ samples per plot and day are averaged |
| drone value | independent error per plot and flight with SD $\sigma_d$ |
| drone bias | an error with SD $c$ that all plots of a variety share in one flight, because varieties look different at the same size |

The last line matters. More replicates average out everything except the drone bias. Only more flights or hand samples reduce it.

## Variance of a comparison

Let $J$ hold the derivatives of $f$ on the visit days. For the mean of $r$ plots one visit has the precision

$$p_{\text{hand}} = \frac{r\thinspace m}{\sigma_h^2}, \qquad p_{\text{drone}} = \frac{1}{\sigma_d^2/r + c^2} .$$

With $P$ the diagonal matrix of these precisions, linearising the curve around $\theta$ gives

$$\operatorname{var}(\hat\theta_j) = \frac{\Omega(x)}{r} + \left(J^\top P J\right)^{-1}, \qquad \operatorname{var}(\hat\theta_j - \hat\theta_{j'}) = 2\operatorname{var}(\hat\theta_j).$$

For a quantity $g(\theta)$, such as the largest growth rate $Ak/4$ or the day on which 95 % of the final size is reached, the delta method uses the gradient of $g$.

**Criterion.** The squared relative standard errors $\operatorname{var}(\hat g_j - \hat g_{j'})/g^2$ are averaged over the targets (with weights) and over several plausible parameter sets. The second average protects the plan against a wrong guess of the curve. Tables show the square root.

**Reading the formula.** The first term is a floor: with $r$ and $x$ fixed, no number of visits gets below $\Omega/r$. The second term is a floor for replicates: with too few days the curve is not identified, however many plots there are.

## Cost

$$\underbrace{rv\thinspace (c_p + c_a x)}_{\text{plots}} + \underbrace{n_h\thinspace (c_v + rv\thinspace m\thinspace c_s)}_{\text{hand sampling}} + \underbrace{[n_d > 0]\thinspace c_0 + n_d\thinspace (c_f + rv\thinspace c_q)}_{\text{drone}}$$

with $v$ varieties, $n_h$ hand days and $n_d$ flights. A flight costs almost the same for 20 and for 2000 plots. This is why the drone wins in large trials.

## Search

1. For every combination of replicates, plot area, samples, number of hand days and number of flights, the days are improved by exchange: one day at a time moves to the best free day. There are four starts, one evenly spread and three random.
2. All plans are scored and sorted by cost. The Pareto front keeps those that are more precise than every cheaper plan.

In the tests the exchange is within 2 % of the full enumeration of all schedules for four combinations.

## How good is the linearisation?

`simulate` draws plots with their own curves and compares two varieties. By default it averages the plots of a variety and fits one curve to the means by weighted nonlinear least squares. With `per_plot=True` it fits every plot and averages the fits.

- Fitted to the means, the simulated standard errors are within 7 % of the formula for all three parameters and five budgets (`results/simulation.csv`). With precise data the tests require 15 %.
- Fitted to every plot, final size and midpoint are still close, but the rate can be twice as uncertain, because three to six noisy points hardly determine a curve. The formula does not describe that analysis.

A mixed model for all plots at once also uses the data fully. The formula describes that case as well.

## Checks

- The variance equals the generalised least squares result written out with $V = J\Omega J^\top/r + P^{-1}$.
- With a million replicates hand sampling becomes exact, while the drone keeps an error from its bias.
- Two days cannot identify a three-parameter curve and are refused.
- The front is strictly decreasing, and costs are checked by hand.
