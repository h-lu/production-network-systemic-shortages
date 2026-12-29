# The timing and extent of systemic shortages in production networks with inventories

**Haibo Lu · Shanghai Institute of Technology**

[Read the preprint (57 pages)](Shortages.pdf) · [LaTeX source](paper/main.tex) · [Source and reproduction archive](artifacts/Shortages-source.zip) · [License](LICENSE.md)

## Problem and contributions

This study revisits the random production-network model with complementary inputs, perishable inventories and proportional rationing of Martin, Moran, Panja and Bouchaud ([arXiv:2601.20450v2](https://arxiv.org/abs/2601.20450v2)). The cited work asks (Appendix B) whether a positive critical shock amplitude separates production persistence from systemic collapse as the number of firms grows.

The present result is that the crisis definition matters fundamentally:

- For fixed positive lognormal volatility, fixed degree $K\ge2$, and the specified slack sustainable equilibrium, the first and permanent passage of the $m$-th largest output or household delivery below a small fixed threshold occurs on order $\sqrt{\log(N/m)}$ with high probability for $1\le m=o(N)$.
- Taking $N\to\infty$ before long time, the probability of simultaneous permanent collapse (the largest output crosses and stays below the cutoff) tends to zero, whereas the probability of sustained loss of **average household service** tends to one. These two events have different mathematical boundaries, not a contradiction.
- For a particular reference calibration, the finite-horizon maximum-output crash probability has multiple midpoint volatility scales; at polynomial horizons the midpoint order is $1/\sqrt{\log N}$.
- At the stated long horizons and midpoint definitions, household-delivery variance is of order $N^2$ over graphs and shocks. Higher inventory targets can trade current service against next-period output.

## Scope and implications

The theorem concerns an explicitly specified model: a uniform labelled simple directed regular graph drawn once per history, fixed degree, independent firm-date lognormal shocks and opening slack equilibrium, essential complementary inputs, proportional rationing, fixed inventory retention and demand updating. It is not an empirical estimate for a particular country's economy and does not establish the same criterion for endogenous prices, credit, arbitrary growing degree or all inventory policies.

The paper isolates an economic distinction between the last surviving producer and losses experienced by a typical household. The supplied numerical simulation panel is synthetic, generated from the stated model and seeds. It supports diagnostics, not an extrapolation used as a proof of the infinite-population theorems.

## Reproduction

```sh
python3 -m pip install -r requirements.txt
sha256sum -c SHA256SUMS
bash build.sh
python3 -B code/check_math.py
python3 -B code/check_reported.py
python3 -B code/exact_bounds.py
```

The retained `data/` includes simulation inputs, numeric panel and policy/contrast outputs. Original generation and simulation programs are in `code/`; re-running full simulation is considerably more expensive than checking saved numerical outputs. The paper includes the sampling design and proof assumptions. This is a research preprint, not a Lean-formalized or external peer-reviewed result.

## Citation

Haibo Lu, *The timing and extent of systemic shortages in production networks with inventories*, preprint, December 2026. Shanghai Institute of Technology. See the [license](LICENSE.md) and the AI-use statement in the [manuscript](Shortages.pdf).
