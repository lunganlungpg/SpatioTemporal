# Spatio-temporal design of agricultural field experiments

[![tests](https://github.com/lunganlungpg/SpatioTemporal/actions/workflows/tests.yml/badge.svg)](https://github.com/lunganlungpg/SpatioTemporal/actions/workflows/tests.yml)

A field trial involves three decisions: which plot gets which treatment, on which dates the crop is measured, and which model is fitted at the end. This repository studies the three together through twelve simulation examples.

![Soil covariates, last season's yield, the Gaussian-process map and the true trend of one simulated field](figures/fig1a_field.svg)

*One simulated field from Example 1A. The map in (d) is learned from (a), (b) and (c). Balancing the varieties on it, before sowing, nearly halves the error of a variety comparison under ordinary ANOVA.*

- [Methods](docs/methods.md): model, criterion, algorithm and assumptions of every example
- [Result tables and figures](docs/results.md)
- [Interactive page](https://lunganlungpg.github.io/SpatioTemporal/): balance a layout, see how spatial correlation distorts a t-test, choose flight dates

## Main results

All results come from simulated data. "Error" is mean squared error unless stated otherwise.

**Objective 1: allocation in space**

| | Question | Result |
| --- | --- | --- |
| 1A | Does balancing on a Gaussian-process fertility map help? | Error under ANOVA falls by 45 % against random RCBDs (relative efficiency 1.81). It does not help if the analysis already uses the map. |
| 1B | Do t-tests keep their 5 % level under spatial correlation? | In a random RCBD the worst comparison is tested at 8.8 % on average; in the minimax layout at 4.3 %. |
| 1C | Where should N rates go to find each zone's economic optimum? | Variance of the optimum falls by 47 % with better placement and by 56 % when the rates are chosen too. Keeping four rates per zone costs about 1 %. |
| 1D | Can other fields teach which part of a yield map returns? | Error is 6 % (calm seasons) and 9 % (rough seasons) below the map of 1A. The gain over a simple smoother disappears when fertility is not tied to EC and elevation. |

**Objective 2: allocation in time**

| | Question | Result |
| --- | --- | --- |
| 2A | Which five flight dates suit six genotypes at once? | Days 40, 60, 70, 90 and 140: 56 % lower error of t₀ contrasts than flights every 20 days. |
| 2B | Is it worth adapting the dates during the season? | Little on typical plots. On unusually early or late plots the RMSE is 10 % below the best fixed schedule. |
| 2C | How should plots be spread over top-dressing dates? | 34 % lower variance of the best date than five equal timings, with four timings kept. |
| 2D | Can a rule imitate a scheduler that knows the true curves? | Efficiency 0.86, against 0.81 for fixed dates and 0.87 for refitting the curves after each flight. |

**Objective 3: analysis**

| | Question | Result |
| --- | --- | --- |
| 3A | What if the space–time covariance is not separable? | A separable model estimates as well as the true one. Analysing each date separately gives 95 % intervals that cover 81 %. |
| 3B | Does an optimized layout survive a wrong model? | Yes: a gain of 4–10 % in all nine combinations of field and analysis. |
| 3C | What matters more for growth traits, dates or model? | The dates. Optimized flights and a weighted spatial analysis lower the error by 27 %. |
| 3D | Can simulations of the planned trial improve its analysis? | One simulated critical value (2.13) lifts coverage from 0.93 to 0.95. A classifier names the error structure in 90 % of trials (AIC: 66 %). Learned model choice does not beat AIC. |

![Gain of the optimized layout for three true fields and three analyses](figures/fig3b_results.svg)

*Example 3B. (a) The choice of analysis changes the error more than the layout does. (b) The gain of the optimized layout stays above 1 even where both the field and the fitted model differ from the design assumption.*

## Installation

Python 3.11 or later.

```bash
git clone https://github.com/lunganlungpg/SpatioTemporal.git
cd SpatioTemporal
pip install -e ".[figures]"
```

`requirements.txt` lists the exact versions behind the stored results.

## Usage

```bash
spatiotemporal list                       # the twelve examples
spatiotemporal run 1a 2a --quick          # small sizes, a few seconds each
spatiotemporal run all --out results      # full sizes, about 35 minutes on two cores
```

Set `SPATIOTEMPORAL_WORKERS=2` to run the trials of Objective 3 in parallel. Results do not depend on the number of workers.

The building blocks can be used on their own, for example to balance a trial on any plot score:

```python
import numpy as np
from spatiotemporal.layout import balance_on_score, imbalance, random_rcbd, relabel

rng = np.random.default_rng(13173)
block = np.repeat(np.arange(4), 30)         # 4 blocks of 30 plots
score = rng.normal(size=120)                # replace by a yield or fertility map

layout = relabel(rng, balance_on_score(rng, score, 30, block, 4), 30)
print(imbalance(score, random_rcbd(rng, 30, block, 4), block, 30))   # random layout
print(imbalance(score, layout, block, 30))                           # balanced layout
```

## Repository structure

```text
src/spatiotemporal/
    covariance.py   AR1 x AR1, exponential and squared-exponential fields
    layout.py       RCBDs, contrasts, exact errors, exchange searches
    reml.py         restricted maximum likelihood for any covariance function
    growth.py       logistic curve, Fisher information, curve fitting
    examples/       ex1a.py ... ex3d.py, one module per example
scripts/            comparison with the pilot study, figures, docs
results/            tables (CSV) and arrays (NPZ) of the full runs
figures/            SVG and 300 dpi PNG
docs/               methods, results, interactive page
tests/              mathematical properties and smoke runs
```

## Reproducing the results

```bash
pip install -r requirements.txt && pip install -e ".[dev]"
spatiotemporal run all --out results
python scripts/compare_with_pilot.py
python scripts/make_figures.py
python scripts/build_docs.py
pytest
```

The master seed is 13173. The tests check, among other things, that the exact error formula agrees with simulation, that REML reduces to the ANOVA mean square for independent errors, that every search preserves the blocking, and that the 12 323 admissible schedules of Example 2A yield the optimum of the pilot study.

### Agreement with the pilot study

The examples were first run in a small unpublished pilot study. This code was written separately, and 206 quantities can be compared: 66 % agree within 5 % and 79 % within 10 %. Larger gaps occur where the pilot leaves parameters open, mostly in 1C and 3A. They are listed, with three statements that are not reproduced, in [methods.md](docs/methods.md#6-differences-from-the-pilot-study).

![Values from the pilot study against values from this repository](figures/fig0_comparison.svg)

## Limitations

- No real field or UAV data are used. The gains hold under the stated models and have to be confirmed on uniformity-trial or archived trial data.
- Examples 1B, 3A, 3B and 3D contain error only. They measure precision and test size, not power.
- The covariance in 1B, the priors in 2A–2D and the field library in 1D are assumed, not estimated.
- REML intervals are Wald intervals. Kenward–Roger or Satterthwaite corrections are not implemented.

## Citation and licence

Please cite the repository using [`CITATION.cff`](CITATION.cff) (GitHub: *Cite this repository*). The code is released under the [MIT licence](LICENSE).
