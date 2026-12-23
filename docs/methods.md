# Methods

Model (1) is $`y = \mu + \tau + s + \varepsilon`$, and the mixed model (3) is $`y = X\tau + Zu + \varepsilon`$. For a layout $`d`$ and an error covariance $`V`$, the information matrix is $`M(d) = X^\top V^{-1} X`$.

Contents: [common tools](#1-common-tools) · [Objective 1](#2-objective-1-where-to-put-the-treatments) · [Objective 2](#3-objective-2-when-to-observe-or-treat) · [Objective 3](#4-objective-3-how-to-analyse) · [assumptions](#5-assumptions-not-fixed-by-the-document) · [differences](#6-differences-from-the-document) · [references](#references)

```mermaid
flowchart LR
  A[Earlier yield map,<br>EC, elevation] --> B[Objective 1<br>1A 1B 1C 1D<br>layout]
  C[Growth curves of<br>earlier seasons] --> D[Objective 2<br>2A 2B 2C 2D<br>dates]
  B --> E[Trial]
  D --> E
  E --> F[Objective 3<br>3A 3B 3C 3D<br>analysis]
  F -. patterns that persist .-> A
```

## 1. Common tools

### 1.1 Covariance

Plots are numbered row by row. For plots $`i, j`$ at distance $`h_{ij}`$, with row and column lags $`\Delta r`$ and $`\Delta c`$:

| name | correlation | used in |
| --- | --- | --- |
| AR1 × AR1 | $`\rho_r^{\lvert\Delta r\rvert}\,\rho_c^{\lvert\Delta c\rvert}`$ | 1A, 1C, 1D, 3A–3D |
| exponential | $`\exp(-h/\phi)`$ | 1B |
| squared exponential | $`\exp(-h^2/2\ell^2)`$ | covariate surfaces, 3B |

### 1.2 Exact error of a contrast

Let the response be $`y = m + e`$ with trend $`m`$, $`\mathrm{cov}(e) = V`$ and no treatment effects. An estimator $`\hat\delta = Hy`$ of the pairwise contrasts has expected squared error

```math
\mathrm{ESE} = \mathrm{mean}_k \left\{ (Hm)_k^2 + (HVH^\top)_{kk} \right\} .
```

Examples 1A and 1D use this formula, not simulated yields, so the standard errors in their tables describe variation between fields only. For OLS, $`H = C(X^\top X)^{-1}X^\top`$. For GLS under an assumed covariance $`W`$, $`H = C(X^\top W^{-1}X)^{-1}X^\top W^{-1}`$.

### 1.3 Exchange search

All layout searches swap two treatments within a block. Replication and blocking therefore never change.

```text
input : criterion f, block structure, starting RCBD d
repeat
    pick a block and two of its plots at random
    d' <- d with the two treatments swapped
    if f(d') < f(d) then d <- d'
until a number of swaps equal to the number of distinct pairs is rejected in a row
output: d
```

An optimized layout still has to be randomized. `randomize_near_optimal` walks at random through layouts whose criterion is within 1 % of the optimum and then permutes the treatment names.

### 1.4 REML

With $`P = V^{-1} - V^{-1}X(X^\top V^{-1}X)^{-1}X^\top V^{-1}`$, the restricted log-likelihood is

```math
\ell_R(\theta) = -\tfrac12\left\{(n-p)\log 2\pi + \log|V| + \log|X^\top V^{-1}X| + y^\top P y\right\}.
```

It is evaluated through Cholesky factors and maximised by L-BFGS-B, with variances on the log scale and correlations on the $`\mathrm{atanh}`$ scale. Whether the optimiser converged is recorded for every fit. Reported intervals are Wald intervals from $`(X^\top \hat V^{-1}X)^{-1}`$.

### 1.5 Growth curve

Canopy cover follows $`f(t) = A / \{1 + e^{-k(t - t_0)}\}`$, where $`t_0`$ is the time to half of the final cover. With $`p = f/A`$ and $`q = p(1-p)`$, the derivatives are

```math
\frac{\partial f}{\partial A} = p,\qquad \frac{\partial f}{\partial k} = A(t-t_0)q,\qquad \frac{\partial f}{\partial t_0} = -Akq .
```

A flight on day $`t`$ over $`n`$ plots with noise SD $`\sigma`$ adds the information $`n\,\nabla f\,\nabla f^\top/\sigma^2`$. Curves are fitted by a grid search over $`(k, t_0)`$, with the best $`A`$ solved exactly at each node, followed by damped Gauss–Newton steps. No starting values are needed.

## 2. Objective 1: where to put the treatments

### 1A. Balance on a predicted fertility map

1. Fit a Gaussian process to last season's yield, with row, column, EC and elevation as inputs, one length scale for each and white noise. Its posterior mean is $`\hat m`$ and its posterior covariance is $`K`$.
2. Set $`V_{GP} = K + 0.3\,\{\mathrm{AR1}\times\mathrm{AR1}\}`$.
3. Choose the criterion that suits the planned analysis:
   - for GLS, the mean variance of a pairwise contrast,

```math
A(d) = \mathrm{mean}_{a\lt b}\ \mathrm{var}(\hat\tau_a - \hat\tau_b);
```

   - for RCBD ANOVA, the imbalance of the block-centred map $`\tilde m`$,

```math
I(d) = \sum_{t}\Big(\sum_{i:\,d(i) = t}\tilde m_i\Big)^2 .
```

4. Search by exchange, then randomize as in 1.3.

$`I(d)`$ is, up to a constant, the squared bias that $`\hat m`$ would cause in the ANOVA contrasts. Balancing removes that bias before the trial, where a spatial model would have to remove it afterwards.

### 1B. Keep every test at its size

Let $`g_a`$ hold $`1/r`$ on the plots of treatment $`a`$. The true variance of an OLS contrast is $`v_{ab} = (g_a - g_b)^\top V (g_a - g_b)`$, while ANOVA assumes $`2E(\mathrm{MSE})/r`$ for all of them, with $`E(\mathrm{MSE}) = \mathrm{tr}\{(I-P_X)V\}/\nu`$. With $`q_{ab}`$ the ratio of the two, a nominal 5 % test has the approximate size

```math
\alpha_{ab} = 2\Pr\left(T_\nu > t_{0.975,\nu}/\sqrt{q_{ab}}\right).
```

The minimax layout minimises $`\left(\mathrm{mean}\, q_{ab}^{20}\right)^{1/20}`$, a smooth stand-in for the largest ratio. The approximation treats the MSE as a scaled $`\chi^2_\nu`$; the table sets it beside simulated sizes.

### 1C. Rates for each zone's economic optimum

Zones come from k-means on EC and elevation. In zone $`z`$ the yield is $`\beta_{0z} + \beta_{1z}N + \beta_{2z}N^2`$ and, with price ratio $`r`$,

```math
\mathrm{EONR}_z = \frac{r - \beta_{1z}}{2\beta_{2z}} .
```

The delta method gives $`\mathrm{var}(\widehat{\mathrm{EONR}}_z) \approx g_z^\top K_z g_z`$, with $`g_z`$ the gradient and $`K_z`$ the GLS covariance of the zone's coefficients. $`K_z`$ does not depend on the response, so the prior average is

```math
\Phi(d) = \tfrac13\sum_z \mathrm{tr}(W_z K_z),\qquad W_z = E(g_z g_z^\top),
```

and the prior has to be sampled only once. The search first swaps rates between plots. It then also changes single rates, with and without the rule that every zone keeps at least four rates on at least four plots each.

### 1D. Learn what returns next season

A single field seen in a single season cannot show which part of its yield map will return. A library of other fields seen in two seasons can.

```text
training: for every library field
              x <- 11 features of each plot from season 1 and the covariates
              z <- yield of the plot in season 2
          fit gradient boosting z ~ x over all plots of all fields
use     : score <- model(features of the new field)
          balance the RCBD on the score (Example 1A, step 4)
```

The features are the plot's yield, its 3 × 3 and 5 × 5 means, its row and column means, the part explained by a quadratic in EC and elevation, the remainder with its own 3 × 3 and 5 × 5 means, EC, and elevation.

## 3. Objective 2: when to observe or treat

### 2A. One schedule for all genotypes

For a schedule $`\xi`$ and a prior draw $`\theta`$ with prior precision $`\Lambda`$,

```math
\Psi(\xi) = E_\theta\left[\left\{\Lambda + \sum_{t\in\xi} I_\theta(t)\right\}^{-1}\right]_{t_0 t_0}
```

averaged over the six genotypes. All 12 323 admissible schedules are scored.

The prior precision matters. Without it, a few draws with a nearly singular information matrix dominate the average, and the winning schedule changes with the random sample. Table 2A shows how often each version selects each schedule over 20 independent samples.

### 2B. Decide one visit at a time

```text
particles theta_1..theta_20000 from the prior, equal weights
for visit = 1..4
    draw 150 particles by weight
    choose the set of remaining dates with the largest mean log|prior precision + information|
    observe on the first of these dates only
    multiply each weight by the likelihood of the observation
estimate t0 by the weighted mean
```

All policies, static ones included, are scored with the same posterior mean.

### 2C. Timing as a quantitative factor

With $`z = (t-40)/10`$ and yield $`\beta_0 + \beta_1 z + \beta_2 z^2`$, the best time is $`t^* = 40 - 10\beta_1/(2\beta_2)`$. As in 1C, the design minimises $`\sigma^2\mathrm{tr}\{W(F^\top F)^{-1}\}`$ with $`W = E(gg^\top)`$, by moving one plot at a time from 20 random starts.

### 2D. Imitate a scheduler that knows the truth

In a simulated season the true curves are known, so the best next date can be computed. A model is trained to predict it from what is visible in the field.

```mermaid
flowchart LR
  S[Simulate seasons] --> P[Fly with the<br>current policy]
  P --> L[Label each state with the<br>clairvoyant's next date]
  L --> T[Add to the training set,<br>refit gradient boosting]
  T -->|3 rounds| P
  T --> R[Rule: flights left, last dates<br>and canopy cover to next date]
```

Collecting states under the policy's own choices (Ross et al., 2011) matters because an early mistake leads to states that the clairvoyant would never visit. The plug-in benchmark refits every curve with the same season prior after each flight and re-optimises the remaining dates.

## 4. Objective 3: how to analyse

### 3A. Four error models

| model | covariance of plots × dates | parameters |
| --- | --- | ---: |
| M1 | independent, one variance per date | 4 |
| M2 | plot effect + error | 2 |
| M3 | $`\mathrm{AR1}(t)\otimes\mathrm{AR1}(r)\otimes\mathrm{AR1}(c)`$ with date variances + nugget | 8 |
| M4 | persistent field + date-specific fields + plot AR1$`(t)`$ + nugget | 12 |

Data are generated under M4 with date-specific variances rising from 0.05 to 0.9, so that no separable model is correct.

### 3B. Layout and analysis both wrong

A layout optimised under AR1 × AR1 is compared with random layouts *on the same simulated errors*, for three kinds of field and three analyses. The P-spline is a tensor product of cubic B-splines with second-order penalties. Rotated to the eigenvectors of the penalties, its random part has variances $`\{d_r/\sigma_r^2 + d_c/\sigma_c^2\}^{-1}`$, with separate row and column smoothing. The unpenalised terms $`r`$, $`c`$ and $`rc`$ are fixed effects.

### 3C. Two stages

Stage 1 fits a curve to every plot and keeps $`\hat t_0`$ with its variance $`v_i`$ from the Jacobian, using a residual variance pooled over plots. Stage 2 fits $`\hat t_0 = X\beta + e`$ with $`V = \sigma_s^2\{\mathrm{AR1}\times\mathrm{AR1}\} + \sigma_e^2 I`$, or the same plus $`\mathrm{diag}(v_i)`$.

### 3D. Train the analysis on simulations of the trial

The layout is known before the trial and the error structure is not. Trials on that layout are simulated from three structures with wide parameter ranges. M2, M3 and M4 are fitted to each, and 19 diagnostics are kept. Three rules are learned on the training trials: a critical value for 95 % intervals (one constant, or a quantile regression on the diagnostics rescaled on held-out trials), the model to report, and the name of the error structure.

## 5. Assumptions not fixed by the pilot study

| example | choice made here |
| --- | --- |
| 1A, 1D | covariate surfaces with length scale 3; AR1 × AR1 with $`\rho_r = 0.5`$, $`\rho_c = 0.6`$ |
| 1A | trend $`0.9\sin(\mathrm{EC}) + 0.7\,\mathrm{elev}^2 - 0.5\,\mathrm{EC}\cdot\mathrm{elev}`$ minus a patch, scaled to variance 1 |
| 1D | sensitivity run: 60 % of the persistent variance from a smooth surface unrelated to EC and elevation |
| 1C | $`\beta_2 = -(1.0, 1.5, 0.9)\times10^{-4}`$; prior CV 10 % for $`\beta_1`$ and 15 % for $`\beta_2`$; fields redrawn until each zone has at least 40 plots |
| 2A, 2B, 2D | $`k`$ log-normal with median 0.08 and log-SD 0.3 |
| 2C | curvature truncated at $`-0.05`$, so that an optimum exists |
| 2D | all policies start on day 35; first-round schedules are moved by up to 10 days |
| 1A | the AR1 × AR1 GLS uses the plot-error covariance only and does not model the trend |
| 3A | persistent field $`\rho = (0.5, 0.6)`$, variance 0.5; date fields $`\rho = (0.4, 0.5)`$; plot AR1 variance 0.3, $`\rho_t = 0.5`$; nugget 0.2 |
| 3B | smooth and patchy fields are squared exponential with length scales 4 and 1.2 |
| 3D | parameter ranges as in `draw_covariance`; the variances of the date-specific field are sorted, so it grows over the season |
| 3C | delay SD 3 days with $`\rho = (0.5, 0.6)`$; plot noise SD 1 day; $`\log k`$ varies between genotypes with SD 0.2 |

## 6. Differences from the pilot study

- 1A uses 30 fields (pilot: 10) and 1D uses 100 test fields per scenario (pilot: 30), because the variation between fields is what limits these comparisons.
- 2A and 2C simulate more seasons and trials (2 000 and 20 000), 2B more plots (2 000), 3C more trials (600).
- 1C adds a design with at least four rates per zone, which the pilot recommended without testing it.
- 1D adds a paired comparison with the baseline that needs no library, and the sensitivity run.
- 3B reports a standard error for every gain.

Where the pilot leaves a parameter open, levels can differ although the ranking of the methods agrees. The largest gaps are in 1C (response curves, zones and prior), the final-date errors of 3A (covariance parameters), the AR1 × AR1 GLS column of 1A, and the structure-naming rates of 3D (parameter ranges). Three statements of the pilot are not reproduced:

- 2D: the imitation policy is slightly less efficient than the plug-in design (difference −0.011, SE 0.002), not equal to it.
- 3C: adding the stage-1 variances raises coverage to 0.92, not to 0.94, and it lowers the error under both flight schedules, not only under the optimized one.
- 3A: the separable model has a slightly lower error than the true non-separable one, not the same error.

## References

- Brien, C., Jewell, N., Watts-Williams, S. J., Garnett, T. and Berger, B. (2020). Smoothing and extraction of traits in the growth analysis of noninvasive phenotypic data. *Plant Methods*, 16, 36.
- Chaloner, K. (1989). Optimal Bayesian experimental design for estimation of the turning point of a quadratic regression. *Communications in Statistics – Theory and Methods*, 18, 1385–1400.
- Choudhury, S., Kapoor, A., Ranade, G., Scherer, S. and Dey, D. (2017). Adaptive information gathering via imitation learning. *Robotics: Science and Systems XIII*.
- Dalmasso, N., Masserano, L., Zhao, D., Izbicki, R. and Lee, A. B. (2024). Likelihood-free frequentist inference. *Electronic Journal of Statistics*, 18(2), 5045–5090.
- De Faveri, J., Verbyla, A. P. and Culvenor, R. A. (2023). Modelling spatial and temporal correlation in multi-assessment perennial crop variety selection trials using a multivariate autoregressive model. *Crop & Pasture Science*, 74(12), 1142–1155.
- Dette, H. and Pepelyshev, A. (2005). Efficient experimental designs for sigmoidal growth models. Technical Report 2005,13, SFB 475, Universität Dortmund.
- Gilmour, A. R., Cullis, B. R. and Verbyla, A. P. (1997). Accounting for natural and extraneous variation in the analysis of field experiments. *JABES*, 2, 269–293.
- Harville, D. A. (1974). Nearly optimal allocation of experimental units using observed covariate values. *Technometrics*, 16, 589–599.
- Maestrini, B. and Basso, B. (2018). Predicting spatial patterns of within-field crop yield variability. *Field Crops Research*, 219, 106–112.
- Poursina, D., Brorsen, B. W. and Lambert, D. M. (2024). Optimal treatment placement for on-farm experiments. *Precision Agriculture*, 25, 1067–1085.
- Pudlo, P., Marin, J.-M., Estoup, A., Cornuet, J.-M., Gautier, M. and Robert, C. P. (2016). Reliable ABC model choice via random forests. *Bioinformatics*, 32(6), 859–866.
- Rodríguez-Álvarez, M. X., Boer, M. P., van Eeuwijk, F. A. and Eilers, P. H. C. (2018). Correcting for spatial heterogeneity in plant breeding experiments with P-splines. *Spatial Statistics*, 23, 52–71.
- Romano, Y., Patterson, E. and Candès, E. J. (2019). Conformalized quantile regression. *NeurIPS*, 32, 3543–3553.
- Ross, S., Gordon, G. and Bagnell, D. (2011). A reduction of imitation learning and structured prediction to no-regret online learning. *AISTATS*, PMLR 15, 627–635.
- Roth, L., Rodríguez-Álvarez, M. X., van Eeuwijk, F., Piepho, H.-P. and Hund, A. (2021). Phenomics data processing. *Field Crops Research*, 274, 108314.
- Treloar, N. J., Braniff, N., Ingalls, B. and Barnes, C. P. (2022). Deep reinforcement learning for optimal experimental design in biology. *PLOS Computational Biology*, 18(11), e1010695.
- van Es, H. M. and van Es, C. L. (1993). Spatial nature of randomization and its effect on the outcome of field experiments. *Agronomy Journal*, 85, 420–428.
- van Es, H. M., Gomes, C. P., Sellmann, M. and van Es, C. L. (2007). Spatially-balanced complete block designs for field experiments. *Geoderma*, 140, 346–352.
- Williams, E. R. and Piepho, H. P. (2013). A comparison of spatial designs for field variety trials. *Australian & New Zealand Journal of Statistics*, 55, 253–258.
