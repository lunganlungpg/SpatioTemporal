"""Example 3A. Separable and non-separable covariance for repeated measurements.

Twelve genotypes, four 3 x 4 blocks on 6 x 8 plots, four dates. The true errors
are non-separable. Four covariance models are fitted by REML and compared by
AIC, by the error of genotype contrasts and by the coverage of 95 % intervals.
Observations are ordered date by date, plots within date.
"""

from functools import partial

import numpy as np
import pandas as pd
from scipy import stats

from .. import SEED
from .. import covariance as cov
from .. import layout as lay
from ..output import Result
from ..parallel import replicate
from ..reml import contrast_summary, fit_reml

ROWS, COLS, N_GEN, N_BLOCKS, N_DATES = 6, 8, 12, 4, 4
N_PLOTS = ROWS * COLS
N = N_PLOTS * N_DATES
_r, _c = cov.plot_coordinates(ROWS, COLS)
BLOCK = 2 * (_r // 3) + _c // 4
DF_RCBD = (N_BLOCKS - 1) * (N_GEN - 1)
N_PAIRS = N_GEN * (N_GEN - 1) // 2
QUICK = {"n_trials": 6}

TRUE_M4 = [0.5, 0.6, 0.5,  # persistent field: rho_r, rho_c, variance
           0.4, 0.5, *np.linspace(0.05, 0.9, N_DATES),  # date-specific fields
           0.5, 0.3, 0.2]  # plot AR1: rho_t, variance; nugget


def design(treat):
    """Mean model block x date + genotype x date."""
    return np.kron(np.eye(N_DATES), lay.rcbd_X(BLOCK, treat, N_BLOCKS, N_GEN))


def contrasts():
    """All genotype pairs averaged over dates, then at the final date."""
    C = lay.contrast_matrix(N_BLOCKS, N_GEN)
    average = np.kron(np.full((1, N_DATES), 1 / N_DATES), C)
    return average, np.kron(np.eye(N_DATES)[-1:], C)


def build_m1(p):
    """Independent errors, one variance per date."""
    return np.diag(np.repeat(p, N_PLOTS))


def build_m2(p):
    """Plot effect + error (split-plot in time)."""
    return np.kron(p[0] * np.ones((N_DATES, N_DATES)) + p[1] * np.eye(N_DATES), np.eye(N_PLOTS))


def build_m3(p):
    """AR1(time) x AR1(row) x AR1(column) with date variances, + nugget."""
    s = np.sqrt(p[3:3 + N_DATES])
    T = cov.ar1_corr(N_DATES, p[2]) * np.outer(s, s)
    V = np.kron(T, cov.spatial_ar1(ROWS, COLS, p[0], p[1]))
    V[np.diag_indices(N)] += p[-1]
    return V


def build_m4(p):
    """Persistent field + date-specific fields + plot AR1(time) + nugget."""
    S1 = p[2] * cov.spatial_ar1(ROWS, COLS, p[0], p[1])
    S2 = cov.spatial_ar1(ROWS, COLS, p[3], p[4])
    V = np.kron(p[10] * cov.ar1_corr(N_DATES, p[9]), np.eye(N_PLOTS))
    V += np.tile(S1, (N_DATES, N_DATES))
    for d in range(N_DATES):
        i = slice(d * N_PLOTS, (d + 1) * N_PLOTS)
        V[i, i] += p[5 + d] * S2
    V[np.diag_indices(N)] += p[11]
    return V


_V4 = ["log"] * N_DATES
MODELS = {
    "M1": (build_m1, [0.5] * 4, _V4),
    "M2": (build_m2, [0.3, 0.5], ["log", "log"]),
    "M3": (build_m3, [0.5, 0.5, 0.5, 0.4, 0.4, 0.4, 0.4, 0.2], ["atanh"] * 3 + _V4 + ["log"]),
    "M4": (build_m4, [0.5, 0.5, 0.3, 0.5, 0.5, 0.3, 0.3, 0.3, 0.3, 0.5, 0.2, 0.2],
           ["atanh"] * 2 + ["log"] + ["atanh"] * 2 + _V4 + ["atanh", "log", "log"]),
}
LABELS = {"M1": "M1 independent, variance per date", "M2": "M2 plot effect (split-plot in time)",
          "M3": "M3 separable", "M4": "M4 non-separable (true form)"}


def fit_models(y, X, names):
    return {m: fit_reml(y, X, *MODELS[m]) for m in names}


def _trial(rng, X, L):
    """One simulated trial: per model AIC, convergence and squared z-ratios."""
    y = L @ rng.standard_normal(N)
    out = {}
    for m, fit in fit_models(y, X, MODELS).items():
        out[m] = (fit["aic"], fit["converged"],
                  *(np.array(contrast_summary(fit, C)) for C in contrasts()))
    return out


def run(seed=SEED, n_trials=400):
    rng = np.random.default_rng(seed)
    X = design(lay.random_rcbd(rng, N_GEN, BLOCK, N_BLOCKS))
    L = cov.cholesky(build_m4(TRUE_M4))
    trials = replicate(partial(_trial, X=X, L=L), seed, n_trials)
    aic = np.array([[t[m][0] for m in MODELS] for t in trials])
    chosen = aic.argmin(1)
    t33 = stats.t.ppf(0.975, DF_RCBD)
    rows, arrays = [], {"aic": aic, "layout": X[:N_PLOTS]}
    for i, m in enumerate(MODELS):
        avg = np.array([t[m][2] for t in trials])  # trials x (estimate, variance) x pairs
        fin = np.array([t[m][3] for t in trials])
        z_avg, z_fin = (np.abs(a[:, 0]) / np.sqrt(a[:, 1]) for a in (avg, fin))
        mse_t = (avg[:, 0] ** 2).mean(1)
        cov_t = (z_avg <= 1.96).mean(1)
        rows.append({"model": LABELS[m], "chosen_by_aic": (chosen == i).mean(),
                     "mse_average": mse_t.mean(),
                     "mse_average_se": mse_t.std(ddof=1) / np.sqrt(n_trials),
                     "reported_variance": avg[:, 1].mean(), "coverage_average": cov_t.mean(),
                     "coverage_average_se": cov_t.std(ddof=1) / np.sqrt(n_trials),
                     "coverage_average_t33": (z_avg <= t33).mean(),
                     "mse_final": (fin[:, 0] ** 2).mean(),
                     "coverage_final": (z_fin <= 1.96).mean(),
                     "converged": np.mean([t[m][1] for t in trials])})
        arrays[f"mse_{m}"], arrays[f"coverage_{m}"] = mse_t, cov_t
    return Result("3a", dict(seed=seed, n_trials=n_trials), {"models": pd.DataFrame(rows)}, arrays)
