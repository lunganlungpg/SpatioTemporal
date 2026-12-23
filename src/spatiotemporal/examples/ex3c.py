"""Example 3C. Two-stage analysis of growth curves under two flight schedules.

Stage 1 fits a logistic curve to every plot and keeps t0 with its standard
error. Stage 2 estimates genotype contrasts of t0 by ANOVA, by AR1 x AR1 REML,
and by the same REML model with the stage-1 variances added to the diagonal.
"""

from functools import partial

import numpy as np
import pandas as pd
from scipy import stats

from .. import SEED, growth
from .. import covariance as cov
from .. import layout as lay
from ..output import Result
from ..parallel import replicate
from ..reml import contrast_summary, fit_reml
from .ex3a import BLOCK, COLS, DF_RCBD, N_BLOCKS, N_GEN, N_PLOTS, ROWS

GENOTYPE_T0 = np.linspace(52.0, 74.0, N_GEN)
DELAY_SD, PLOT_SD, RHO_R, RHO_C = 3.0, 1.0, 0.5, 0.6
K_LOGSD_GENOTYPE = 0.2
SCHEDULES = {"Every 30 days (20, 50, 80, 110, 140)": np.array([20.0, 50, 80, 110, 140]),
             "Bayesian L-optimal, 2A (40, 60, 70, 90, 140)": np.array([40.0, 60, 70, 90, 140])}
ANALYSES = ["RCBD ANOVA", "AR1 x AR1 REML", "AR1 x AR1 REML + stage-1 variances"]
MAX_SE = 15.0
QUICK = {"n_trials": 6}


def stage_one(dates, Y):
    """t0 and its variance for every plot; the residual variance is pooled."""
    theta = growth.fit_logistic(dates, Y)
    A, k, t0 = theta.T[..., None]
    rss = ((Y - growth.logistic(dates, A, k, t0)) ** 2).sum()
    s2 = rss / (len(Y) * (len(dates) - 3))
    J = growth.jacobian(dates, A, k, t0)
    M = np.einsum("nmi,nmj->nij", J, J) / s2 + 1e-10 * np.eye(3)
    return theta[:, 2], np.minimum(growth.var_t0(M), MAX_SE**2)


class StageTwoCovariance:
    def __init__(self, known):
        self.known = known

    def __call__(self, p):
        V = p[2] * cov.spatial_ar1(ROWS, COLS, p[0], p[1])
        V[np.diag_indices(N_PLOTS)] += p[3] + self.known
        return V


def _trial(rng, L):
    treat = lay.random_rcbd(rng, N_GEN, BLOCK, N_BLOCKS)
    X, C = lay.rcbd_X(BLOCK, treat, N_BLOCKS, N_GEN), lay.contrast_matrix(N_BLOCKS, N_GEN)
    t0 = GENOTYPE_T0[treat] + L @ rng.standard_normal(N_PLOTS)
    k = growth.K_MEDIAN * np.exp(K_LOGSD_GENOTYPE * rng.standard_normal(N_GEN))[treat]
    A = growth.A_MEAN + growth.A_SD * rng.standard_normal(N_GEN)[treat]
    truth = lay.pair_matrix(N_GEN) @ GENOTYPE_T0
    out = np.zeros((len(SCHEDULES), len(ANALYSES), 3))
    for s, dates in enumerate(SCHEDULES.values()):
        Y = growth.logistic(dates, A[:, None], k[:, None], t0[:, None])
        Y = Y + growth.NOISE_SD * rng.standard_normal(Y.shape)
        est, var = stage_one(dates, Y)
        XtXi = np.linalg.inv(X.T @ X)
        beta = XtXi @ X.T @ est
        s2 = ((est - X @ beta) ** 2).sum() / DF_RCBD
        fits = [(C @ beta, s2 * np.einsum("ij,jk,ik->i", C, XtXi, C), True)]
        for known in (0.0, var):
            fit = fit_reml(est, X, StageTwoCovariance(known), [0.4, 0.4, 8.0, 3.0],
                           ["atanh", "atanh", "log", "log"])
            fits.append((*contrast_summary(fit, C), fit["converged"]))
        crit = [stats.t.ppf(0.975, DF_RCBD), 1.96, 1.96]
        for a, (e, v, ok) in enumerate(fits):
            out[s, a] = ((e - truth) ** 2).mean(), \
                (np.abs(e - truth) <= crit[a] * np.sqrt(v)).mean(), ok
    return out


def run(seed=SEED, n_trials=600):
    V = DELAY_SD**2 * cov.spatial_ar1(ROWS, COLS, RHO_R, RHO_C) + PLOT_SD**2 * np.eye(N_PLOTS)
    res = np.array(replicate(partial(_trial, L=cov.cholesky(V)), seed, n_trials))
    base = res[:, 0, 0, 0]
    rows = []
    for s, schedule in enumerate(SCHEDULES):
        for a, name in enumerate(ANALYSES):
            mse, cover, ok = res[:, s, a].T
            d = mse - base
            rows.append({"schedule": schedule, "analysis": name, "rmse": np.sqrt(mse.mean()),
                         "coverage": cover.mean(),
                         "coverage_se": cover.std(ddof=1) / np.sqrt(n_trials),
                         "mse_vs_first_row": d.mean(),
                         "mse_diff_se": d.std(ddof=1) / np.sqrt(n_trials), "converged": ok.mean()})
    return Result("3c", dict(seed=seed, n_trials=n_trials), {"contrasts": pd.DataFrame(rows)},
                  {"results": res})
