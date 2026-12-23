"""Example 3B. Does an optimized layout keep its gain when the model is wrong?

Twenty treatments in three blocks on 6 x 10 plots. One layout is optimised under
AR1 x AR1 and compared with fresh random layouts on three kinds of true field,
each analysed by ANOVA, by AR1 x AR1 REML and by a two-dimensional tensor
P-spline in mixed-model form.
"""

from functools import partial

import numpy as np
import pandas as pd
from scipy import stats
from scipy.interpolate import BSpline

from .. import SEED
from .. import covariance as cov
from .. import layout as lay
from ..output import Result
from ..parallel import replicate
from ..reml import contrast_summary, fit_reml

ROWS, COLS, N_TREAT, N_BLOCKS = 6, 10, 20, 3
N = ROWS * COLS
BLOCK = np.repeat(np.arange(N_BLOCKS), N // N_BLOCKS)
RHO_R, RHO_C, NUGGET = 0.5, 0.7, 0.5
DF = (N_TREAT - 1) * (N_BLOCKS - 1)
QUICK = {"n_trials": 10}
FIELDS = {"AR1 x AR1 (as assumed)": cov.spatial_ar1(ROWS, COLS, RHO_R, RHO_C),
          "Smooth large-scale trend": cov.rbf_corr(ROWS, COLS, 4.0),
          "Patchy short-range": cov.rbf_corr(ROWS, COLS, 1.2)}
ANALYSES = ["RCBD ANOVA", "AR1 x AR1 REML", "2-D P-spline"]


def spline_margin(n, segments):
    """Random part of a cubic P-spline (second-order penalty) in one direction.

    Returns the basis rotated to the eigenvectors of the penalty and the
    eigenvalues; the first two columns span the constant and linear terms.
    """
    lo, hi = -0.01, n - 0.99
    step = (hi - lo) / segments
    knots = lo + step * np.arange(-3, segments + 4)
    B = BSpline.design_matrix(np.arange(n, dtype=float), knots, 3).toarray()
    D = np.diff(np.eye(B.shape[1]), 2, axis=0)
    values, vectors = np.linalg.eigh(D.T @ D)
    values[:2] = 0.0
    return B @ vectors, values


class PSplineCovariance:
    """V = Z diag{1 / (d_r / s_r + d_c / s_c)} Z' + s_e I on the plot grid.

    d_r and d_c are the penalty eigenvalues and s_r, s_c the smoothing variances
    of rows and columns. The four unpenalised terms go to the fixed part.
    """

    def __init__(self, segments=(5, 8)):
        (Br, dr), (Bc, dc) = spline_margin(ROWS, segments[0]), spline_margin(COLS, segments[1])
        d_r, d_c = np.repeat(dr, len(dc)), np.tile(dc, len(dr))
        keep = (d_r > 0) | (d_c > 0)
        self.Z = np.kron(Br, Bc)[:, keep]
        self.d_r, self.d_c = d_r[keep], d_c[keep]

    def __call__(self, p):
        g = 1 / (self.d_r / p[0] + self.d_c / p[1])
        V = (self.Z * g) @ self.Z.T
        V[np.diag_indices(N)] += p[2]
        return V


PSPLINE = PSplineCovariance()


def linear_terms():
    r, c = cov.plot_coordinates(ROWS, COLS)
    r, c = r - r.mean(), c - c.mean()
    return np.column_stack([r, c, r * c])


def build_ar1(p):
    return p[2] * cov.spatial_ar1(ROWS, COLS, p[0], p[1]) + p[3] * np.eye(N)


def analyse(y, treat):
    """(estimates, reported variances) and convergence for the three analyses."""
    X = lay.rcbd_X(BLOCK, treat, N_BLOCKS, N_TREAT)
    C = lay.contrast_matrix(N_BLOCKS, N_TREAT)
    XtXi = np.linalg.inv(X.T @ X)
    beta = XtXi @ X.T @ y
    s2 = ((y - X @ beta) ** 2).sum() / DF
    out = [(np.array([C @ beta, s2 * np.einsum("ij,jk,ik->i", C, XtXi, C)]), True)]
    fit = fit_reml(y, X, build_ar1, [0.4, 0.4, 0.7, 0.5], ["atanh", "atanh", "log", "log"])
    out.append((np.array(contrast_summary(fit, C)), fit["converged"]))
    fit = fit_reml(y, np.hstack([X, linear_terms()]), PSPLINE, [0.1, 0.1, 0.5], ["log"] * 3)
    C = np.hstack([C, np.zeros((len(C), 3))])
    out.append((np.array(contrast_summary(fit, C)), fit["converged"]))
    return out


def _trial(rng, L, optimised):
    """MSE and coverage; both layouts are placed on the same field errors."""
    e = L @ rng.standard_normal(N)
    crit = [stats.t.ppf(0.975, DF), 1.96, 1.96]
    res = np.zeros((2, 3, 3))
    for i, t in enumerate((lay.random_rcbd(rng, N_TREAT, BLOCK, N_BLOCKS), optimised)):
        for a, ((est, var), ok) in enumerate(analyse(e, t)):
            res[i, a] = (est**2).mean(), (np.abs(est) <= crit[a] * np.sqrt(var)).mean(), ok
    return res


def run(seed=SEED, n_trials=600, restarts=4):
    rng = np.random.default_rng(seed)
    V_inv = np.linalg.inv(FIELDS["AR1 x AR1 (as assumed)"] + NUGGET * np.eye(N))
    best = lay.a_optimal_layout(rng, V_inv, N_TREAT, BLOCK, N_BLOCKS, restarts=restarts)
    a_best = lay.a_criterion(V_inv, best, BLOCK, N_BLOCKS, N_TREAT)
    a_random = np.mean([lay.a_criterion(V_inv, lay.random_rcbd(rng, N_TREAT, BLOCK, N_BLOCKS),
                                        BLOCK, N_BLOCKS, N_TREAT) for _ in range(200)])
    rows, arrays = [], {"optimised": best}
    for f, (field, S) in enumerate(FIELDS.items()):
        L = cov.cholesky(S + NUGGET * np.eye(N))
        res = np.array(replicate(partial(_trial, L=L, optimised=best), [seed, f], n_trials))
        arrays[f"field{f}"] = res
        m = res.mean(0)
        for a, name in enumerate(ANALYSES):
            x, y = res[:, 0, a, 0], res[:, 1, a, 0]
            gain = x.mean() / y.mean()
            # delta-method SE of a ratio of paired means
            se = (x - gain * y).std(ddof=1) / y.mean() / np.sqrt(n_trials)
            rows.append({"field": field, "analysis": name, "mse_random": x.mean(),
                         "mse_optimized": y.mean(), "gain": gain, "gain_se": se,
                         "coverage_random": m[0, a, 1], "coverage_optimized": m[1, a, 1],
                         "converged": m[:, a, 2].mean()})
    return Result("3b", dict(seed=seed, n_trials=n_trials, restarts=restarts,
                             expected_gain_under_assumed_model=round(float(a_random / a_best), 3)),
                  {"gain": pd.DataFrame(rows)}, arrays)
