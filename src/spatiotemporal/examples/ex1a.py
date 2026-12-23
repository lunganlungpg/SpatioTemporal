"""Example 1A. Surrogate-guided allocation in a varietal trial.

Thirty varieties, four blocks, 12 x 10 plots. A Gaussian process is fitted to
last season's yield on (row, column, EC, elevation); its posterior mean is used
to balance the layout and its posterior covariance to build V_GP. Layouts are
compared by the exact expected squared error of a pairwise contrast under three
analyses, so the only sampling variation is between fields.
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel

from .. import SEED
from .. import covariance as cov
from .. import layout as lay
from ..output import Result, mean_se

ROWS, COLS, N_TREAT, N_BLOCKS = 12, 10, 30, 4
N = ROWS * COLS
BLOCK = np.repeat(np.arange(N_BLOCKS), N // N_BLOCKS)
VAR_AR, VAR_NOISE, RHO_R, RHO_C, LENGTH = 0.3, 0.4, 0.5, 0.6, 3.0
QUICK = {"n_fields": 2, "n_random": 5, "max_evals": 1500}

LAYOUTS = {"random": "Random RCBD", "ar1": "A-optimal under AR1 x AR1",
           "vgp": "A-optimal under V_GP", "balanced": "Balanced on the GP trend map"}
ANALYSES = {"anova": "RCBD ANOVA", "ar1": "AR1 x AR1 GLS", "gp": "GP-informed GLS"}


def error_covariance():
    return VAR_AR * cov.spatial_ar1(ROWS, COLS, RHO_R, RHO_C) + VAR_NOISE * np.eye(N)


def smooth_covariate(rng):
    return cov.standardize(cov.draw(rng, cov.rbf_corr(ROWS, COLS, LENGTH)))


def patch(rng, width=2.0):
    """Gaussian-shaped wet patch centred on a random plot."""
    r, c = cov.plot_coordinates(ROWS, COLS)
    return np.exp(-((r - rng.integers(ROWS)) ** 2 + (c - rng.integers(COLS)) ** 2)
                  / (2 * width**2))


def generate_field(rng):
    """EC, elevation and the persistent fertility trend (variance 1)."""
    ec, elev = smooth_covariate(rng), smooth_covariate(rng)
    trend = 0.9 * np.sin(ec) + 0.7 * elev**2 - 0.5 * ec * elev - 1.2 * patch(rng)
    return ec, elev, cov.standardize(trend)


def fit_surrogate(ec, elev, y, seed=0, restarts=1):
    """GP posterior mean and covariance (including white noise) on the plots."""
    r, c = cov.plot_coordinates(ROWS, COLS)
    F = np.column_stack([r, c, ec, elev]).astype(float)
    F = (F - F.mean(0)) / F.std(0)
    kernel = (RBF(np.ones(4), (0.05, 20.0)) + WhiteKernel(0.3, (1e-4, 10.0)))
    gp = GaussianProcessRegressor(kernel, normalize_y=True, n_restarts_optimizer=restarts,
                                  random_state=seed)
    with warnings.catch_warnings():
        # A length scale at its upper bound means that the input is irrelevant.
        warnings.simplefilter("ignore", ConvergenceWarning)
        gp.fit(F, y)
    return gp.predict(F, return_cov=True)


def run(seed=SEED, n_fields=30, n_random=50, max_evals=20000):
    rng = np.random.default_rng(seed)
    V = error_covariance()
    V_inv = np.linalg.inv(V)
    C = lay.contrast_matrix(N_BLOCKS, N_TREAT)
    ese = {(k, a): [] for k in LAYOUTS for a in ANALYSES}
    corr, example = [], {}

    for f in range(n_fields):
        ec, elev, trend = generate_field(rng)
        y_prev = trend + cov.draw(rng, V)
        surrogate, post = fit_surrogate(ec, elev, y_prev, seed=int(rng.integers(2**31)))
        V_gp = post + VAR_AR * cov.spatial_ar1(ROWS, COLS, RHO_R, RHO_C)
        V_gp_inv = np.linalg.inv(V_gp)
        corr.append(np.corrcoef(surrogate, trend)[0, 1])

        def evaluate(t):
            X = lay.rcbd_X(BLOCK, t, N_BLOCKS, N_TREAT)
            return {"anova": lay.ese(X, C, V, trend), "ar1": lay.ese(X, C, V, trend, V),
                    "gp": lay.ese(X, C, V, trend - surrogate, V_gp)}

        def near_optimal(W, trace=None):
            def crit(t):
                return lay.a_criterion(W, t, BLOCK, N_BLOCKS, N_TREAT)
            best, _ = lay.exchange(rng, crit, lay.random_rcbd(rng, N_TREAT, BLOCK, N_BLOCKS),
                                   BLOCK, N_BLOCKS, max_evals=max_evals, trace=trace)
            return lay.randomize_near_optimal(rng, crit, best, BLOCK, N_BLOCKS, N_TREAT)

        trace_a, trace_b = [], []
        randoms = [lay.random_rcbd(rng, N_TREAT, BLOCK, N_BLOCKS) for _ in range(n_random)]
        chosen = {"ar1": near_optimal(V_inv, trace_a), "vgp": near_optimal(V_gp_inv)}
        chosen["balanced"] = lay.relabel(rng, lay.balance_on_score(
            rng, surrogate, N_TREAT, BLOCK, N_BLOCKS, trace=trace_b), N_TREAT)
        ev = [evaluate(t) for t in randoms]
        for a in ANALYSES:
            ese["random", a].append(np.mean([e[a] for e in ev]))
        for k, t in chosen.items():
            for a, v in evaluate(t).items():
                ese[k, a].append(v)
        if f == 0:
            example = {"ec": ec, "elev": elev, "trend": trend, "y_prev": y_prev,
                       "surrogate": surrogate, "layout_random": randoms[0],
                       "layout_balanced": chosen["balanced"],
                       "trace_a": np.array(trace_a), "trace_balance": np.array(trace_b)}

    rows = []
    base = np.mean(ese["random", "anova"])
    for k, label in LAYOUTS.items():
        for a, name in ANALYSES.items():
            m, se = mean_se(ese[k, a])
            rows.append({"layout": label, "analysis": name, "mse": m, "se": se,
                         "rel_efficiency": base / m})
    per_field = {f"ese_{k}_{a}": np.array(v) for (k, a), v in ese.items()}
    return Result("1a", dict(seed=seed, n_fields=n_fields, n_random=n_random,
                             max_evals=max_evals,
                             surrogate_corr_min=round(float(min(corr)), 2),
                             surrogate_corr_max=round(float(max(corr)), 2)),
                  {"mse": pd.DataFrame(rows)}, {**example, **per_field})
