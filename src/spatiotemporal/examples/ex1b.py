"""Example 1B. Allocation that keeps every pairwise test at its nominal size.

Sixteen treatments in four 4 x 4 blocks on an 8 x 8 field with a known
exponential covariance. For every contrast, the true variance under V is
compared with the variance 2 E(MSE) / r that ANOVA assumes. The minimax layout
minimises an L20 norm of these ratios.
"""

import numpy as np
import pandas as pd
from scipy import stats

from .. import SEED
from .. import covariance as cov
from .. import layout as lay
from ..output import Result

ROWS, COLS, N_TREAT, N_BLOCKS, R = 8, 8, 16, 4, 4
N = ROWS * COLS
_r, _c = cov.plot_coordinates(ROWS, COLS)
BLOCK = 2 * (_r // 4) + _c // 4
DF = N - N_BLOCKS - N_TREAT + 1
SILL, RANGE, NUGGET = 1.0, 3.0, 0.3
PAIRS = lay.pair_matrix(N_TREAT)
QUICK = {"n_random": 50, "n_sim": 400, "restarts": 1}


def covariance():
    return SILL * cov.exponential_corr(ROWS, COLS, RANGE) + NUGGET * np.eye(N)


def contrast_variances(V, treat):
    """True variance of every OLS contrast and the variance ANOVA assumes."""
    G = np.eye(N_TREAT)[treat].T / R
    H = np.eye(N_BLOCKS)[BLOCK].T
    K = G @ V @ G.T
    # tr(P V) for the RCBD projector: treatments + blocks - grand mean
    tr_pv = R * np.trace(K) + np.trace(H @ V @ H.T) / N_TREAT - V.sum() / N
    assumed = 2 * (np.trace(V) - tr_pv) / DF / R
    d = np.diag(K)
    i, j = np.triu_indices(N_TREAT, 1)
    return d[i] + d[j] - 2 * K[i, j], assumed


def actual_size(ratio, alpha=0.05):
    """Size of a nominal t-test when the true/assumed variance ratio is `ratio`."""
    return 2 * stats.t.sf(stats.t.ppf(1 - alpha / 2, DF) / np.sqrt(ratio), DF)


def minimax_criterion(V, power=20):
    def crit(treat):
        true, assumed = contrast_variances(V, treat)
        return float(np.mean((true / assumed) ** power) ** (1 / power))
    return crit


def mean_variance_criterion(V):
    return lambda treat: float(contrast_variances(V, treat)[0].mean())


def simulated_size(rng, V, treat, n_sim):
    """Rejection rate of each pairwise t-test under no treatment differences."""
    Y = cov.draw(rng, V, n_sim)
    X = lay.rcbd_X(BLOCK, treat, N_BLOCKS, N_TREAT)
    resid = Y - Y @ X @ np.linalg.solve(X.T @ X, X.T)
    mse = (resid**2).sum(1) / DF
    means = Y @ np.eye(N_TREAT)[treat] / R
    t = (means @ PAIRS.T) / np.sqrt(2 * mse / R)[:, None]
    return (np.abs(t) > stats.t.ppf(0.975, DF)).mean(0)


def run(seed=SEED, n_random=500, n_sim=4000, restarts=4):
    rng = np.random.default_rng(seed)
    V = covariance()

    def optimise(crit):
        runs = [lay.exchange(rng, crit, lay.random_rcbd(rng, N_TREAT, BLOCK, N_BLOCKS), BLOCK,
                             N_BLOCKS, max_evals=30000) for _ in range(restarts)]
        return min(runs, key=lambda r: r[1])[0]

    randoms = [lay.random_rcbd(rng, N_TREAT, BLOCK, N_BLOCKS) for _ in range(n_random)]
    layouts = {"Random RCBD": randoms,
               "A-optimal for OLS": [optimise(mean_variance_criterion(V))],
               "Minimax spatially balanced": [optimise(minimax_criterion(V))]}
    rows, arrays = [], {}
    for name, group in layouts.items():
        pairs = [contrast_variances(V, t) for t in group]
        true = np.array([p[0] for p in pairs])
        ratio = true / np.array([p[1] for p in pairs])[:, None]
        size = actual_size(ratio)
        # simulation check on the first layout(s) of the group
        check = np.array([simulated_size(rng, V, t, n_sim) for t in group[:5]])
        rows.append({"layout": name, "mean_variance": true.mean(),
                     "worst_ratio": ratio.max(1).mean(), "worst_size": size.max(1).mean(),
                     "mean_size": size.mean(), "share_size_above_6pct": (size > 0.06).mean(),
                     "share_layouts_worst_above_7.5pct": (size.max(1) > 0.075).mean(),
                     "simulated_mean_size": check.mean(),
                     "theory_mean_size_same_layouts": size[:5].mean()})
        key = name.split()[0].lower().replace("-", "_")
        arrays[f"size_{key}"], arrays[f"layout_{key}"] = size, group[0]
    return Result("1b", dict(seed=seed, n_random=n_random, n_sim=n_sim, restarts=restarts),
                  {"size": pd.DataFrame(rows)}, arrays)
