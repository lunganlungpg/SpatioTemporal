"""Example 2C. Timing of nitrogen top-dressing as a quantitative factor.

Yield is quadratic in the timing, z = (t - 40) / 10, and the target is the best
timing t* = 40 - 10 b1 / (2 b2). Twenty-four plots are spread over nine timings
to minimise the prior-averaged delta-method variance of t*.
"""

import numpy as np
import pandas as pd

from .. import SEED
from ..output import Result

TIMES = np.arange(20, 61, 5)
Z = (TIMES - 40) / 10
F = np.column_stack([np.ones(9), Z, Z**2])
N_PLOTS, NOISE_SD, B0 = 24, 0.3, 4.0
B1_MEAN, B1_SD, B2_MEAN, B2_SD = 0.10, 0.10, -0.15, 0.04
QUICK = {"n_draws": 100, "n_sim": 400, "n_starts": 3}


def draw_response(rng, n):
    """Slope and curvature; curvature is truncated at -0.05, so a clear maximum exists."""
    b2 = B2_MEAN + B2_SD * rng.standard_normal(n)
    while (b2 > -0.05).any():
        bad = b2 > -0.05
        b2[bad] = B2_MEAN + B2_SD * rng.standard_normal(bad.sum())
    return B1_MEAN + B1_SD * rng.standard_normal(n), b2


def optimum(b1, b2):
    return 40 - 10 * b1 / (2 * b2)


def gradient_moment(b1, b2):
    """E[g g'] for g = d t* / d(b0, b1, b2)."""
    b1, b2 = np.atleast_1d(b1), np.atleast_1d(b2)
    g = np.stack([0 * b1, -5 / b2, 5 * b1 / b2**2], axis=-1)
    return g.T @ g / len(g)


def variance(counts, W):
    """Average delta-method variance of t* for plot counts at the nine timings."""
    M = F.T @ (counts[:, None] * F)
    if np.linalg.cond(M) > 1e10:
        return np.inf
    return NOISE_SD**2 * float(np.sum(W * np.linalg.inv(M)))


def d_criterion(counts, _):
    return -np.linalg.slogdet(F.T @ (counts[:, None] * F) + 1e-9 * np.eye(3))[1]


def point_exchange(rng, W, n_starts, criterion=variance):
    """Best design over random starts, moving one plot at a time."""
    best, best_value = None, np.inf
    for _ in range(n_starts):
        n = np.bincount(rng.integers(9, size=N_PLOTS), minlength=9)
        value, improved = criterion(n, W), True
        while improved:
            improved = False
            for i in range(9):
                for j in range(9):
                    if i == j or n[i] == 0:
                        continue
                    trial = n.copy()
                    trial[i] -= 1
                    trial[j] += 1
                    v = criterion(trial, W)
                    if v < value - 1e-10:
                        n, value, improved = trial, v, True
        if value < best_value:
            best, best_value = n, value
    return best


def simulate(rng, counts, n_sim):
    """Errors of the estimated best timing, both kept in the 20-60 DAS window."""
    b1, b2 = draw_response(rng, n_sim)
    X = np.repeat(F, counts, axis=0)
    y = B0 + np.outer(b1, X[:, 1]) + np.outer(b2, X[:, 2])
    y += NOISE_SD * rng.standard_normal(y.shape)
    beta = y @ np.linalg.pinv(X).T
    grid = np.linspace(-2, 2, 401)
    fitted = np.outer(beta[:, 1], grid) + np.outer(beta[:, 2], grid**2)
    return 40 + 10 * grid[fitted.argmax(1)] - np.clip(optimum(b1, b2), 20, 60)


def run(seed=SEED, n_draws=400, n_sim=20000, n_starts=20):
    rng = np.random.default_rng(seed)
    W = gradient_moment(*draw_response(rng, n_draws))
    W_local = gradient_moment(B1_MEAN, B2_MEAN)
    designs = {
        "Locally c-optimal at the prior mean": point_exchange(rng, W_local, n_starts),
        "Five equally spaced timings": np.array([5, 0, 5, 0, 5, 0, 5, 0, 4]),
        "Three timings, D-optimal": point_exchange(rng, W, n_starts, d_criterion),
        "Bayesian c-optimal for t*": point_exchange(rng, W, n_starts)}
    best = variance(designs["Bayesian c-optimal for t*"], W)
    rows, errors = [], {}
    for name, n in designs.items():
        v, e = variance(n, W), simulate(rng, n, n_sim)
        errors[name.split()[0].lower()] = e
        rows.append({"design": name,
                     "timings": ", ".join(f"{t}:{c}" for t, c in zip(TIMES, n) if c),
                     "sd_optimum": np.sqrt(v), "c_efficiency": best / v,
                     "rmse": np.sqrt((e**2).mean()), "p_within_5d": (np.abs(e) <= 5).mean()})
    return Result("2c", dict(seed=seed, n_draws=n_draws, n_sim=n_sim, n_starts=n_starts),
                  {"designs": pd.DataFrame(rows)},
                  {"counts": np.array(list(designs.values())), **errors})
