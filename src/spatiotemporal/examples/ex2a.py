"""Example 2A. One Bayesian flight schedule for genotypes of different earliness.

Six genotypes on four plots each; five flights on a 5-day grid from 20 to 140
DAS, at least 10 days apart and not at 80 or 85 DAS. Every admissible schedule
is scored by the prior-averaged variance of t0. The variance is the [t0, t0]
element of (prior precision + Fisher information)^-1. Without the prior
precision the average is dominated by a few near-singular draws and the selected
schedule depends on the random seed; run() reports both versions over several
seeds.
"""

import numpy as np
import pandas as pd

from .. import SEED, growth
from ..output import Result

N_GEN, N_PLOTS, N_FLIGHTS, MIN_GAP = 6, 4, 5, 10
MU_T0 = np.linspace(50.0, 75.0, N_GEN)
SD_T0, NOMINAL_T0 = 8.0, 60.0
GRID = np.array([d for d in range(20, 141, 5) if d not in (80, 85)], dtype=float)
FIXED = (30, 50, 70, 90, 110)
DOCUMENT_OPTIMUM = (40, 60, 70, 90, 140)
QUICK = {"n_draws": 40, "n_seasons": 60, "n_repeats": 2}


def draw_parameters(rng, n):
    """(A, k, t0) for n seasons x genotypes from the prior."""
    shape = (n, N_GEN)
    return (growth.A_MEAN + growth.A_SD * rng.standard_normal(shape),
            growth.K_MEDIAN * np.exp(growth.K_LOGSD * rng.standard_normal(shape)),
            MU_T0 + SD_T0 * rng.standard_normal(shape))


def criterion(schedules, A, k, t0, use_prior=True):
    """Variance of t0 averaged over draws and genotypes, for every schedule."""
    H = growth.incidence(schedules, GRID)
    total = np.zeros(len(schedules))
    ridge = 1e-10 * np.eye(3)
    for a, kk, tt in zip(A.ravel(), k.ravel(), t0.ravel()):
        info = growth.date_information(GRID, a, kk, tt, N_PLOTS).reshape(-1, 9)
        P = growth.prior_precision(kk, SD_T0) if use_prior else ridge
        total += growth.var_t0((H @ info).reshape(-1, 3, 3) + P)
    return total / A.size


def locally_d_optimal(schedules):
    info = growth.date_information(GRID, growth.A_MEAN, growth.K_MEDIAN, NOMINAL_T0, N_PLOTS)
    M = (growth.incidence(schedules, GRID) @ info.reshape(-1, 9)).reshape(-1, 3, 3)
    return schedules[np.linalg.det(M).argmax()]


def simulate(rng, schedules, n_seasons):
    """Squared errors of the t0 contrasts, same seasons for every schedule."""
    A, k, t0 = draw_parameters(rng, n_seasons)
    i, j = np.triu_indices(N_GEN, 1)
    # one noise value per grid date, so schedules sharing a date share its image
    noise = rng.standard_normal((n_seasons, N_GEN, len(GRID))) * growth.NOISE_SD / np.sqrt(N_PLOTS)
    out = []
    for s in schedules:
        cols = np.searchsorted(GRID, s)
        y = growth.logistic(GRID[cols], A[..., None], k[..., None], t0[..., None])
        est = growth.fit_logistic(GRID[cols], (y + noise[..., cols]).reshape(-1, len(cols)))
        e = est[:, 2].reshape(n_seasons, N_GEN) - t0
        out.append(((e[:, i] - e[:, j]) ** 2).mean(1))
    return np.array(out)


def run(seed=SEED, n_draws=300, n_seasons=2000, n_repeats=20):
    rng = np.random.default_rng(seed)
    S = growth.enumerate_schedules(GRID, N_FLIGHTS, MIN_GAP)
    draws = draw_parameters(rng, n_draws)
    crit = criterion(S, *draws)
    best = S[crit.argmin()]
    report = {"Every 20 days from 30 DAS": np.array(FIXED, float),
              "Locally D-optimal (t0 = 60)": locally_d_optimal(S), "Bayesian L-optimal": best}
    sq = simulate(rng, report.values(), n_seasons)
    value = criterion(np.array(list(report.values())), *draws)
    rows = [{"schedule": name, "dates": " ".join(f"{d:.0f}" for d in s),
             "se_contrast": np.sqrt(2 * v), "l_efficiency": crit.min() / v,
             "rmse": np.sqrt(e.mean()), "mse_se": e.std(ddof=1) / np.sqrt(n_seasons)}
            for (name, s), v, e in zip(report.items(), value, sq)]

    # How often does an independent set of prior draws select the same schedule?
    stability = []
    for label, use_prior in [("with prior precision", True), ("Fisher information only", False)]:
        picks = {}
        for r in range(n_repeats):
            d = draw_parameters(np.random.default_rng([seed, r]), n_draws)
            c = tuple(S[criterion(S, *d, use_prior=use_prior).argmin()].astype(int).tolist())
            picks[c] = picks.get(c, 0) + 1
        for c, count in sorted(picks.items(), key=lambda kv: -kv[1]):
            stability.append({"criterion": label, "selected_schedule": " ".join(map(str, c)),
                              "times_selected": count, "repeats": n_repeats})
    return Result("2a", dict(seed=seed, n_draws=n_draws, n_seasons=n_seasons,
                             n_repeats=n_repeats, admissible_schedules=len(S)),
                  {"schedules": pd.DataFrame(rows), "stability": pd.DataFrame(stability)},
                  {"criterion": crit, "schedules": S.astype(int), "best": best})
