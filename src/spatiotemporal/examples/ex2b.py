"""Example 2B. Adaptive scheduling of four visits to a single plot.

The posterior of (A, k, t0) is a set of weighted prior particles. At every
decision the remaining dates are re-optimised for the posterior-expected log
determinant of prior precision plus information, and only the first of them is
used (receding horizon). All policies are scored by the posterior mean of t0
from the same particles.
"""

import numpy as np
import pandas as pd

from .. import SEED, growth
from ..output import Result

GRID = np.arange(20.0, 141.0, 5.0)
N_VISITS, MU_T0, SD_T0, ATYPICAL = 4, 65.0, 12.0, 15.0
STATIC = {"Equally spaced": (20, 60, 100, 140), "Pilot schedule": (50, 70, 80, 140)}
QUICK = {"n_plots": 40, "n_particles": 4000, "n_design": 60}
_I3 = np.triu_indices(3)


def draw_prior(rng, n):
    return np.column_stack([growth.A_MEAN + growth.A_SD * rng.standard_normal(n),
                            growth.K_MEDIAN * np.exp(growth.K_LOGSD * rng.standard_normal(n)),
                            MU_T0 + SD_T0 * rng.standard_normal(n)])


def log_information(theta):
    """Information per grid date for (A, log k, t0), as 6 unique elements."""
    A, k, t0 = theta.T[..., None]
    J = growth.jacobian(GRID, A, k, t0) * np.stack([np.ones_like(k), k, np.ones_like(k)], -1)
    M = J[..., :, None] * J[..., None, :] / growth.NOISE_SD**2
    return M[..., _I3[0], _I3[1]]


def expected_logdet(theta, visited, futures):
    """Posterior-expected log det for every candidate set of future dates."""
    info = log_information(theta)  # particles x dates x 6
    prior = np.diag([1 / growth.A_SD**2, 1 / growth.K_LOGSD**2, 1 / SD_T0**2])[_I3]
    base = info[:, visited].sum(1) + prior
    H = growth.incidence(GRID[futures], GRID)
    a, b, c, d, e, f = np.moveaxis(H @ info + base[:, None, :], -1, 0)
    det = a * (d * f - e * e) - b * (b * f - c * e) + c * (b * e - c * d)
    return np.log(det).mean(0)


def futures_after(last, n):
    """Index sets of n later grid dates."""
    from itertools import combinations
    return np.array(list(combinations(range(last + 1, len(GRID)), n)), dtype=int)


class ParticlePosterior:
    """Importance weights over a fixed set of prior particles."""

    def __init__(self, theta):
        self.theta = theta
        self.curves = growth.logistic(GRID, *theta.T[..., None])
        self.logw = np.zeros(len(theta))

    def update(self, date_index, y):
        self.logw -= 0.5 * ((y - self.curves[:, date_index]) / growth.NOISE_SD) ** 2

    @property
    def weights(self):
        w = np.exp(self.logw - self.logw.max())
        return w / w.sum()

    def mean_sd_t0(self):
        w, t0 = self.weights, self.theta[:, 2]
        m = w @ t0
        return m, np.sqrt(w @ (t0 - m) ** 2)

    def sample(self, rng, n):
        return self.theta[rng.choice(len(self.theta), n, p=self.weights)]


def next_date(theta, visited):
    """First date of the best remaining schedule (receding horizon)."""
    futures = futures_after(visited[-1] if visited else -1, N_VISITS - len(visited))
    return int(futures[expected_logdet(theta, visited, futures).argmax(), 0])


def adaptive_visits(rng, observe, post, first, n_design):
    visited = [first]
    post.update(first, observe(first))
    while len(visited) < N_VISITS:
        d = next_date(post.sample(rng, n_design), visited)
        post.update(d, observe(d))
        visited.append(d)
    return visited


def run(seed=SEED, n_plots=2000, n_particles=20000, n_design=150):
    rng = np.random.default_rng(seed)
    particles, design_draws = draw_prior(rng, n_particles), draw_prior(rng, 600)
    all4 = futures_after(-1, N_VISITS)
    value = np.zeros(len(all4))
    for chunk in np.array_split(design_draws, 20):
        value += expected_logdet(chunk, [], all4) * len(chunk) / len(design_draws)
    static_d = GRID[all4[value.argmax()]]
    policies = {**STATIC, "Static Bayesian D-optimal": tuple(static_d)}
    first = int(all4[value.argmax(), 0])

    truth = draw_prior(rng, n_plots)
    noise = growth.NOISE_SD * rng.standard_normal((n_plots, len(GRID)))
    y = growth.logistic(GRID, *truth.T[..., None]) + noise
    names = [*policies, "Adaptive receding-horizon"]
    err = np.zeros((len(names), n_plots))
    visits = np.zeros((n_plots, N_VISITS))
    template, ess = ParticlePosterior(particles), []
    for p in range(n_plots):
        for q, name in enumerate(names):
            template.logw = np.zeros(n_particles)
            if name in policies:
                for d in np.searchsorted(GRID, policies[name]):
                    template.update(d, y[p, d])
            else:
                chosen = adaptive_visits(rng, lambda d: y[p, d], template, first, n_design)
                visits[p] = GRID[chosen]
                ess.append(1 / (template.weights**2).sum())
            err[q, p] = template.mean_sd_t0()[0] - truth[p, 2]

    atypical = np.abs(truth[:, 2] - MU_T0) > ATYPICAL
    rows = []
    for q, name in enumerate(names):
        e2 = err[q] ** 2
        dates = " ".join(f"{d:.0f}" for d in policies[name]) if name in policies else "varies"
        diff = err[-1] ** 2 - e2
        rows.append({"policy": name, "dates": dates, "rmse_all": np.sqrt(e2.mean()),
                     "rmse_typical": np.sqrt(e2[~atypical].mean()),
                     "rmse_atypical": np.sqrt(e2[atypical].mean()),
                     "mse_diff_adaptive": diff.mean(),
                     "mse_diff_se": diff.std(ddof=1) / np.sqrt(n_plots)})
    return Result("2b", dict(seed=seed, n_plots=n_plots, n_particles=n_particles,
                             n_design=n_design, share_atypical=round(float(atypical.mean()), 3),
                             median_ess=round(float(np.median(ess)))),
                  {"rmse": pd.DataFrame(rows)},
                  {"errors": err, "truth": truth, "visits": visits, "names": np.array(names)})
