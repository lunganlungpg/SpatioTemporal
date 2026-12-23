"""Example 2D. A flight policy trained to imitate a clairvoyant scheduler.

Genotypes share a random season shift. In simulated seasons the best next flight
date can be computed because the true curves are known; gradient boosting learns
to predict the waiting time to it from what an experimenter would have seen.
Training states are aggregated over rounds flown under the current policy.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

from .. import SEED, growth
from ..output import Result

N_GEN, N_PLOTS, N_FLIGHTS, MIN_GAP, FIRST = 6, 4, 5, 10, 35.0
MU_T0 = np.linspace(50.0, 75.0, N_GEN)
SHIFT_SD, DEV_SD = 10.0, 4.0
SD_T0 = float(np.hypot(SHIFT_SD, DEV_SD))
GRID = np.arange(20.0, 141.0, 5.0)
STATIC = (35.0, 55.0, 70.0, 90.0, 140.0)
MEAN_SD = growth.NOISE_SD / np.sqrt(N_PLOTS)
QUICK = {"rounds": 3, "seasons_per_round": 40, "n_test": 30}
_completions = {}


def completions(last, n):
    """Admissible sets of n flights after `last`, with their incidence matrix."""
    key = (last, n)
    if key not in _completions:
        S = growth.enumerate_schedules(GRID[GRID >= last + MIN_GAP], n, MIN_GAP)
        _completions[key] = S, growth.incidence(S, GRID)
    return _completions[key]


class Season:
    """True curves of one season and the canopy-cover image of every grid date."""

    def __init__(self, rng):
        self.shift = SHIFT_SD * rng.standard_normal()
        self.t0 = MU_T0 + self.shift + DEV_SD * rng.standard_normal(N_GEN)
        self.k = growth.K_MEDIAN * np.exp(growth.K_LOGSD * rng.standard_normal(N_GEN))
        self.A = growth.A_MEAN + growth.A_SD * rng.standard_normal(N_GEN)
        self.info = information(self.A, self.k, self.t0)
        curves = growth.logistic(GRID, self.A[:, None], self.k[:, None], self.t0[:, None])
        self.means = curves + MEAN_SD * rng.standard_normal(curves.shape)

    def seen(self, dates):
        return self.means[:, np.searchsorted(GRID, dates)]


def information(A, k, t0):
    return growth.date_information(GRID, A[:, None], k[:, None], t0[:, None], N_PLOTS)


def average_variance(info, done, H):
    """Variance of t0 averaged over genotypes for each set of further flights."""
    base = info[:, np.searchsorted(GRID, done)].sum(1)
    M = np.einsum("sd,gde->gse", H, info.reshape(N_GEN, len(GRID), 9))
    M = M.reshape(N_GEN, len(H), 3, 3) + base[:, None] + 1e-10 * np.eye(3)
    return growth.var_t0(M).mean(0)


def best_next(info, done):
    """Next date of the best completion given the information of every date."""
    S, H = completions(done[-1], N_FLIGHTS - len(done))
    return float(S[average_variance(info, done, H).argmin(), 0])


def record(season, done):
    """What the experimenter has at a decision: 4 schedule and 12 canopy features."""
    y = season.seen(done)
    prev, y_prev = (done[-2], y[:, -2]) if len(done) > 1 else (0.0, np.zeros(N_GEN))
    state = [N_FLIGHTS - len(done), done[-1], prev, len(done) > 1]
    return np.concatenate([state, y[:, -1], y_prev])


def snap(done, wait):
    """Nearest grid date that leaves room for the remaining flights."""
    left = N_FLIGHTS - len(done)
    ok = GRID[(GRID >= done[-1] + MIN_GAP) & (GRID <= GRID[-1] - MIN_GAP * (left - 1))]
    return float(ok[np.abs(ok - done[-1] - wait).argmin()])


def clairvoyant(season, done):
    return best_next(season.info, done)


def plug_in(season, done):
    """Refit every curve with the season prior, then optimise the rest."""
    est = growth.fit_logistic(done, season.seen(done), prior=(MU_T0, SD_T0), noise_sd=MEAN_SD)
    return best_next(information(*est.T), done)


def imitation(model):
    return lambda season, done: snap(done, model.predict(record(season, done)[None])[0])


def fly(season, policy, log=None):
    """Fly one season; if `log` is given, add (record, clairvoyant wait) pairs."""
    done = [FIRST]
    while len(done) < N_FLIGHTS:
        if log is not None:
            log.append((record(season, done), clairvoyant(season, done) - done[-1]))
        done.append(policy(season, done))
    return done


def jittered(rng):
    """Behaviour policy of the first round: the static schedule moved by <= 10 days."""
    while True:
        later = np.array(STATIC[1:]) + rng.choice([-10, -5, 0, 5, 10], 4)
        plan = [FIRST, *later]
        if np.diff(plan).min() >= MIN_GAP and plan[-1] <= GRID[-1]:
            return lambda season, done: float(plan[len(done)])


def train(rng, rounds, seasons_per_round):
    log, model = [], None
    for r in range(rounds):
        for _ in range(seasons_per_round):
            fly(Season(rng), jittered(rng) if r == 0 else imitation(model), log)
        X, y = np.array([a for a, _ in log]), np.array([b for _, b in log])
        model = GradientBoostingRegressor(n_estimators=300, max_depth=5, subsample=0.5,
                                          learning_rate=0.05,
                                          random_state=int(rng.integers(2**31))).fit(X, y)
    return model, len(log)


def squared_errors(season, dates):
    """Mean squared error of the genotype t0 contrasts after unpenalised fits."""
    e = growth.fit_logistic(dates, season.seen(dates))[:, 2] - season.t0
    i, j = np.triu_indices(N_GEN, 1)
    return float(((e[i] - e[j]) ** 2).mean())


def run(seed=SEED, rounds=3, seasons_per_round=1200, n_test=1000):
    rng = np.random.default_rng(seed)
    model, n_decisions = train(rng, rounds, seasons_per_round)
    policies = {"Static Bayesian L-optimal": lambda s, d: STATIC[len(d)],
                "Plug-in adaptive": plug_in, "Imitation policy": imitation(model),
                "Clairvoyant (not attainable)": clairvoyant}
    S_all = growth.enumerate_schedules(GRID, N_FLIGHTS, MIN_GAP)
    H_all = growth.incidence(S_all, GRID)
    eff, sq = np.zeros((2, len(policies), n_test))
    dates = np.zeros((len(policies), n_test, N_FLIGHTS))
    shift = np.zeros(n_test)
    for s in range(n_test):
        season = Season(rng)
        shift[s] = season.shift
        best = average_variance(season.info, [], H_all).min()
        for p, policy in enumerate(policies.values()):
            flown = fly(season, policy)
            dates[p, s] = flown
            eff[p, s] = best / average_variance(season.info, flown, np.zeros((1, len(GRID))))[0]
            sq[p, s] = squared_errors(season, flown)
    atypical = np.abs(shift) > SHIFT_SD
    rows = []
    for p, name in enumerate(policies):
        d = sq[p] - sq[0]
        rows.append({"policy": name, "efficiency": eff[p].mean(),
                     "efficiency_atypical": eff[p, atypical].mean(),
                     "rmse": np.sqrt(sq[p].mean()),
                     "rmse_atypical": np.sqrt(sq[p, atypical].mean()),
                     "mse_minus_static": d.mean(), "mse_diff_se": d.std(ddof=1) / np.sqrt(n_test)})
    d = eff[2] - eff[1]
    versus = pd.DataFrame([{"comparison": "imitation - plug-in", "efficiency_difference": d.mean(),
                            "efficiency_se": d.std(ddof=1) / np.sqrt(n_test),
                            "mse_difference": (sq[2] - sq[1]).mean(),
                            "mse_se": (sq[2] - sq[1]).std(ddof=1) / np.sqrt(n_test)}])
    return Result("2d", dict(seed=seed, rounds=rounds, seasons_per_round=seasons_per_round,
                             n_test=n_test, training_decisions=n_decisions,
                             share_atypical=round(float(atypical.mean()), 3)),
                  {"policies": pd.DataFrame(rows), "imitation_vs_plugin": versus},
                  {"efficiency": eff, "sq_error": sq, "shift": shift, "dates": dates,
                   "names": np.array(list(policies))})
