"""Example 3D. Analysis rules trained on simulations of the planned trial.

Trials on the layout of Example 3A are simulated from three error structures.
Nineteen diagnostics of three REML fits feed three learned rules: the critical
value of a 95 % interval, the model to report, and the name of the structure.
"""

from functools import partial

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor

from .. import SEED
from .. import covariance as cov
from .. import layout as lay
from ..output import Result
from ..parallel import replicate
from ..reml import contrast_summary
from .ex3a import (
    BLOCK,
    DF_RCBD,
    MODELS,
    N_BLOCKS,
    N_DATES,
    N_GEN,
    N_PAIRS,
    N,
    build_m2,
    build_m3,
    build_m4,
    contrasts,
    design,
    fit_models,
)

NAMES = ["M2", "M3", "M4"]
FAMILIES = ["plot effect only", "separable", "non-separable"]
DIAGNOSTICS = [
    "dAIC M2", "dAIC M3", "dAIC M4", "M3 rho row", "M3 rho col", "M3 rho time", "M3 nugget share",
    "SE M2", "SE M3", "SE M4", "SE ratio M2/M3", "SE ratio M3/M4", "M4 rho row", "M4 rho col",
    "M4 rho time", "M4 persistent share", "M4 date share", "M4 plot share", "correlations at bound"]
BOUND = 0.98
QUICK = {"n_train": 30, "n_test": 12}


def draw_covariance(rng, family):
    """True covariance with parameters from wide uniform ranges."""
    def u(a, b, size=None):
        return rng.uniform(a, b, size)

    if family == 0:
        return build_m2([u(0.1, 1.0), u(0.1, 0.8)])
    if family == 1:
        return build_m3(np.array([*u(0.1, 0.8, 3), *u(0.05, 0.9, N_DATES), u(0.05, 0.5)]))
    # the date-specific field grows over the season
    return build_m4([*u(0.1, 0.8, 2), u(0.1, 1.0), *u(0.1, 0.8, 2),
                     *np.sort(u(0.05, 0.9, N_DATES)), u(0.1, 0.8), u(0.1, 0.8), u(0.05, 0.5)])


def diagnostics(fits, se):
    p3, p4 = fits["M3"]["params"], fits["M4"]["params"]
    aic = np.array([fits[m]["aic"] for m in NAMES])
    date4 = p4[5:9].mean()
    total = p4[2] + date4 + p4[10] + p4[11]
    at_bound = (np.abs(p3[:3]) > BOUND).sum() + (np.abs(p4[[0, 1, 3, 4, 9]]) > BOUND).sum()
    return np.array([*(aic - aic.min()), *p3[:3], p3[7] / (p3[3:7].mean() + p3[7]), *se,
                     se[0] / se[1], se[1] / se[2], p4[0], p4[1], p4[9], p4[2] / total,
                     date4 / total, p4[10] / total, at_bound])


def _trial(rng, X):
    family = int(rng.integers(3))
    y = cov.draw(rng, draw_covariance(rng, family))
    fits = fit_models(y, X, NAMES)
    est, var = np.moveaxis(np.array([contrast_summary(fits[m], contrasts()[0]) for m in NAMES]),
                           1, 0)
    aic = np.array([fits[m]["aic"] for m in NAMES])
    n_par = np.array([len(MODELS[m][1]) for m in NAMES])
    bic = aic + n_par * (np.log(N - X.shape[1]) - 2)
    return (family, diagnostics(fits, np.sqrt(var).mean(1)), aic, bic, est, np.sqrt(var),
            [fits[m]["converged"] for m in NAMES])


def learned_critical_value(D, z, seed):
    """0.95 quantile of |z| given the diagnostics, rescaled on held-out trials."""
    split = int(0.8 * len(D))
    model = GradientBoostingRegressor(loss="quantile", alpha=0.95, n_estimators=150, max_depth=2,
                                      learning_rate=0.05, subsample=0.5, min_samples_leaf=300,
                                      random_state=seed)
    model.fit(np.repeat(D[:split], z.shape[1], axis=0), z[:split].ravel())
    scale = np.quantile(z[split:] / model.predict(D[split:])[:, None], 0.95)
    return lambda new: scale * model.predict(new)


def run(seed=SEED, n_train=1000, n_test=400):
    rng = np.random.default_rng(seed)
    X = design(lay.random_rcbd(rng, N_GEN, BLOCK, N_BLOCKS))
    trials = replicate(partial(_trial, X=X), seed, n_train + n_test)
    family, D, aic, bic, est, se, ok = (np.array(v) for v in zip(*trials))
    tr, te = slice(0, n_train), slice(n_train, None)
    i = np.arange(len(family))
    by_aic, by_bic = aic.argmin(1), bic.argmin(1)
    z, se_aic = np.abs(est[i, by_aic]) / se[i, by_aic], se[i, by_aic]

    # (a) critical value
    constant = np.quantile(z[tr], 0.95)
    learned = learned_critical_value(D[tr], z[tr], seed)(D[te])
    t_crit = stats.t.ppf(0.975, DF_RCBD)
    rules = {"Wald, 1.96": 1.96, f"t with {DF_RCBD} d.f., {t_crit:.2f}": t_crit,
             f"One simulated constant, {constant:.2f}": constant,
             f"Learned from the diagnostics, {learned.min():.2f} to {learned.max():.2f}": learned}
    rows = []
    for name, c in rules.items():
        c = np.broadcast_to(c, n_test)[:, None]
        inside = (z[te] <= c).mean(1)
        rows.append({"rule": name, "coverage": inside.mean(),
                     "coverage_se": inside.std(ddof=1) / np.sqrt(n_test),
                     **{f: inside[family[te] == g].mean() for g, f in enumerate(FAMILIES)},
                     "half_width": (c * se_aic[te]).mean()})
    intervals = pd.DataFrame(rows)

    # (b) model to report
    sq = (est**2).mean(2)
    predicted = np.column_stack([
        GradientBoostingRegressor(n_estimators=150, max_depth=2, learning_rate=0.05, subsample=0.5,
                                  random_state=seed + m).fit(D[tr], sq[tr, m]).predict(D[te])
        for m in range(3)])
    j = np.arange(n_test)
    clf = GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                                     subsample=0.5, random_state=seed).fit(D[tr], family[tr])
    named = clf.predict(D[te])
    choices = {"AIC": by_aic[te], "BIC": by_bic[te], "Learned model choice": predicted.argmin(1),
               "Classifier's structure": named}
    ref = sq[te][j, by_aic[te]]
    report = pd.DataFrame([{"rule": k, "mse": sq[te][j, c].mean(),
                            "minus_aic": (sq[te][j, c] - ref).mean(),
                            "se": (sq[te][j, c] - ref).std(ddof=1) / np.sqrt(n_test)}
                           for k, c in choices.items()])

    # (c) error structure
    truth, rows = family[te], []
    confusion = {}
    for k, c in [("AIC", by_aic[te]), ("BIC", by_bic[te]), ("Classifier (Example 3D)", named)]:
        rows.append({"rule": k, "all": (c == truth).mean(),
                     **{f: (c[truth == g] == g).mean() for g, f in enumerate(FAMILIES)}})
        confusion[k.split()[0].lower()] = np.array(
            [[((truth == a) & (c == b)).sum() for b in range(3)] for a in range(3)])
    aic_right, clf_right = by_aic[te] == truth, named == truth
    settings = dict(seed=seed, n_train=n_train, n_test=n_test,
                    test_trials_by_family="/".join(map(str, np.bincount(truth, minlength=3))),
                    classifier_right_aic_wrong=int((clf_right & ~aic_right).sum()),
                    classifier_wrong_aic_right=int((~clf_right & aic_right).sum()),
                    converged_M2_M3_M4="/".join(f"{v:.3f}" for v in ok.mean(0)))
    assert est.shape[2] == N_PAIRS
    return Result("3d", settings, {"intervals": intervals, "model_choice": report,
                                   "structure": pd.DataFrame(rows)},
                  {"family": family, "diagnostics": D, "aic": aic, "z": z, "se": se_aic,
                   "learned_crit": learned, "importance": clf.feature_importances_,
                   **{f"confusion_{k}": v for k, v in confusion.items()}})
