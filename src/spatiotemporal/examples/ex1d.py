"""Example 1D. A balancing score learned from how other fields repeat themselves.

The trial is that of Example 1A. A gradient-boosting model is trained on a
library of other fields, each with two consecutive seasons, to predict the
second season's plot effect from features of the first. Its prediction on a new
field is the balancing score. Seasons differ by an AR1 x AR1 pattern of variance
0.3 (calm) or 1.0 (rough) that does not return.

The persistent fertility of a field is its own quadratic response to EC and
elevation plus a patch at a random place. A sensitivity run adds a smooth
surface that the covariates do not explain (share SMOOTH_SHARE of the variance
before standardization).
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

from .. import SEED
from .. import covariance as cov
from .. import layout as lay
from ..output import Result, mean_se
from .ex1a import (
    BLOCK,
    COLS,
    N_BLOCKS,
    N_TREAT,
    RHO_C,
    RHO_R,
    ROWS,
    VAR_NOISE,
    N,
    fit_surrogate,
    patch,
    smooth_covariate,
)

SCENARIOS = {"calm": 0.3, "rough": 1.0}
FEATURES = ["yield", "yield 3x3", "yield 5x5", "row mean", "column mean", "covariate fit",
            "remainder", "remainder 3x3", "remainder 5x5", "EC", "elevation"]
SCORES = {"random": "Random RCBD", "last": "Last season's map, unsmoothed",
          "gp": "GP trend map (Example 1A)",
          "nolib": "Covariate fit + smoothed remainder (no library)",
          "learned": "Learned score (Example 1D)",
          "transfer": "Learned score, library from the other scenario",
          "oracle": "True fertility (not attainable)"}
SMOOTH_SHARE = 0.6
QUICK = {"n_library": 10, "n_test": 3}


def _smoother(k):
    """Row-normalised k x k neighbourhood-mean operator (truncated at edges)."""
    r, c = cov.plot_coordinates(ROWS, COLS)
    near = ((np.abs(r[:, None] - r) <= k // 2) & (np.abs(c[:, None] - c) <= k // 2)) * 1.0
    return near / near.sum(1, keepdims=True)


S3, S5 = _smoother(3), _smoother(5)


def covariate_basis(ec, elev):
    return np.column_stack([np.ones(N), ec, elev, ec**2, elev**2, ec * elev])


def season_covariance(var_season):
    return var_season * cov.spatial_ar1(ROWS, COLS, RHO_R, RHO_C) + VAR_NOISE * np.eye(N)


def generate_field(rng, V, smooth=0.0):
    """A field with its own covariate response, a patch and optionally a smooth surface."""
    ec, elev = smooth_covariate(rng), smooth_covariate(rng)
    response = cov.standardize(covariate_basis(ec, elev)[:, 1:] @ rng.standard_normal(5))
    if smooth > 0:
        surface = cov.draw(rng, cov.rbf_corr(ROWS, COLS, 3.0))
        response = np.sqrt(1 - smooth) * response + np.sqrt(smooth) * surface
    persistent = cov.standardize(response - rng.uniform(0.5, 1.5) * patch(rng))
    y1, y2 = persistent + cov.draw(rng, V, 2)
    return {"ec": ec, "elev": elev, "persistent": persistent, "y1": y1, "y2": y2}


def features(field):
    y = field["y1"]
    B = covariate_basis(field["ec"], field["elev"])
    fit = B @ np.linalg.lstsq(B, y, rcond=None)[0]
    rem = y - fit
    g = y.reshape(ROWS, COLS)
    return np.column_stack([y, S3 @ y, S5 @ y, np.repeat(g.mean(1), COLS),
                            np.tile(g.mean(0), ROWS), fit, rem, S3 @ rem, S5 @ rem,
                            field["ec"], field["elev"]])


def train(rng, n_library, V, smooth=0.0):
    lib = [generate_field(rng, V, smooth) for _ in range(n_library)]
    F, y = np.vstack([features(f) for f in lib]), np.concatenate([f["y2"] for f in lib])
    model = GradientBoostingRegressor(n_estimators=300, max_depth=4, learning_rate=0.05,
                                      subsample=0.5, random_state=int(rng.integers(2**31)))
    model.fit(F, y)
    # linear summary: how much of each component of last season's map returns
    Z = np.column_stack([np.ones(len(y)), F[:, 5], F[:, 6], F[:, 7]])
    return model, np.linalg.lstsq(Z, y, rcond=None)[0][1:]


def compare(rng, trained, covs, n_test, n_random, smooth=0.0):
    """Errors of every balancing score on new fields, for both kinds of season."""
    C = lay.contrast_matrix(N_BLOCKS, N_TREAT)
    rows, paired, arrays = [], [], {}
    for scen, V in covs.items():
        other = "rough" if scen == "calm" else "calm"
        err, corr = {k: [] for k in SCORES}, {k: [] for k in SCORES}
        for f in range(n_test):
            field = generate_field(rng, V, smooth)
            truth, F = field["persistent"], features(field)
            score = {"last": field["y1"], "nolib": F[:, 5] + F[:, 7],
                     "gp": fit_surrogate(field["ec"], field["elev"], field["y1"])[0],
                     "learned": trained[scen][0].predict(F),
                     "transfer": trained[other][0].predict(F), "oracle": truth}

            def error(t):
                return lay.ese(lay.rcbd_X(BLOCK, t, N_BLOCKS, N_TREAT), C, V, truth)

            err["random"].append(np.mean([error(lay.random_rcbd(rng, N_TREAT, BLOCK, N_BLOCKS))
                                          for _ in range(n_random)]))
            for k, s in score.items():
                err[k].append(error(lay.balance_on_score(rng, s, N_TREAT, BLOCK, N_BLOCKS)))
                corr[k].append(np.corrcoef(s, truth)[0, 1])
            if f == 0:
                arrays.update({f"{scen}_{k}": v for k, v in score.items()})
        for k, label in SCORES.items():
            m, se = mean_se(err[k])
            rows.append({"scenario": scen, "score": label, "mse": m, "se": se,
                         "corr_with_truth": np.mean(corr[k]) if corr[k] else np.nan})
            arrays[f"{scen}_err_{k}"] = np.array(err[k])
        for ref in ("gp", "nolib"):
            d = np.array(err["learned"]) - np.array(err[ref])
            m, se = mean_se(d)
            paired.append({"scenario": scen, "comparison": f"learned - {ref}", "difference": m,
                           "se": se, "fields_better": int((d < 0).sum()), "fields": n_test})
    return pd.DataFrame(rows), pd.DataFrame(paired), arrays


def run(seed=SEED, n_library=100, n_test=100, n_random=20):
    covs = {s: season_covariance(v) for s, v in SCENARIOS.items()}
    tables, arrays, weights = {}, {}, []
    for smooth, suffix in [(0.0, ""), (SMOOTH_SHARE, "_smooth_surface")]:
        rng = np.random.default_rng(seed)
        trained = {s: train(rng, n_library, V, smooth) for s, V in covs.items()}
        mse, paired, found = compare(rng, trained, covs, n_test, n_random, smooth)
        tables[f"mse{suffix}"], tables[f"paired{suffix}"] = mse, paired
        for scen, (model, w) in trained.items():
            weights.append({"fields": "with smooth surface" if smooth else "main",
                            "scenario": scen, "covariate_fit": w[0], "own_remainder": w[1],
                            "remainder_3x3": w[2]})
            found[f"{scen}_importance"] = model.feature_importances_
        if not smooth:
            arrays = found
    tables["persistence_weights"] = pd.DataFrame(weights)
    return Result("1d", dict(seed=seed, n_library=n_library, n_test=n_test, n_random=n_random),
                  tables, arrays)
