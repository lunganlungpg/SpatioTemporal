"""Example 1C. Nitrogen-rate placement in an on-farm trial with management zones.

An irregular 142-plot field is split into three zones by k-means on EC and
elevation. Rates are placed to minimise the prior-averaged delta-method variance
of each zone's economic optimum N rate (EONR). Because the criterion is linear
in the GLS covariance, the prior enters only through W_z = E[g g'], with g the
gradient of the EONR.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from .. import SEED
from .. import covariance as cov
from ..output import Result

ROWS, COLS = 10, 16
RATES = np.array([0, 40, 80, 120, 160, 200], dtype=float)
PRICE_RATIO = 0.006  # t grain per kg N
EONR = np.array([95.0, 100.0, 145.0])
B2 = np.array([-1.0e-4, -1.5e-4, -0.9e-4])
B1 = PRICE_RATIO - 2 * B2 * EONR
B0 = np.array([3.5, 4.0, 4.5])
CV_B1, CV_B2 = 0.10, 0.15
VAR_AR, VAR_NUGGET, RHO_R, RHO_C = 0.25, 0.15, 0.5, 0.6
MIN_PER_RATE = 4
QUICK = {"n_random": 5, "n_sim": 60, "restarts": 1, "patience": 400}


def field_mask():
    """10 x 16 grid without a pond corner (10 plots) and a headland (8 plots)."""
    r, c = np.divmod(np.arange(ROWS * COLS), COLS)
    return ~((r + c < 4) | ((r == ROWS - 1) & (c >= COLS // 2)))


MASK = field_mask()
N = int(MASK.sum())


def delineate(rng, min_size=40):
    """Three zones from EC and elevation, numbered by increasing EC.

    Fields are redrawn until every zone has at least `min_size` plots.
    """
    S = cov.rbf_corr(ROWS, COLS, 3.5)
    while True:
        ec, elev, zone = _draw_zones(rng, S)
        if np.bincount(zone).min() >= min_size:
            return ec, elev, zone


def _draw_zones(rng, S):
    ec = cov.standardize(cov.draw(rng, S))[MASK]
    elev = cov.standardize(cov.draw(rng, S))[MASK]
    km = KMeans(3, n_init=20, random_state=0).fit(np.column_stack([ec, elev]))
    rank = np.argsort(np.argsort(km.cluster_centers_[:, 0]))
    return ec, elev, rank[km.labels_]


def design_matrix(rate, zone):
    """Zone-specific quadratic in x = rate / 100 (nine columns)."""
    x = rate / 100
    Q = np.column_stack([np.ones(len(x)), x, x**2])
    X = np.zeros((len(x), 9))
    for z in range(3):
        X[zone == z, 3 * z:3 * z + 3] = Q[zone == z]
    return X


def draw_response(rng, n):
    b1 = B1 * (1 + CV_B1 * rng.standard_normal((n, 3)))
    b2 = B2 * np.clip(1 + CV_B2 * rng.standard_normal((n, 3)), 0.4, None)
    return b1 * 100, b2 * 1e4  # per unit of x


def eonr(b1, b2):
    """Economic optimum in kg/ha from coefficients on the x = rate/100 scale."""
    return 100 * (100 * PRICE_RATIO - b1) / (2 * b2)


def gradient_moments(b1, b2):
    """W_z = E[g g'] for each zone, g = d EONR / d(b0, b1, b2)."""
    g = np.stack([0 * b1, -50 / b2, -50 * (100 * PRICE_RATIO - b1) / b2**2], axis=-1)
    return np.einsum("nzi,nzj->zij", g, g) / len(b1)


def zone_variances(rate, zone, V_inv, W):
    X = design_matrix(rate, zone)
    M = X.T @ V_inv @ X
    if np.linalg.cond(M) > 1e10:
        return np.full(3, np.inf)
    K = np.linalg.inv(M)
    return np.array([np.sum(W[z] * K[3 * z:3 * z + 3, 3 * z:3 * z + 3]) for z in range(3)])


def optimise(rng, rate, zone, V_inv, W, free=False, min_rates=0, patience=4000):
    """Exchange search: swap two plots' rates and, if `free`, change one rate."""
    rate = rate.copy()
    best = zone_variances(rate, zone, V_inv, W).mean()
    rejected = 0
    while rejected < patience:
        new = rate.copy()
        if free and rng.random() < 0.5:
            new[rng.integers(N)] = rng.choice(RATES)
        else:
            i, j = rng.integers(N, size=2)
            new[i], new[j] = new[j], new[i]
        value = np.inf
        if not np.array_equal(new, rate) and (not min_rates or _enough(new, zone, min_rates)):
            value = zone_variances(new, zone, V_inv, W).mean()
        if value < best - 1e-9:
            rate, best, rejected = new, value, 0
        else:
            rejected += 1
    return rate


def _enough(rate, zone, min_rates):
    return all((np.array([(rate[zone == z] == r).sum() for r in RATES])
                >= MIN_PER_RATE).sum() >= min_rates for z in range(3))


def equal_rates(rng, n):
    return rng.permutation(np.resize(RATES, n))


def simulate_eonr(rng, rate, zone, V, V_inv, n_sim):
    """Errors of the GLS estimate of each zone's EONR (estimate kept in 0-200)."""
    X = design_matrix(rate, zone)
    H = np.linalg.solve(X.T @ V_inv @ X, X.T @ V_inv)
    b1, b2 = draw_response(rng, n_sim)
    beta = np.stack([np.tile(B0, (n_sim, 1)), b1, b2], axis=-1).reshape(n_sim, 9)
    est = (beta @ X.T + cov.draw(rng, V, n_sim)) @ H.T
    e1, e2 = est[:, 1::3], est[:, 2::3]
    grid = np.linspace(0, 2, 401)
    profit = e1[..., None] * grid + e2[..., None] * grid**2 - 100 * PRICE_RATIO * grid
    return 100 * grid[profit.argmax(-1)] - np.clip(eonr(b1, b2), 0, 200)


def run(seed=SEED, n_random=50, n_sim=4000, restarts=3, patience=4000, n_draws=400):
    rng = np.random.default_rng(seed)
    ec, elev, zone = delineate(rng)
    V = (VAR_AR * cov.spatial_ar1(ROWS, COLS, RHO_R, RHO_C)
         + VAR_NUGGET * np.eye(ROWS * COLS))[np.ix_(MASK, MASK)]
    V_inv = np.linalg.inv(V)
    W = gradient_moments(*draw_response(rng, n_draws))

    def stratified():
        rate = np.empty(N)
        for z in range(3):
            rate[zone == z] = equal_rates(rng, (zone == z).sum())
        return rate

    def best_of(start, **kw):
        runs = [optimise(rng, start(), zone, V_inv, W, patience=patience, **kw)
                for _ in range(restarts)]
        return min(runs, key=lambda d: zone_variances(d, zone, V_inv, W).mean())

    col = np.divmod(np.arange(ROWS * COLS), COLS)[1][MASK]
    placed = best_of(stratified)
    designs = {
        "Strip trial (one rate per column)": [RATES[col % 6]],
        "Completely randomized": [equal_rates(rng, N) for _ in range(n_random)],
        "Zone-stratified randomized": [stratified() for _ in range(n_random)],
        "Optimized placement, equal replication": [placed],
        "Optimized placement and rates, >= 4 rates per zone":
            [best_of(stratified, free=True, min_rates=4)],
        "Optimized placement and rates, unconstrained": [best_of(lambda: placed, free=True)],
    }
    rows, freq = [], []
    for name, group in designs.items():
        var = np.array([zone_variances(d, zone, V_inv, W) for d in group])
        m = max(n_sim // len(group), 1)
        err = np.vstack([simulate_eonr(rng, d, zone, V, V_inv, m) for d in group])
        rmse = np.sqrt((err**2).mean(0))
        rows.append({"design": name, "mean_var_eonr": var.mean(), "rmse_low_ec": rmse[0],
                     "rmse_mid_ec": rmse[1], "rmse_high_ec": rmse[2]})
        for z in range(3):
            freq.append({"design": name, "zone": ["low EC", "mid EC", "high EC"][z],
                         **{f"{int(r)}": int((group[0][zone == z] == r).sum()) for r in RATES}})
    arrays = {"mask": MASK, "zone": zone, "ec": ec, "elev": elev,
              "rate_stratified": designs["Zone-stratified randomized"][0],
              "rate_placed": placed,
              "rate_constrained": designs[
                  "Optimized placement and rates, >= 4 rates per zone"][0],
              "rate_free": designs["Optimized placement and rates, unconstrained"][0]}
    settings = dict(seed=seed, n_random=n_random, n_sim=n_sim, restarts=restarts,
                    patience=patience, n_draws=n_draws,
                    zone_sizes="/".join(map(str, np.bincount(zone))))
    return Result("1c", settings, {"eonr": pd.DataFrame(rows), "rates": pd.DataFrame(freq)},
                  arrays)
