"""Logistic canopy-cover curve, its Fisher information, and curve fitting."""

import itertools

import numpy as np

NOISE_SD = 0.05
A_MEAN, A_SD = 0.95, 0.05
K_MEDIAN, K_LOGSD = 0.08, 0.3


def logistic(t, A, k, t0):
    """Canopy cover A / (1 + exp(-k (t - t0))); t0 is the time to half of A."""
    return A / (1.0 + np.exp(-k * (np.asarray(t, dtype=float) - t0)))


def jacobian(t, A, k, t0):
    """Derivatives with respect to (A, k, t0); parameters broadcast against t."""
    u = np.asarray(t, dtype=float) - t0
    p = 1.0 / (1.0 + np.exp(-k * u))
    q = p * (1.0 - p)
    return np.stack(np.broadcast_arrays(p, A * u * q, -A * k * q), axis=-1)


def date_information(t, A, k, t0, n_plots=1, noise_sd=NOISE_SD):
    """Fisher information of one flight date, shape (..., n_dates, 3, 3)."""
    J = jacobian(t, A, k, t0)
    return n_plots * J[..., :, None] * J[..., None, :] / noise_sd**2


def prior_precision(k, sd_t0):
    """Prior precision of (A, k, t0) at a draw k (log-normal prior on k)."""
    k = np.asarray(k, dtype=float)
    P = np.zeros(k.shape + (3, 3))
    P[..., 0, 0] = 1 / A_SD**2
    P[..., 1, 1] = 1 / (K_LOGSD * k) ** 2
    P[..., 2, 2] = 1 / sd_t0**2
    return P


def var_t0(M):
    """(M^-1)[t0, t0] for a stack of symmetric 3 x 3 information matrices."""
    a, b, c = M[..., 0, 0], M[..., 0, 1], M[..., 0, 2]
    d, e, f = M[..., 1, 1], M[..., 1, 2], M[..., 2, 2]
    det = a * (d * f - e * e) - b * (b * f - c * e) + c * (b * e - c * d)
    return (a * d - b * b) / np.maximum(det, 1e-12)


def enumerate_schedules(grid, n_dates, min_gap):
    """All increasing choices of n_dates grid days at least min_gap apart."""
    return np.array([c for c in itertools.combinations(grid, n_dates)
                     if all(b - a >= min_gap for a, b in zip(c, c[1:]))], dtype=float)


def incidence(schedules, grid):
    """0/1 matrix: schedule (row) contains grid date (column)."""
    return (np.asarray(schedules)[:, :, None] == np.asarray(grid)[None, None, :]).any(1) * 1.0


_K = np.exp(np.linspace(np.log(0.012), np.log(0.45), 45))
_T0 = np.arange(20.0, 140.1, 1.5)
_KK, _TT = (g.ravel() for g in np.meshgrid(_K, _T0, indexing="ij"))
LOWER, UPPER = np.array([0.5, 0.01, 20.0]), np.array([1.2, 0.5, 140.0])


def fit_logistic(t, Y, prior=None, noise_sd=NOISE_SD, n_iter=25):
    """Least-squares (or MAP) logistic fits for many curves on the same dates.

    t : (m,) dates; Y : (n, m) canopy cover. `prior` = (mu_t0, sd_t0) switches to
    the MAP estimate under the package priors on A and k, with `noise_sd` the
    standard deviation of an element of Y.

    The amplitude enters linearly, so (k, t0) are searched over a full grid with
    the best amplitude at each node; the best node is polished by damped
    Gauss-Newton steps. No starting values are needed. Returns (n, 3).
    """
    t, Y = np.asarray(t, dtype=float), np.atleast_2d(Y)
    n = len(Y)
    F = 1.0 / (1.0 + np.exp(-_KK[:, None] * (t[None, :] - _TT[:, None])))
    FF, FY = (F**2).sum(1), Y @ F.T
    w = 1 / noise_sd**2 if prior is not None else 1.0
    if prior is not None:
        mu, sd = np.broadcast_to(prior[0], n), prior[1]
        A = (w * FY + A_MEAN / A_SD**2) / (w * FF + 1 / A_SD**2)
    else:
        A = FY / FF
    A = np.clip(A, LOWER[0], UPPER[0])
    cost = w * (A**2 * FF - 2 * A * FY)
    if prior is not None:
        cost += ((A - A_MEAN) / A_SD) ** 2 + (np.log(_KK / K_MEDIAN) / K_LOGSD) ** 2
        cost += ((_TT[None, :] - mu[:, None]) / sd) ** 2
    best = cost.argmin(1)
    theta = np.column_stack([A[np.arange(n), best], _KK[best], _TT[best]])

    def residuals(p):
        r = np.sqrt(w) * (logistic(t[None, :], p[:, :1], p[:, 1:2], p[:, 2:3]) - Y)
        J = np.sqrt(w) * jacobian(t[None, :], p[:, :1], p[:, 1:2], p[:, 2:3])
        if prior is not None:
            extra = np.column_stack([(p[:, 0] - A_MEAN) / A_SD,
                                     np.log(p[:, 1] / K_MEDIAN) / K_LOGSD, (p[:, 2] - mu) / sd])
            Je = np.zeros((n, 3, 3))
            Je[:, 0, 0], Je[:, 1, 1], Je[:, 2, 2] = 1 / A_SD, 1 / (K_LOGSD * p[:, 1]), 1 / sd
            r, J = np.hstack([r, extra]), np.concatenate([J, Je], axis=1)
        return r, J

    lam = np.full(n, 1e-3)
    r, J = residuals(theta)
    cost = (r**2).sum(1)
    for _ in range(n_iter):
        H = np.einsum("nmi,nmj->nij", J, J)
        g = np.einsum("nmi,nm->ni", J, r)
        D = np.einsum("nii->ni", H)[:, :, None] * np.eye(3)
        step = np.linalg.solve(H + lam[:, None, None] * D + 1e-12 * np.eye(3), g[..., None])
        trial = np.clip(theta - step[..., 0], LOWER, UPPER)
        r2, J2 = residuals(trial)
        c2 = (r2**2).sum(1)
        ok = c2 < cost
        theta[ok], r[ok], J[ok], cost[ok] = trial[ok], r2[ok], J2[ok], c2[ok]
        lam = np.where(ok, lam / 5, np.minimum(lam * 5, 1e8))
    return theta
