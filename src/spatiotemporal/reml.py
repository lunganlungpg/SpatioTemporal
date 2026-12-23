"""Restricted maximum likelihood for y ~ N(X beta, V(theta)).

The restricted log-likelihood is written out directly and maximised with
L-BFGS-B. Variances are optimised on the log scale and correlations on the
atanh scale, so the search is unconstrained.
"""

import numpy as np
from scipy import linalg, optimize

_BOUNDS = {"log": (-12.0, 6.0), "atanh": (-3.5, 3.5)}


def _transform(theta, spec):
    return np.array([np.exp(t) if s == "log" else np.tanh(t) for t, s in zip(theta, spec)])


def _inverse(params, spec):
    return np.array([np.log(max(p, 1e-5)) if s == "log" else np.arctanh(np.clip(p, -0.998, 0.998))
                     for p, s in zip(params, spec)])


def restricted_loglik(y, X, V):
    """Restricted log-likelihood, GLS estimates and their covariance."""
    n, p = X.shape
    L = linalg.cholesky(V, lower=True, check_finite=False)
    Xs = linalg.solve_triangular(L, X, lower=True, check_finite=False)
    ys = linalg.solve_triangular(L, y, lower=True, check_finite=False)
    Lx = linalg.cholesky(Xs.T @ Xs, lower=True, check_finite=False)
    z = linalg.solve_triangular(Lx, Xs.T @ ys, lower=True, check_finite=False)
    rss = ys @ ys - z @ z
    ll = -0.5 * ((n - p) * np.log(2 * np.pi) + 2 * np.log(np.diag(L)).sum()
                 + 2 * np.log(np.diag(Lx)).sum() + rss)
    Li = linalg.solve_triangular(Lx, np.eye(p), lower=True, check_finite=False)
    return ll, Li.T @ z, Li.T @ Li


def fit_reml(y, X, build_V, start, spec, maxiter=200):
    """Fit a covariance model by REML.

    build_V(params) returns V; `spec` lists 'log' (variance) or 'atanh'
    (correlation) for each parameter. The optimiser's convergence flag is
    returned as `converged`; callers are expected to report it.
    """
    def objective(theta):
        try:
            return -restricted_loglik(y, X, build_V(_transform(theta, spec)))[0]
        except (linalg.LinAlgError, ValueError):
            return 1e10

    options = {"maxiter": maxiter, "maxfun": 20000}
    bounds = [_BOUNDS[s] for s in spec]
    res = optimize.minimize(objective, _inverse(start, spec), method="L-BFGS-B",
                            bounds=bounds, options=options)
    if not res.success:  # line search stalls on numerical gradients: restart once
        again = optimize.minimize(objective, res.x, method="L-BFGS-B", bounds=bounds,
                                  options={**options, "eps": 1e-6})
        if again.fun <= res.fun + 1e-6:
            res = again
    params = _transform(res.x, spec)
    V = build_V(params)
    ll, beta, cov_beta = restricted_loglik(y, X, V)
    return {"params": params, "loglik": ll, "aic": -2 * ll + 2 * len(params),
            "beta": beta, "cov_beta": cov_beta, "converged": bool(res.success)}


def contrast_summary(fit, C):
    """Estimates and reported variances of the contrasts C beta."""
    return C @ fit["beta"], np.einsum("ij,jk,ik->i", C, fit["cov_beta"], C)
