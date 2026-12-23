"""Mathematical properties of the building blocks."""

import numpy as np
import pytest

from spatiotemporal import covariance as cov
from spatiotemporal import growth
from spatiotemporal import layout as lay
from spatiotemporal.reml import fit_reml, restricted_loglik

BLOCK = np.repeat(np.arange(3), 8)


@pytest.fixture
def rng():
    return np.random.default_rng(13173)


@pytest.mark.parametrize("S", [cov.spatial_ar1(4, 5, 0.5, 0.7), cov.spatial_ar1(4, 5, -0.4, 0.9),
                               cov.rbf_corr(4, 5, 1.5), cov.exponential_corr(4, 5, 3.0)])
def test_correlation_matrices_are_symmetric_positive_definite(S):
    assert np.allclose(S, S.T)
    assert np.allclose(np.diag(S), 1)
    assert np.linalg.eigvalsh(S).min() > 0


def test_ar1_inverse_is_tridiagonal():
    P = np.linalg.inv(cov.ar1_corr(8, 0.6))
    assert np.allclose(np.triu(P, 2), 0, atol=1e-12)


def test_simulated_covariance(rng):
    V = cov.spatial_ar1(2, 3, 0.5, 0.6)
    Y = cov.draw(rng, V, 200_000)
    assert np.allclose(np.cov(Y.T), V, atol=0.02)


def is_rcbd(treat, n_treat):
    return all(sorted(treat[BLOCK == b]) == list(range(n_treat)) for b in range(3))


def test_searches_preserve_replication_and_blocking(rng):
    score = rng.standard_normal(24)
    W = np.linalg.inv(cov.spatial_ar1(6, 4, 0.5, 0.6) + 0.3 * np.eye(24))
    best = lay.a_optimal_layout(rng, W, 8, BLOCK, 3, max_evals=500)

    def crit(t):
        return lay.a_criterion(W, t, BLOCK, 3, 8)

    near = lay.randomize_near_optimal(rng, crit, best, BLOCK, 3, 8)
    for t in (lay.balance_on_score(rng, score, 8, BLOCK, 3), best, near):
        assert is_rcbd(t, 8)
    assert crit(near) <= 1.01 * crit(best) + 1e-12


def test_balancing_trace_matches_definition_and_decreases(rng):
    score, trace = rng.standard_normal(24), []
    treat = lay.balance_on_score(rng, score, 8, BLOCK, 3, trace=trace)
    assert trace[-1] == pytest.approx(lay.imbalance(score, treat, BLOCK, 8))
    assert (np.diff(trace) < 0).all()


def test_a_criterion_is_mean_pairwise_variance_and_label_invariant(rng):
    V = cov.spatial_ar1(6, 4, 0.5, 0.6)
    t = lay.random_rcbd(rng, 8, BLOCK, 3)
    X, C = lay.rcbd_X(BLOCK, t, 3, 8), lay.contrast_matrix(3, 8)
    K = np.linalg.inv(X.T @ np.linalg.inv(V) @ X)
    value = lay.a_criterion(np.linalg.inv(V), t, BLOCK, 3, 8)
    assert value == pytest.approx(np.mean(np.diag(C @ K @ C.T)))
    other = lay.relabel(rng, t, 8)
    assert value == pytest.approx(lay.a_criterion(np.linalg.inv(V), other, BLOCK, 3, 8))


def test_exact_error_agrees_with_simulation_and_iid_theory(rng):
    t = lay.random_rcbd(rng, 8, BLOCK, 3)
    X, C = lay.rcbd_X(BLOCK, t, 3, 8), lay.contrast_matrix(3, 8)
    assert lay.ese(X, C, 0.5 * np.eye(24), np.zeros(24)) == pytest.approx(2 * 0.5 / 3)
    V, trend = cov.spatial_ar1(6, 4, 0.5, 0.6), rng.standard_normal(24)
    Y = trend + cov.draw(rng, V, 40_000)
    est = Y @ np.linalg.pinv(X).T @ C.T
    assert lay.ese(X, C, V, trend) == pytest.approx((est**2).mean(), rel=0.02)
    # GLS under the true covariance cannot lose to OLS when there is no trend
    zero = np.zeros(24)
    assert lay.ese(X, C, V, zero, V) <= lay.ese(X, C, V, zero) + 1e-12


def test_reml_equals_anova_mean_square_for_iid_errors(rng):
    X = lay.rcbd_X(BLOCK, lay.random_rcbd(rng, 8, BLOCK, 3), 3, 8)
    y = rng.standard_normal(24)
    fit = fit_reml(y, X, lambda p: p[0] * np.eye(24), [0.3], ["log"])
    rss = ((y - X @ np.linalg.lstsq(X, y, rcond=None)[0]) ** 2).sum()
    assert fit["converged"]
    assert fit["params"][0] == pytest.approx(rss / (24 - 10), rel=1e-4)


def test_restricted_likelihood_ignores_the_mean(rng):
    X = lay.rcbd_X(BLOCK, lay.random_rcbd(rng, 8, BLOCK, 3), 3, 8)
    V, y = cov.spatial_ar1(6, 4, 0.5, 0.6), rng.standard_normal(24)
    a = restricted_loglik(y, X, V)[0]
    assert a == pytest.approx(restricted_loglik(y + X @ rng.standard_normal(10), X, V)[0])


def test_logistic_jacobian_against_finite_differences():
    t, p = np.arange(20.0, 141, 10), np.array([0.95, 0.08, 62.0])
    J = growth.jacobian(t, *p)
    for i, h in enumerate([1e-6, 1e-7, 1e-4]):
        d = np.eye(3)[i] * h
        numeric = (growth.logistic(t, *(p + d)) - growth.logistic(t, *(p - d))) / (2 * h)
        assert np.allclose(J[:, i], numeric, rtol=1e-5, atol=1e-8)


def test_var_t0_is_the_matrix_inverse(rng):
    J = rng.standard_normal((50, 6, 3))
    M = np.einsum("nmi,nmj->nij", J, J)
    assert np.allclose(growth.var_t0(M), np.linalg.inv(M)[:, 2, 2])


def test_curve_fit_recovers_parameters_and_reaches_the_minimum(rng):
    from scipy.optimize import least_squares
    t = np.array([40.0, 60, 70, 90, 140])
    truth = np.array([[0.95, 0.08, 62.0], [0.9, 0.05, 80.0], [1.0, 0.12, 48.0]])
    Y = growth.logistic(t, truth[:, :1], truth[:, 1:2], truth[:, 2:])
    assert np.allclose(growth.fit_logistic(t, Y), truth, rtol=1e-4)
    for y in Y + 0.025 * rng.standard_normal(Y.shape):
        mine = growth.fit_logistic(t, y)[0]
        ref = min((least_squares(lambda p: growth.logistic(t, *p) - y, [0.95, 0.08, s],
                                 bounds=(growth.LOWER, growth.UPPER), x_scale=[1, 0.1, 50])
                   for s in (45, 60, 75, 90)), key=lambda r: r.cost)
        assert 0.5 * ((growth.logistic(t, *mine) - y) ** 2).sum() <= ref.cost * (1 + 1e-4)
