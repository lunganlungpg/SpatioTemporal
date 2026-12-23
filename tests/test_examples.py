"""Facts that each example must satisfy, and a smoke run at small sizes."""

import numpy as np
import pytest

from spatiotemporal import growth
from spatiotemporal import layout as lay
from spatiotemporal.examples import EXAMPLES, ex1b, ex1c, ex2a, ex2c, ex2d, ex3a, ex3b, load


@pytest.fixture
def rng():
    return np.random.default_rng(13173)


def test_1b_variance_formula_matches_projection(rng):
    V, t = ex1b.covariance(), lay.random_rcbd(rng, 16, ex1b.BLOCK, 4)
    X = lay.rcbd_X(ex1b.BLOCK, t, 4, 16)
    P = X @ np.linalg.solve(X.T @ X, X.T)
    G = np.eye(16)[t].T / 4
    D = lay.pair_matrix(16) @ G
    true, assumed = ex1b.contrast_variances(V, t)
    assert np.allclose(true, np.diag(D @ V @ D.T))
    assert assumed == pytest.approx(2 * np.trace((np.eye(64) - P) @ V) / ex1b.DF / 4)


def test_1b_nominal_size_when_variances_agree():
    assert ex1b.actual_size(1.0) == pytest.approx(0.05)


def test_1c_field_has_142_plots_and_priors_give_the_stated_optima():
    assert ex1c.N == 142
    assert np.allclose(ex1c.eonr(100 * ex1c.B1, 1e4 * ex1c.B2), [95, 100, 145])


def test_2a_number_of_schedules_and_selected_optimum(rng):
    S = growth.enumerate_schedules(ex2a.GRID, 5, 10)
    assert len(S) == 12323
    crit = ex2a.criterion(S, *ex2a.draw_parameters(rng, 100))
    assert tuple(S[crit.argmin()]) == ex2a.DOCUMENT_OPTIMUM


def test_2c_optimum_and_d_optimal_design(rng):
    assert ex2c.optimum(0.10, -0.15) == pytest.approx(43.33, abs=0.01)
    n = ex2c.point_exchange(rng, None, 5, ex2c.d_criterion)
    assert n.tolist() == [8, 0, 0, 0, 8, 0, 0, 0, 8]


def test_2d_flights_are_admissible_and_clairvoyant_is_efficient(rng):
    season = ex2d.Season(rng)
    flown = ex2d.fly(season, ex2d.clairvoyant)
    assert len(flown) == 5 and np.diff(flown).min() >= 10 and flown[-1] <= 140

    def variance(d):
        return ex2d.average_variance(season.info, d, np.zeros((1, len(ex2d.GRID))))[0]

    assert variance(flown) <= variance(list(ex2d.STATIC)) + 1e-9


def test_3a_nesting_of_covariance_models():
    # M4 without spatial fields and with rho_t = 1 is the split-plot model M2
    m4 = ex3a.build_m4([0.5, 0.5, 0.0, 0.5, 0.5, 0, 0, 0, 0, 1.0, 0.3, 0.2])
    assert np.allclose(m4, ex3a.build_m2([0.3, 0.2]))
    m3 = ex3a.build_m3(np.array([0.0, 0.0, 1.0, 0.3, 0.3, 0.3, 0.3, 0.2]))
    assert np.allclose(m3, ex3a.build_m2([0.3, 0.2]))
    assert np.linalg.eigvalsh(ex3a.build_m4(ex3a.TRUE_M4)).min() > 0


def test_3b_spline_null_space_is_linear():
    B, values = ex3b.spline_margin(10, 8)
    line = np.column_stack([np.ones(10), np.arange(10)])
    coef, residual, *_ = np.linalg.lstsq(B[:, :2], line, rcond=None)
    assert np.allclose(B[:, :2] @ coef, line, atol=1e-8)
    assert (values[2:] > 1e-8).all()


@pytest.mark.parametrize("name", [e for e in EXAMPLES if e != "3d"])
def test_quick_run_is_reproducible(name):
    module = load(name)
    first, second = (module.run(seed=1, **module.QUICK) for _ in range(2))
    for key, table in first.tables.items():
        assert not table.empty
        assert table.equals(second.tables[key])


@pytest.mark.slow
def test_quick_run_3d():
    module = load("3d")
    result = module.run(seed=1, **module.QUICK)
    assert result.arrays["diagnostics"].shape == (42, 19)
