"""Covariance functions on a rectangular plot grid (row-major plot order)."""

import numpy as np


def ar1_corr(n, rho):
    """n x n first-order autoregressive correlation matrix."""
    idx = np.arange(n)
    return rho ** np.abs(idx[:, None] - idx[None, :])


def spatial_ar1(rows, cols, rho_r, rho_c):
    """Separable AR1(row) x AR1(column) correlation matrix."""
    return np.kron(ar1_corr(rows, rho_r), ar1_corr(cols, rho_c))


def plot_coordinates(rows, cols):
    """Row and column index of every plot."""
    return np.repeat(np.arange(rows), cols), np.tile(np.arange(cols), rows)


def squared_distance(rows, cols):
    r, c = plot_coordinates(rows, cols)
    return (r[:, None] - r[None, :]) ** 2 + (c[:, None] - c[None, :]) ** 2


def rbf_corr(rows, cols, length):
    """Squared-exponential correlation, exp(-h^2 / (2 length^2))."""
    return np.exp(-squared_distance(rows, cols) / (2.0 * length**2))


def exponential_corr(rows, cols, range_):
    """Exponential correlation, exp(-h / range)."""
    return np.exp(-np.sqrt(squared_distance(rows, cols)) / range_)


def cholesky(V, jitter=1e-10):
    return np.linalg.cholesky(V + jitter * np.eye(len(V)))


def draw(rng, V, size=None):
    """Mean-zero Gaussian vector(s) with covariance V; shape (size, n) if size is given."""
    L = cholesky(V)
    if size is None:
        return L @ rng.standard_normal(len(V))
    return rng.standard_normal((size, len(V))) @ L.T


def standardize(x):
    s = x.std()
    return (x - x.mean()) / s if s > 0 else x - x.mean()
