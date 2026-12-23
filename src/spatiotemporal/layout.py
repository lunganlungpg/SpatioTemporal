"""Randomized complete block layouts, contrasts, and within-block exchange searches.

A layout is an integer vector giving the treatment on every plot. Every search
here swaps two treatments inside one block, so replication and blocking are
preserved by construction.
"""

import numpy as np


def rcbd_X(block, treat, n_blocks, n_treat):
    """Full-rank design matrix: intercept, block dummies, treatment dummies."""
    n = len(block)
    X = np.zeros((n, n_blocks + n_treat - 1))
    X[:, 0] = 1.0
    i = np.arange(n)
    X[i[block > 0], block[block > 0]] = 1.0
    X[i[treat > 0], n_blocks - 1 + treat[treat > 0]] = 1.0
    return X


def all_pairs(n_treat):
    return [(a, b) for a in range(n_treat) for b in range(a + 1, n_treat)]


def pair_matrix(n_treat):
    """Rows are the contrasts a - b for every pair a < b."""
    pairs = all_pairs(n_treat)
    D = np.zeros((len(pairs), n_treat))
    for i, (a, b) in enumerate(pairs):
        D[i, a], D[i, b] = 1.0, -1.0
    return D


def contrast_matrix(n_blocks, n_treat):
    """Pairwise treatment contrasts in the parameterization of `rcbd_X`."""
    D = pair_matrix(n_treat)
    return np.hstack([np.zeros((len(D), n_blocks)), D[:, 1:]])


def mean_pair_variance(K):
    """Mean of var(a - b) over all pairs, given the covariance K of the effects."""
    T = len(K)
    return 2.0 * (T * np.trace(K) - K.sum()) / (T * (T - 1))


def random_rcbd(rng, n_treat, block, n_blocks):
    """One plot per treatment in every block, in random order."""
    treat = np.zeros(len(block), dtype=int)
    for b in range(n_blocks):
        treat[block == b] = rng.permutation(n_treat)
    return treat


def relabel(rng, treat, n_treat):
    """Assign the treatment names to the labels of a layout at random."""
    return rng.permutation(n_treat)[treat]


def imbalance(score, treat, block, n_treat):
    """Sum over treatments of the squared total of the block-centred score."""
    block_mean = np.bincount(block, score) / np.bincount(block)
    totals = np.bincount(treat, score - block_mean[block], minlength=n_treat)
    return float((totals**2).sum())


def balance_on_score(rng, score, n_treat, block, n_blocks, max_passes=200, tol=1e-12,
                     trace=None):
    """Balance an RCBD on a plot score by first-improvement interchange.

    Minimises `imbalance`, starting from a random RCBD. If `trace` is a list,
    the criterion after every accepted swap is appended to it.
    """
    treat = random_rcbd(rng, n_treat, block, n_blocks)
    centred = score - (np.bincount(block, score) / np.bincount(block))[block]
    totals = np.bincount(treat, centred, minlength=n_treat)
    blocks = [np.where(block == b)[0] for b in range(n_blocks)]
    if trace is not None:
        trace.append(float((totals**2).sum()))
    for _ in range(max_passes):
        improved = False
        for plots in blocks:
            for u, i in enumerate(plots):
                for j in plots[u + 1:]:
                    a, b = treat[i], treat[j]
                    d = centred[j] - centred[i]
                    # change in totals[a]^2 + totals[b]^2 when i and j swap
                    delta = 2 * d * (totals[a] - totals[b] + d)
                    if delta < -tol:
                        treat[i], treat[j] = b, a
                        totals[a] += d
                        totals[b] -= d
                        improved = True
                        if trace is not None:
                            trace.append(float((totals**2).sum()))
        if not improved:
            break
    return treat


def a_criterion(V_inv, treat, block, n_blocks, n_treat):
    """Mean GLS variance of a pairwise treatment contrast A(d)."""
    X = rcbd_X(block, treat, n_blocks, n_treat)
    K = np.zeros((n_treat, n_treat))
    K[1:, 1:] = np.linalg.inv(X.T @ V_inv @ X)[n_blocks:, n_blocks:]
    return mean_pair_variance(K)


def exchange(rng, criterion, treat, block, n_blocks, max_evals=20000, patience=None,
             trace=None):
    """Hill climbing by random within-block swaps for any criterion(layout).

    Stops after `patience` consecutive rejected swaps (default: the number of
    distinct within-block swaps) or `max_evals` evaluations.
    """
    blocks = [np.where(block == b)[0] for b in range(n_blocks)]
    if patience is None:
        patience = sum(len(p) * (len(p) - 1) // 2 for p in blocks)
    treat, best = treat.copy(), criterion(treat)
    if trace is not None:
        trace.append(best)
    rejected = 0
    for _ in range(max_evals):
        i, j = rng.choice(blocks[rng.integers(n_blocks)], 2, replace=False)
        treat[i], treat[j] = treat[j], treat[i]
        value = criterion(treat)
        if value < best - 1e-12:
            best, rejected = value, 0
            if trace is not None:
                trace.append(best)
        else:
            treat[i], treat[j] = treat[j], treat[i]
            rejected += 1
            if rejected >= patience:
                break
    return treat, best


def a_optimal_layout(rng, V_inv, n_treat, block, n_blocks, restarts=1, **kwargs):
    """Best of `restarts` exchange runs on the A-criterion under covariance V."""
    def criterion(t):
        return a_criterion(V_inv, t, block, n_blocks, n_treat)

    runs = [exchange(rng, criterion, random_rcbd(rng, n_treat, block, n_blocks), block,
                     n_blocks, **kwargs) for _ in range(restarts)]
    return min(runs, key=lambda r: r[1])[0]


def randomize_near_optimal(rng, criterion, treat, block, n_blocks, n_treat, tol=0.01,
                           steps=300):
    """Random walk through layouts whose criterion stays within `tol` of the start.

    Supplies the restricted randomization that an optimized layout still needs:
    the walk accepts any within-block swap that keeps the loss below `tol`, and
    treatment names are permuted at the end.
    """
    limit = (1 + tol) * criterion(treat)
    treat = treat.copy()
    blocks = [np.where(block == b)[0] for b in range(n_blocks)]
    for _ in range(steps):
        i, j = rng.choice(blocks[rng.integers(n_blocks)], 2, replace=False)
        treat[i], treat[j] = treat[j], treat[i]
        if criterion(treat) > limit:
            treat[i], treat[j] = treat[j], treat[i]
    return relabel(rng, treat, n_treat)


def ese(X, C, V_true, trend, V_assumed=None):
    """Exact expected squared error of the contrasts C beta, averaged over contrasts.

    The response is trend + e with cov(e) = V_true and no treatment effects. The
    estimator is OLS when V_assumed is None and GLS under V_assumed otherwise.
    """
    XtW = X.T if V_assumed is None else np.linalg.solve(V_assumed, X).T
    H = C @ np.linalg.solve(XtW @ X, XtW)
    return float(np.mean((H @ trend) ** 2 + np.einsum("ij,jk,ik->i", H, V_true, H)))
