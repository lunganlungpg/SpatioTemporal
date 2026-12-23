"""Independent replicates with one random stream each.

Streams are spawned from the master seed, so results do not depend on the
number of worker processes. Set SPATIOTEMPORAL_WORKERS to use several.
"""

import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np


def _call(func, seq):
    return func(np.random.default_rng(seq))


def replicate(func, seed, n):
    """[func(rng_1), ..., func(rng_n)]; func must be importable (or a partial)."""
    streams = np.random.SeedSequence(seed).spawn(n)
    workers = int(os.environ.get("SPATIOTEMPORAL_WORKERS", "1"))
    if workers <= 1:
        return [_call(func, s) for s in streams]
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(partial(_call, func), streams, chunksize=4))
