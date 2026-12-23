"""Worked examples. Each module offers run(seed, **sizes) -> Result and QUICK sizes."""

from importlib import import_module

EXAMPLES = {
    "1a": "Surrogate-guided allocation in a varietal trial",
    "1b": "Minimax spatial balance and the size of pairwise tests",
    "1c": "On-farm nitrogen-rate placement in management zones",
    "1d": "Balancing score learned across fields",
    "2a": "Bayesian UAV flight schedule",
    "2b": "Adaptive within-season scheduling",
    "2c": "Timing of nitrogen top-dressing",
    "2d": "Flight policy trained by imitation",
    "3a": "Separable and non-separable covariance",
    "3b": "Optimized layouts under a wrong model",
    "3c": "Two-stage analysis of growth curves",
    "3d": "Analysis rules trained on simulated trials",
}


def load(name):
    """Module of one example, e.g. load('1a')."""
    if name not in EXAMPLES:
        raise KeyError(f"unknown example {name!r}; choose from {', '.join(EXAMPLES)}")
    return import_module(f"{__name__}.ex{name}")
