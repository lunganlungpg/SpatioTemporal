"""Result container shared by all examples."""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class Result:
    """Tables (data frames) and arrays produced by one example."""

    example: str
    settings: dict
    tables: dict = field(default_factory=dict)
    arrays: dict = field(default_factory=dict)

    def save(self, out):
        out = Path(out)
        (out / "tables").mkdir(parents=True, exist_ok=True)
        (out / "arrays").mkdir(parents=True, exist_ok=True)
        for name, table in self.tables.items():
            table.to_csv(out / "tables" / f"{self.example}_{name}.csv", index=False,
                         float_format="%.5g")
        if self.arrays:
            np.savez_compressed(out / "arrays" / f"{self.example}.npz", **self.arrays)
        pd.Series(self.settings, name="value", dtype=object).rename_axis("setting").to_csv(
            out / "tables" / f"{self.example}_settings.csv")

    def __str__(self):
        parts = [f"Example {self.example.upper()}  {self.settings}"]
        for name, table in self.tables.items():
            parts.append(f"\n[{name}]\n{table.to_string(index=False, float_format='%.3f')}")
        return "\n".join(parts)


def mean_se(x):
    """Mean and standard error over independent replicates."""
    x = np.asarray(x, dtype=float)
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
