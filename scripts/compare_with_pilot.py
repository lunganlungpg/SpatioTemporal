"""Set the results beside the values of the pilot study.

Writes results/tables/comparison.csv. The pilot values are typed from its
results tables and are used only here, never in the simulations.
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results/tables"

# example: (table, row-label columns, {column: [pilot values in table order]})
# None marks a row that the pilot does not report.
PILOT = {
    "1a": ("1a_mse", ["layout", "analysis"], {
        "mse": [.699, .348, .305, .719, .330, .293, .702, .328, .294, .398, .315, .308]}),
    "1b": ("1b_size", ["layout"], {
        "mean_variance": [.396, .345, .347], "worst_ratio": [1.33, .95, .94],
        "worst_size": [.088, .044, .043]}),
    "1c": ("1c_eonr", ["design"], {
        "mean_var_eonr": [423, 155, 148, 93, None, 68],
        "rmse_low_ec": [12.1, 6.6, 6.3, 5.2, None, 5.0],
        "rmse_mid_ec": [6.2, 4.5, 4.3, 3.8, None, 3.6],
        "rmse_high_ec": [29.3, 13.2, 12.2, 8.2, None, 7.3]}),
    "1d": ("1d_mse", ["scenario", "score"], {
        "mse": [.698, .515, .406, .405, .382, None, .326,
                .984, .853, .776, .763, .690, .695, .617],
        "corr_with_truth": [None, .77, .91, .91, .94, None, None,
                            None, .65, .77, .81, .90, None, None]}),
    "2a": ("2a_schedules", ["schedule"], {
        "se_contrast": [2.11, 2.04, 1.79], "l_efficiency": [.72, .77, 1.0],
        "rmse": [2.96, 2.45, 1.95]}),
    "2b": ("2b_rmse", ["policy"], {
        "rmse_all": [3.37, 2.67, 2.60, 2.47], "rmse_typical": [3.18, 2.42, 2.47, 2.44],
        "rmse_atypical": [3.96, 3.40, 3.02, 2.58]}),
    "2c": ("2c_designs", ["design"], {
        "sd_optimum": [4.23, 2.45, 2.06, 1.97], "c_efficiency": [.22, .64, .92, 1.0],
        "rmse": [7.46, 2.89, 2.43, 2.44], "p_within_5d": [.78, .93, .95, .96]}),
    "2d": ("2d_policies", ["policy"], {
        "efficiency": [.800, .896, .893, .915], "efficiency_atypical": [.733, .862, .860, .885],
        "rmse": [2.15, 2.00, 2.03, 1.90], "rmse_atypical": [2.54, 2.19, 2.29, 2.10]}),
    "3a": ("3a_models", ["model"], {
        "chosen_by_aic": [None, .16, .58, .26], "mse_average": [.312, .312, .259, .261],
        "reported_variance": [.128, .310, .203, .215], "coverage_average": [.79, .94, .90, .92],
        "mse_final": [.626, .626, .509, .505], "coverage_final": [.94, .95, .92, .92]}),
    "3b": ("3b_gain", ["field", "analysis"], {
        "mse_random": [.802, .685, .733, .548, .410, .395, .874, .643, .714],
        "mse_optimized": [.769, .644, .675, .518, .395, .380, .819, .601, .661],
        "gain": [1.04, 1.06, 1.09, 1.06, 1.04, 1.04, 1.07, 1.07, 1.08],
        "coverage_optimized": [.95, .92, .94, .95, .92, .93, .95, .92, .93]}),
    "3c": ("3c_contrasts", ["schedule", "analysis"], {
        "rmse": [3.02, 3.00, 3.03, 2.66, 2.61, 2.53],
        "coverage": [.94, .91, .93, .95, .92, .94]}),
    "3d": ("3d_intervals", ["rule"], {
        "coverage": [.933, .942, .953, .952], "half_width": [.995, 1.033, 1.076, 1.057]}),
    "3d_structure": ("3d_structure", ["rule"], {
        "all": [.678, .585, .830], "plot effect only": [.938, 1.0, .945],
        "separable": [.873, .800, .745], "non-separable": [.269, .007, .779]}),
}


def main():
    rows = []
    for key, (name, labels, columns) in PILOT.items():
        t = pd.read_csv(TABLES / f"{name}.csv")
        for column, values in columns.items():
            assert len(values) == len(t), (name, column)
            for (_, r), doc in zip(t.iterrows(), values):
                if doc is not None:
                    rows.append({"example": key[:2], "objective": int(key[0]),
                                 "row": " / ".join(str(r[c]) for c in labels),
                                 "quantity": column, "pilot": doc,
                                 "this_repository": r[column], "ratio": r[column] / doc})
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "comparison.csv", index=False, float_format="%.4g")
    close = (out.ratio - 1).abs()
    print(f"{len(out)} quantities; within 5 %: {(close <= .05).mean():.0%}, "
          f"within 10 %: {(close <= .10).mean():.0%}, within 25 %: {(close <= .25).mean():.0%}")
    summary = close.groupby(out.example).agg(["size", "median", "max"])
    print(summary.round(3))
    print(out[close > .15].to_string(index=False))


if __name__ == "__main__":
    main()
