"""Draw every figure from the saved results: python scripts/make_figures.py [1a 2b ...]."""

import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

ROOT = Path(__file__).resolve().parents[1]
TABLES, ARRAYS, OUT = ROOT / "results/tables", ROOT / "results/arrays", ROOT / "figures"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID, GREY = "#191919", "#666666", "#e7e7e7", "#9a9a9a"
SEQ = LinearSegmentedColormap.from_list("seq", ["#eef5fd", "#84b9f3", "#257de0", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div", ["#a8430f", "#f47230", "#efefef", "#257de0",
                                                "#0e3d7e"])
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.edgecolor": "#c2c2c2",
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.7, "axes.axisbelow": True, "legend.frameon": False,
    "legend.fontsize": 8.5, "lines.linewidth": 1.8, "svg.hashsalt": "13173",
    "figure.constrained_layout.use": True, "savefig.facecolor": "white"})


def table(name):
    return pd.read_csv(TABLES / f"{name}.csv")


def arrays(name):
    return np.load(ARRAYS / f"{name}.npz")


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.svg", metadata={"Date": None})
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)
    print(name)


def letter(axes):
    for a, ax in zip("abcdefgh", np.ravel(axes)):
        ax.set_title(f"({a}) {ax.get_title(loc='left')}", loc="left")


def field_map(ax, z, shape, title, cmap=SEQ, fmt=None, bar=None, **kw):
    im = ax.imshow(np.reshape(z, shape), cmap=cmap, **kw)
    ax.set(title=title, xticks=[], yticks=[])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    if fmt is not None:
        g = np.reshape(fmt, shape)
        for i, j in np.ndindex(*shape):
            ax.text(j, i, g[i, j], ha="center", va="center", fontsize=5.8, color=INK)
    if bar:
        cb = ax.figure.colorbar(im, ax=ax, shrink=0.75, pad=0.02)
        cb.outline.set_visible(False)
        cb.set_label(bar, fontsize=8)
        cb.ax.tick_params(labelsize=7)
    return im


def dots(ax, labels, series, xlabel, errors=None, fmt="{:.3f}", colors=(BLUE, ORANGE, AQUA),
         show=True):
    """Horizontal dot plot: one row per label, one marker per series."""
    y = np.arange(len(labels))[::-1]
    off = np.linspace(0.2, -0.2, len(series)) if len(series) > 1 else [0.0]
    for (name, x), o, c, m in zip(series.items(), off, colors, "osD^"):
        e = None if errors is None else 1.96 * np.asarray(errors[name])
        ax.errorbar(x, y + o, xerr=e, fmt=m, ms=6, color=c, elinewidth=1.3, label=name)
        for xi, yi, ei in zip(x, y + o, e if e is not None else np.zeros(len(y))):
            if show:
                ax.annotate(fmt.format(xi), (xi + (0 if np.isnan(ei) else ei), yi), xytext=(6, 0),
                            textcoords="offset points", va="center", fontsize=7.5, color=MUTED)
    ax.set_yticks(y, labels, color=INK)
    ax.set_ylim(-0.6, len(labels) - 0.4)
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.16)


def ecdf(ax, x, **kw):
    x = np.sort(x)
    ax.plot(x, np.arange(1, len(x) + 1) / len(x), **kw)


def fig_1a():
    a, t = arrays("1a"), table("1a_mse")
    shape = (12, 10)
    fig, axes = plt.subplots(1, 5, figsize=(11, 2.9))
    field_map(axes[0], a["ec"], shape, "Soil EC (std.)")
    field_map(axes[1], a["elev"], shape, "Elevation (std.)")
    lim = np.abs(np.concatenate([a["trend"], a["surrogate"], a["y_prev"]])).max()
    for ax, k, name in zip(axes[2:], ["y_prev", "surrogate", "trend"],
                           ["Last season's yield", "GP trend map", "True trend"]):
        field_map(ax, a[k], shape, name, DIV, vmin=-lim, vmax=lim,
                  bar="standardized yield" if k == "trend" else None)
    letter(axes)
    save(fig, "fig1a_field")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), width_ratios=[1.7, 1])
    names = list(t.layout.unique())
    get = {n: g.set_index("layout").loc[names] for n, g in t.groupby("analysis", sort=False)}
    dots(axes[0], names, {n: g.mse for n, g in get.items()}, "MSE of a pairwise contrast",
         {n: g.se for n, g in get.items()})
    axes[0].set_title("Error by layout and analysis (95 % CI over fields)")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncols=3)
    tr = a["trace_balance"]
    axes[1].plot(tr, color=BLUE)
    axes[1].set(yscale="log", xlabel="accepted swap", ylabel="imbalance (log scale)",
                title="Balancing search on one field")
    letter(axes)
    save(fig, "fig1a_results")


def fig_1b():
    a = arrays("1b")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), width_ratios=[1.35, 1, 1])
    ax = axes[0]
    for k, c, n in [("random", GREY, "random RCBD (500 layouts)"),
                    ("a_optimal", ORANGE, "A-optimal for OLS"), ("minimax", BLUE, "minimax")]:
        ecdf(ax, 100 * a[f"size_{k}"].ravel(), color=c, label=n)
    ax.axvline(5, color=INK, lw=1, ls="--")
    ax.set(xlabel="actual size of a nominal 5 % t-test (%)", ylabel="share of contrasts",
           title="Size of the pairwise tests")
    ax.legend(loc="lower right")
    G = np.arange(64)
    r, c = G // 8, G % 8
    for ax, k, name in [(axes[1], "random", "Random RCBD"),
                        (axes[2], "minimax", "Minimax layout")]:
        lay = a[f"layout_{k}"]
        field_map(ax, 2 * (r // 4) + c // 4, (8, 8), name,
                  ListedColormap(["#eef5fd", "#dbe9fb", "#dbe9fb", "#eef5fd"]), fmt=lay + 1)
    letter(axes)
    save(fig, "fig1b_results")


def fig_1c():
    a, t = arrays("1c"), table("1c_eonr")
    mask = a["mask"]

    def full(v):
        out = np.full(160, np.nan)
        out[mask] = v
        return out

    fig, axes = plt.subplots(2, 2, figsize=(9.5, 5.6))
    zone = ListedColormap(["#cce3fd", "#84b9f3", "#2370cd"])
    field_map(axes[0, 0], full(a["zone"]), (10, 16), "Zones: low, mid and high EC (light to dark)",
              zone)
    for ax, k, n in zip(axes.flat[1:], ["stratified", "placed", "constrained"],
                        ["Zone-stratified randomization", "Optimized placement",
                         "Optimized placement and rates (>= 4 rates)"]):
        lab = np.full(160, "", dtype=object)
        lab[mask] = a[f"rate_{k}"].astype(int).astype(str)
        field_map(ax, full(a[f"rate_{k}"]), (10, 16), n, LinearSegmentedColormap.from_list(
            "light", ["#f1f6fc", "#84b9f3"]), fmt=lab)
    letter(axes)
    fig.supxlabel("cell values: N rate (kg/ha); blank cells: pond corner and headland",
                  fontsize=8.5, color=MUTED)
    save(fig, "fig1c_layouts")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.7), sharey=True)
    dots(axes[0], t.design, {"v": t.mean_var_eonr}, "mean variance of the EONR, (kg/ha)$^2$",
         fmt="{:.0f}")
    axes[0].set_title("Design criterion")
    dots(axes[1], t.design, {"low EC": t.rmse_low_ec, "mid EC": t.rmse_mid_ec,
                             "high EC": t.rmse_high_ec}, "simulated RMSE of the EONR (kg/ha)",
         fmt="{:.1f}")
    axes[1].set_title("Check by simulation")
    axes[1].legend(loc="lower right")
    letter(axes)
    save(fig, "fig1c_results")


def fig_1d():
    a, t = arrays("1d"), table("1d_mse")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), width_ratios=[1.5, 1])
    names = list(t.score.unique())
    get = {f"{s} seasons": g.set_index("score").loc[names] for s, g in t.groupby("scenario")}
    dots(axes[0], names, {n: g.mse for n, g in get.items()}, "MSE of a pairwise contrast (ANOVA)",
         {n: g.se for n, g in get.items()})
    axes[0].set_title("Error by balancing score (95 % CI)")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncols=2)
    from spatiotemporal.examples.ex1d import FEATURES
    order = np.argsort(-a["rough_importance"])
    dots(axes[1], [FEATURES[i] for i in order],
         {s: a[f"{s}_importance"][order] for s in ("calm", "rough")}, "impurity importance",
         show=False)
    axes[1].set_title("What the model uses")
    axes[1].legend(loc="lower right")
    letter(axes)
    save(fig, "fig1d_results")

    lim = max(np.abs(a[f"rough_{k}"]).max() for k in ("last", "gp", "learned", "oracle"))
    fig, axes = plt.subplots(1, 4, figsize=(10, 3))
    for ax, k, n in zip(axes, ["last", "gp", "learned", "oracle"],
                        ["Last season's yield", "GP map", "Learned score", "True fertility"]):
        r = np.corrcoef(a[f"rough_{k}"], a["rough_oracle"])[0, 1]
        field_map(ax, a[f"rough_{k}"], (12, 10), n, DIV, vmin=-lim, vmax=lim,
                  bar="standardized yield" if k == "oracle" else None)
        ax.set_xlabel("" if k == "oracle" else f"r = {r:.2f} with truth")
    letter(axes)
    save(fig, "fig1d_field")


def fig_2a():
    from spatiotemporal import growth
    from spatiotemporal.examples.ex2a import MU_T0
    a, t, st = arrays("2a"), table("2a_schedules"), table("2a_stability")
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), width_ratios=[1.5, 1, 1.2])
    ax, x = axes[0], np.linspace(15, 142, 300)
    for i, m in enumerate(MU_T0):
        ax.plot(x, growth.logistic(x, 0.95, 0.08, m), color=SEQ(0.35 + 0.12 * i), lw=1.4)
    ax.axvspan(78, 87, color="#efefef", lw=0)
    ax.text(82.5, 0.02, "cloud", ha="center", fontsize=7.5, color=MUTED)
    names = ["every 20 days", "locally D-optimal", "Bayesian"]
    for j, (d, c, m) in enumerate(zip(t.dates, [GREY, ORANGE, BLUE], "s^o")):
        ax.plot([int(v) for v in d.split()], [-0.1 - 0.09 * j] * 5, m, color=c, ms=6,
                label=names[j])
    ax.set(xlabel="days after sowing", ylabel="canopy cover", ylim=(-0.34, 1.0),
           yticks=np.linspace(0, 0.8, 5), title="Prior mean curves and flight dates")
    ax.legend(loc="upper left")
    ax = axes[1]
    se = np.sqrt(2 * a["criterion"])
    ax.hist(se[se < 6], bins=60, color="#84b9f3")
    for v, c in zip(t.se_contrast, [GREY, ORANGE, BLUE]):
        ax.axvline(v, color=c, lw=2)
    ax.set(xlabel="average SE of a t$_0$ contrast (days; >6 cut)", ylabel="number of schedules",
           title=f"All {len(se):,} schedules")
    ax = axes[2]
    doc = "40 60 70 90 140"
    lab, val, col = [], [], []
    for _, r in st.iterrows():
        lab.append(r.selected_schedule)
        val.append(100 * r.times_selected / r.repeats)
        col.append(BLUE if r.criterion.startswith("with") else GREY)
    y = np.arange(len(lab))[::-1]
    ax.barh(y, val, color=col, height=0.6)
    ax.set_yticks(y, lab, fontsize=8)
    ax.set(xlabel="selected in % of prior samples", title="Is the optimum stable?", xlim=(0, 118))
    for yi, v in zip(y, val):
        ax.text(v + 2, yi, f"{v:.0f}", va="center", fontsize=8, color=MUTED)
    ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label="with prior precision"),
                       Patch(color=GREY, label="Fisher information only")], loc="lower right")
    assert doc in lab
    letter(axes)
    save(fig, "fig2a_results")


def fig_2b():
    a = arrays("2b")
    t0, err, names = a["truth"][:, 2], a["errors"], a["names"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    edges = np.array([25, 45, 55, 65, 75, 85, 105])
    mid = [35, 50, 60, 70, 80, 95]
    ax = axes[0]
    for e, n, c, m in zip(err, names, [GREY, ORANGE, AQUA, BLUE], "s^Do"):
        g = np.digitize(t0, edges) - 1
        ax.plot(mid, [np.sqrt((e[g == i] ** 2).mean()) for i in range(6)], marker=m, color=c,
                label=n, ms=6)
    ax.set(xlabel="true t$_0$ of the plot (days after sowing)", ylabel="RMSE of t$_0$ (days)",
           title="Error by earliness", ylim=(0, None))
    ax.legend(loc="lower left")
    ax = axes[1]
    rng = np.random.default_rng(0)
    for v, c, n in zip(a["visits"].T, [GREY, BLUE, ORANGE, AQUA], ["1st", "2nd", "3rd", "4th"]):
        ax.scatter(t0, v + rng.uniform(-1.5, 1.5, len(t0)), s=5, color=c, alpha=0.5, lw=0,
                   label=f"{n} visit")
    ax.set(xlabel="true t$_0$ of the plot (days after sowing)", ylabel="visit (DAS, jittered)",
           title="Dates chosen by the adaptive policy")
    ax.legend(markerscale=3, ncols=4, loc="upper center", bbox_to_anchor=(0.5, -0.17),
              handletextpad=0.1, columnspacing=1)
    letter(axes)
    save(fig, "fig2b_results")


def fig_2c():
    a, t = arrays("2c"), table("2c_designs")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.5), width_ratios=[1.3, 1])
    ax, times = axes[0], np.arange(20, 61, 5)
    cols = [GREY, ORANGE, AQUA, BLUE]
    for y, (n, c) in enumerate(zip(a["counts"][::-1], cols[::-1])):
        k = n > 0
        ax.scatter(times[k], np.full(k.sum(), y), s=48 * n[k], color=c, lw=0)
        for x, v in zip(times[k], n[k]):
            ax.annotate(v, (x, y), xytext=(0, -20 if v > 5 else -16), textcoords="offset points",
                        ha="center", fontsize=8, color=MUTED)
    ax.set_yticks(range(4), t.design[::-1], color=INK)
    ax.set(xlabel="top-dressing time (DAS)", ylim=(-0.7, 3.5), title="Plots per timing")
    for k, c, n in zip(["locally", "five", "three", "bayesian"], cols,
                       ["locally c-optimal", "five equal timings", "D-optimal", "Bayesian"]):
        ecdf(axes[1], np.abs(a[k]), color=c, label=n)
    axes[1].set(xlim=(0, 12), xlabel="absolute error of the best timing (days)",
                ylabel="share of trials", title="Simulated accuracy")
    axes[1].axvline(5, color=INK, lw=1, ls="--")
    axes[1].legend(loc="lower right")
    letter(axes)
    save(fig, "fig2c_results")


def fig_2d():
    a = arrays("2d")
    shift, names = a["shift"], ["static", "plug-in adaptive", "imitation", "clairvoyant"]
    cols, marks = [GREY, ORANGE, BLUE, AQUA], "s^oD"
    edges = [-40, -15, -10, -5, 0, 5, 10, 15, 40]
    mid = [-19, -12.5, -7.5, -2.5, 2.5, 7.5, 12.5, 19]
    g = np.digitize(shift, edges) - 1
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6))
    for e, s, n, c, m in zip(a["efficiency"], a["sq_error"], names, cols, marks):
        axes[0].plot(mid, [e[g == i].mean() for i in range(8)], marker=m, color=c, label=n)
        axes[1].plot(mid, [np.sqrt(np.median(s[g == i])) for i in range(8)], marker=m, color=c)
    axes[0].set(xlabel="season shift (days)", ylabel="information efficiency", ylim=(0.3, 1),
                title="Efficiency")
    axes[1].set(xlabel="season shift (days)", ylabel="median RMSE per season (days)",
                ylim=(0, None), title="Error of t$_0$ contrasts")
    axes[0].legend(loc="lower center")
    rng = np.random.default_rng(0)
    for j, c in zip(range(1, 5), [GREY, BLUE, ORANGE, AQUA]):
        axes[2].scatter(shift, a["dates"][2, :, j] + rng.uniform(-1.5, 1.5, len(shift)), s=5,
                        color=c, lw=0, alpha=0.6, label=f"flight {j + 1}")
    axes[2].set(xlabel="season shift (days)", ylabel="flight date (DAS, jittered)",
                title="Dates flown by the imitation policy")
    axes[2].legend(markerscale=3, ncols=4, loc="upper center", bbox_to_anchor=(0.5, -0.17),
                   handletextpad=0.1, columnspacing=0.8)
    letter(axes)
    save(fig, "fig2d_results")


def fig_3a():
    t = table("3a_models")
    names = [m.split(" (")[0] for m in t.model]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.1), sharey=True, width_ratios=[0.8, 1.2, 1.1])
    y = np.arange(4)[::-1]
    axes[0].barh(y, 100 * t.chosen_by_aic, color=BLUE, height=0.55)
    for yi, v in zip(y, 100 * t.chosen_by_aic):
        axes[0].text(v + 1.5, yi, f"{v:.0f}", va="center", fontsize=8, color=MUTED)
    axes[0].set(xlabel="chosen by AIC (% of trials)", title="Model choice", xlim=(0, 85))
    dots(axes[1], names, {"true MSE": t.mse_average, "variance reported": t.reported_variance},
         "season-average contrast")
    axes[1].set_title("True and reported error")
    axes[1].legend(loc="lower left")
    dots(axes[2], names, {"season average": t.coverage_average, "final date": t.coverage_final},
         "coverage of 95 % Wald intervals", fmt="{:.2f}")
    axes[2].axvline(0.95, color=INK, lw=1, ls="--")
    axes[2].set_title("Interval coverage")
    axes[2].legend(loc="lower left")
    letter(axes)
    save(fig, "fig3a_results")


def fig_3b():
    t = table("3b_gain")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    fields = list(t.field.unique())
    g = {n: d.set_index("field").loc[fields] for n, d in t.groupby("analysis", sort=False)}
    dots(axes[0], fields, {n: d.mse_optimized for n, d in g.items()},
         "MSE of a contrast, optimized layout")
    axes[0].set_title("Choice of analysis")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncols=3)
    dots(axes[1], fields, {n: d.gain for n, d in g.items()},
         "gain: MSE random / MSE optimized (95 % CI)", {n: d.gain_se for n, d in g.items()},
         fmt="{:.2f}")
    axes[1].axvline(1, color=INK, lw=1, ls="--")
    axes[1].set_title("Gain from the optimized layout")
    letter(axes)
    save(fig, "fig3b_results")


def fig_3c():
    t = table("3c_contrasts")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.1), sharey=True)
    names = list(t.analysis.unique())
    keys = ["every 30 days", "Bayesian L-optimal (2A)"]
    g = [d for _, d in t.groupby("schedule", sort=False)]
    dots(axes[0], names, {k: d.rmse.values for k, d in zip(keys, g)},
         "RMSE of a genotype t$_0$ contrast (days)", fmt="{:.2f}", colors=(ORANGE, BLUE))
    axes[0].set_title("Accuracy")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=2)
    dots(axes[1], names, {k: d.coverage.values for k, d in zip(keys, g)},
         "coverage of 95 % intervals", {k: d.coverage_se.values for k, d in zip(keys, g)},
         fmt="{:.3f}", colors=(ORANGE, BLUE))
    axes[1].axvline(0.95, color=INK, lw=1, ls="--")
    axes[1].set_title("Interval coverage (95 % CI)")
    letter(axes)
    save(fig, "fig3c_results")


def fig_3d():
    from spatiotemporal.examples.ex3d import DIAGNOSTICS
    a, t = arrays("3d"), table("3d_intervals")
    fig = plt.figure(figsize=(11.5, 6.4))
    gs = fig.add_gridspec(2, 6)
    ax = [fig.add_subplot(gs[0, :3]), fig.add_subplot(gs[0, 3:]), fig.add_subplot(gs[1, :2]),
          fig.add_subplot(gs[1, 2:4]), fig.add_subplot(gs[1, 4:])]
    fam = ["plot effect only", "separable", "non-separable"]
    dots(ax[0], t.rule, {f: t[f] for f in fam}, "coverage of 95 % intervals", show=False)
    ax[0].axvline(0.95, color=INK, lw=1, ls="--")
    ax[0].set_title("Coverage by true error structure")
    ax[0].legend(loc="upper center", bbox_to_anchor=(0.4, -0.2), ncols=3)
    o = np.argsort(-a["importance"])[:8]
    dots(ax[1], [DIAGNOSTICS[i] for i in o], {"i": a["importance"][o]}, "impurity importance",
         fmt="{:.2f}")
    ax[1].set_title("Diagnostics used by the classifier (top 8)")
    short = ["plot", "sep.", "non-sep."]
    for x, k, n in zip(ax[2:], ["aic", "bic", "classifier"], ["AIC", "BIC", "Classifier"]):
        M = a[f"confusion_{k}"]
        P = 100 * M / M.sum(1, keepdims=True)
        x.imshow(P, cmap=SEQ, vmin=0, vmax=100)
        for i, j in np.ndindex(3, 3):
            x.text(j, i, f"{P[i, j]:.0f}", ha="center", va="center",
                   color="white" if P[i, j] > 45 else INK)
        x.set_xticks(range(3), short)
        x.set_yticks(range(3), short)
        x.set(xlabel="named structure", ylabel="true structure",
              title=f"{n}: {100 * np.trace(M) / M.sum():.0f} % correct")
        x.grid(False)
    letter(ax)
    save(fig, "fig3d_results")


def fig_comparison():
    t = table("comparison")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4))
    for (n, d), c, m in zip(t.groupby("objective"), [BLUE, ORANGE, AQUA], "osD"):
        axes[0].plot(d.pilot, d.this_repository, m, color=c, ms=5, label=f"Objective {n}",
                     mec="white", mew=0.6)
        axes[1].plot(d.pilot, d.ratio, m, color=c, ms=5, mec="white", mew=0.6)
    lim = np.array([t.pilot.min() * 0.8, t.pilot.max() * 1.25])
    axes[0].plot(lim, lim, color=INK, lw=1, ls="--")
    axes[0].set(xscale="log", yscale="log", xlabel="value in the pilot study",
                ylabel="value from this repository", title="All tabulated quantities")
    axes[0].legend()
    axes[1].axhline(1, color=INK, lw=1, ls="--")
    axes[1].set(xscale="log", xlabel="value in the pilot study",
                ylabel="this repository / pilot", title="Ratio")
    letter(axes)
    save(fig, "fig0_comparison")


FIGURES = {**{k: globals()[f"fig_{k}"] for k in
              ("1a", "1b", "1c", "1d", "2a", "2b", "2c", "2d", "3a", "3b", "3c", "3d")},
           "comparison": fig_comparison}

if __name__ == "__main__":
    for key in sys.argv[1:] or FIGURES:
        FIGURES[key]()
