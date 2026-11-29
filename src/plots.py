"""Figures for the diagnostics and the model evaluation.

Three categorical colours, checked for colour-blind separation on every pair
(the all-pairs rule, since these are scatter and multi-line forms where any two
series can end up adjacent). The eight zones get a single-hue ramp plus direct
labels instead of eight hues, because ranking zones by size is a magnitude
question and hues would imply they are unordered categories. Nothing here uses
a second y-axis.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import config

# --- palette -------------------------------------------------------------
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
INK_MUTED = "#8a8982"
GRID = "#e4e3de"
SERIES = ("#2a78d6", "#eb6834", "#1baf7a")   # keep this order; don't cycle it
SEQ = ("#cfe0f5", "#9dc1ea", "#6ba1e0", "#2a78d6", "#1d5496", "#123363")
REF = "#6250d6"


def style() -> None:
    """Recessive axes, thin marks, ink-coloured text."""
    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": INK_MUTED,
            "axes.linewidth": 0.8,
            "axes.labelcolor": INK_2,
            "axes.titlecolor": INK,
            "axes.titlesize": 11,
            "axes.titleweight": "semibold",
            "axes.titlelocation": "left",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.7,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "lines.linewidth": 2.0,
            "lines.markersize": 5,
            "font.size": 10,
            "figure.dpi": 110,
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
        }
    )


def _save(fig, name: str):
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIG_DIR / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# ------------------------------------------------------- 2.2 outcome shape
def outcome_distribution(df: pd.DataFrame, name: str = "01_outcome_distribution"):
    """Observed counts against the Poisson law implied by the same mean."""
    from scipy import stats

    y = df[config.OUTCOME].astype(int)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))

    ax = axes[0]
    bins = np.arange(y.min(), y.max() + 2) - 0.5
    ax.hist(y, bins=bins, color=SERIES[0], edgecolor=SURFACE, linewidth=0.2)
    grid = np.arange(y.min(), y.max() + 1)
    ax.plot(grid, stats.poisson.pmf(grid, y.mean()) * len(y), color=REF, lw=2,
            label=f"Poisson($\\lambda$={y.mean():.1f})")
    ax.set(xlabel=config.OUTCOME.replace("_", " "), ylabel=config.UNIT_PLURAL,
           title=f"Distribution of {config.OUTCOME.replace('_', ' ')}")
    ax.legend(loc="upper right")
    ax.text(0.98, 0.70, f"mean {y.mean():.1f}\nvariance {y.var(ddof=1):.1f}\nvar/mean {y.var(ddof=1)/y.mean():.2f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=9, color=INK_2)

    ax = axes[1]
    ax.hist(np.log(y.clip(lower=1)), bins=40, color=SERIES[0], edgecolor=SURFACE, linewidth=0.2)
    ax.set(xlabel=f"log({config.OUTCOME.replace('_', ' ')})", ylabel=config.UNIT_PLURAL,
           title="Log scale, for reference")
    fig.tight_layout()
    return _save(fig, name)


def _declutter(ax, points, labels, fontsize=7.5, dy=11.0):
    """Spread point labels vertically so they stop colliding.

    The zone points bunch up along a near-straight line, so the labels get
    pushed apart in display coordinates and keep a short leader line home.
    """
    order = np.argsort([p[1] for p in points])
    placed: list[float] = []
    for i in order:
        x, yv = points[i]
        yd = ax.transData.transform((x, yv))[1]
        while any(abs(yd - q) < dy for q in placed):
            yd += dy
        placed.append(yd)
        offset = yd - ax.transData.transform((x, yv))[1]
        ax.annotate(
            labels[i],
            (x, yv),
            xytext=(9, offset),
            textcoords="offset points",
            fontsize=fontsize,
            color=INK_2,
            va="center",
            arrowprops=dict(arrowstyle="-", color=GRID, lw=0.7, shrinkA=0, shrinkB=2),
        )


def mean_variance(df: pd.DataFrame, name: str = "02_mean_variance"):
    """Mean against variance at zone level and cell level, with the Poisson line.

    Anything above the 45-degree line is overdispersed for a Poisson of that
    mean. Comparing the two panels is how you tell real overdispersion from the
    kind that disappears once you condition on covariates.
    """
    y = config.OUTCOME
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))

    for ax, by, title in [
        (axes[0], "zone", "By zone: between-zone level differences"),
        (axes[1], config.CELL_GROUP, "By homogeneous cell: within-cell spread"),
    ]:
        g = df.groupby(by)[y].agg(["mean", "var"]).dropna()
        order = g["mean"].rank(pct=True).to_numpy()
        colors = [SEQ[min(int(o * len(SEQ)), len(SEQ) - 1)] for o in order]
        ax.scatter(g["mean"], g["var"], s=40, c=colors, edgecolor=SURFACE, linewidth=0.8, zorder=3)

        # Per-panel limits from the data. A shared square axis leaves the cell
        # panel's cloud squashed into the bottom-left corner.
        xhi = float(g["mean"].max()) * 1.30 if by == "zone" else float(g["mean"].max()) * 1.12
        yhi = float(g["var"].max()) * 1.12
        ax.plot([0, max(xhi, yhi)], [0, max(xhi, yhi)], color=REF, lw=1.6, ls="--", zorder=2,
                label="equidispersion (variance = mean)")
        ax.set(xlabel="group mean", ylabel="group variance", title=title,
               xlim=(0, xhi), ylim=(0, yhi))
        ax.legend(loc="lower right")
        if by == "zone":
            _declutter(ax, list(zip(g["mean"], g["var"])), [str(z) for z in g.index])
    fig.tight_layout()
    return _save(fig, name)


# ---------------------------------------------------- 2.4 predictor review
def predictor_panels(df: pd.DataFrame, name: str = "03_predictors"):
    cols = config.CONTINUOUS
    fig, axes = plt.subplots(1, len(cols), figsize=(4.0 * len(cols), 3.4))
    axes = np.atleast_1d(axes)
    for ax, c in zip(axes, cols):
        s = df[c].astype(float)
        if s.nunique() <= 12:
            vc = s.value_counts().sort_index()
            ax.bar(range(len(vc)), vc.to_numpy(), color=SERIES[0], width=0.72,
                   edgecolor=SURFACE, linewidth=0.6)
            ax.set_xticks(range(len(vc)))
            ax.set_xticklabels([f"{v:g}" for v in vc.index], rotation=45, ha="right")
            ax.set_title(f"{c}\n({s.nunique()} distinct values only)")
        else:
            ax.hist(s, bins=50, color=SERIES[0], edgecolor=SURFACE, linewidth=0.2)
            ax.set_title(f"{c}\n({(s == 0).mean()*100:.0f}% exact zeros)")
        ax.set(xlabel=c.replace("_", " "), ylabel=config.UNIT_PLURAL)
    fig.tight_layout()
    return _save(fig, name)


def temporal_profile(df: pd.DataFrame, name: str = "04_temporal_profile"):
    """The time structure the calendar predictors are supposed to pick up.

    Left panel is the hour-of-day profile, or the weekly trend in the project
    that has no hour column.
    """
    y = config.OUTCOME
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))

    ax = axes[0]
    if getattr(config, "HOUR_COL", None):
        for i, (lab, sub) in enumerate(
            [("weekday", df[df.weekend == 0]), ("weekend", df[df.weekend == 1])]
        ):
            prof = sub.groupby(config.HOUR_COL)[y].mean()
            ax.plot(prof.index, prof.to_numpy(), color=SERIES[i], marker="o", label=lab)
            ax.annotate(lab, (prof.index[-1], prof.iloc[-1]), color=SERIES[i], fontsize=9,
                        xytext=(6, 0), textcoords="offset points", va="center")
        for h in config.PEAK_HOURS:
            ax.axvspan(h - 0.5, h + 0.5, color=SERIES[2], alpha=0.10, lw=0, zorder=0)
        ax.set(xlabel="hour of day", ylabel=f"mean {y.replace('_', ' ')}",
               title="Hour profile (shaded = peak hours used)")
        ax.legend(loc="lower left")
    else:
        for i, (lab, sub) in enumerate(
            [("weekday", df[df.weekend == 0]), ("weekend", df[df.weekend == 1])]
        ):
            prof = sub.groupby("week")[y].mean().sort_index()
            ax.plot(prof.index, prof.to_numpy(), color=SERIES[i], marker="o", ms=4, label=lab)
        ax.set(xlabel="ISO week of 2025", ylabel=f"mean {y.replace('_', ' ')}",
               title="Weekly trend (no hour resolution at this unit)")
        ax.legend(loc="lower left")

    ax = axes[1]
    prof = df.groupby("dow")[y].mean()
    labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    cols = [SERIES[0]] * 5 + [SERIES[1]] * 2
    ax.bar(range(7), prof.reindex(range(7)).to_numpy(), color=cols, width=0.72,
           edgecolor=SURFACE, linewidth=0.6)
    ax.set_xticks(range(7))
    ax.set_xticklabels(labels)
    ax.set(xlabel="day of week", ylabel=f"mean {y.replace('_', ' ')}", title="Weekday against weekend")
    ax.legend(handles=[Line2D([], [], color=SERIES[0], lw=6, label="weekday"),
                       Line2D([], [], color=SERIES[1], lw=6, label="weekend")], loc="lower left")
    fig.tight_layout()
    return _save(fig, name)


# -------------------------------------------------- Step B functional form
def _set_rain_derivatives(frame: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Recompute every rainfall-derived column from the rainfall column itself."""
    r = config.RAIN
    out = frame.copy()
    out["rain_any"] = (out[r] > 0).astype(int)
    out["rain_log"] = np.log1p(out[r])
    out["rain_sqrt"] = np.sqrt(out[r])
    out["rain_sq"] = out[r] ** 2
    out[f"{r}_c"] = out[r] - df[r].mean()
    out["rain_c_sq"] = out[f"{r}_c"] ** 2
    out["rain_band"] = pd.cut(
        out[r], bins=list(config.RAIN_BAND_BINS),
        labels=["none", "light", "moderate", "heavy"],
    ).astype(str)
    for extra in getattr(config, "EXTRA_RAIN_ENCODINGS", {}).values():
        if extra in df.columns and df[extra].nunique() <= 2:
            out[extra] = (out[r] > 0).astype(int)
    return out


def rain_response(df: pd.DataFrame, fits: dict, name: str = "05_rain_response",
                  max_rows: int = 4000):
    """Binned observed means with the competing fitted rainfall curves over them.

    Each curve is marginalised over the covariate distribution: set the whole
    sample to one rainfall value, predict, average, repeat along the grid. My
    first version evaluated at median covariates and the curves came out
    sitting about 8 drivers below the observed points. With zone sizes this
    skewed the median zone is nowhere near the average zone, so the figure
    looked like the model underpredicted badly when the levels just didn't
    match. Worth remembering before "fixing" this back.

    ``fits`` maps label -> fitted result. Only the first three get drawn; the
    palette has three validated slots and cycling it would break the contrast
    guarantees.
    """
    y = config.OUTCOME
    r = config.RAIN
    fig, ax = plt.subplots(figsize=(7.8, 4.4))

    # qcut on raw rainfall collapses, since most of the column is 0. Give zero
    # its own bin and quantile-bin the positive values separately.
    zero = df[df[r] <= 0]
    pos = df[df[r] > 0]
    rows = []
    if len(zero):
        rows.append({"x": 0.0, "m": float(zero[y].mean()), "n": len(zero)})
    if len(pos):
        q = pd.qcut(pos[r], q=min(12, max(pos[r].nunique() // 2, 2)), duplicates="drop")
        g = pos.groupby(q, observed=True).agg(x=(r, "mean"), m=(y, "mean"), n=(y, "size"))
        rows += g.to_dict("records")
    obs = pd.DataFrame(rows)
    ax.scatter(obs["x"], obs["m"], s=38, color=INK_MUTED, edgecolor=SURFACE, linewidth=0.9,
               zorder=3, label=f"observed ({len(obs)} rainfall bins)")

    base = df if len(df) <= max_rows else df.sample(max_rows, random_state=config.RANDOM_SEED)
    grid_vals = np.linspace(float(df[r].min()), float(df[r].quantile(0.999)), 60)

    for i, (label, res) in enumerate(list(fits.items())[:3]):
        curve = []
        try:
            for v in grid_vals:
                scen = base.copy()
                scen[r] = v
                scen = _set_rain_derivatives(scen, df)
                curve.append(float(np.mean(np.asarray(res.predict(scen), dtype=float))))
        except Exception:
            continue
        ax.plot(grid_vals, curve, color=SERIES[i], lw=2, label=label)

    ax.set(xlabel=f"{r} (mm)", ylabel=f"expected {y.replace('_', ' ')}",
           title="Rainfall response, averaged over the observed zone mix")
    ax.legend(loc="lower left", ncol=2)
    fig.tight_layout()
    return _save(fig, name)


def residual_diagnostics(res, df: pd.DataFrame, name: str = "06_residuals"):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    mu = np.asarray(res.fittedvalues, dtype=float)
    pr = np.asarray(res.resid_pearson, dtype=float)
    y = df[config.OUTCOME].astype(float).to_numpy()

    ax = axes[0]
    ax.scatter(mu, pr, s=6, color=SERIES[0], alpha=0.18, edgecolor="none")
    ax.axhline(0, color=REF, lw=1.4, ls="--")
    ax.set(xlabel="fitted mean", ylabel="Pearson residual", title="Residuals against fitted mean")

    ax = axes[1]
    b = pd.DataFrame({"mu": mu, "y": y})
    b["bin"] = pd.qcut(b["mu"], q=25, duplicates="drop")
    g = b.groupby("bin", observed=True).agg(mu=("mu", "mean"), v=("y", "var"))
    ax.scatter(g["mu"], g["v"], s=34, color=SERIES[0], edgecolor=SURFACE, linewidth=0.8, zorder=3)
    lim = [0, float(max(g["mu"].max(), g["v"].max())) * 1.08]
    ax.plot(lim, lim, color=REF, lw=1.6, ls="--", label="variance = mean")
    ax.set(xlabel="fitted mean (binned)", ylabel="observed variance",
           title="Conditional mean against variance")
    ax.legend(loc="upper left")

    ax = axes[2]
    ax.scatter(mu, y, s=6, color=SERIES[0], alpha=0.18, edgecolor="none")
    lim = [0, float(max(mu.max(), y.max())) * 1.05]
    ax.plot(lim, lim, color=REF, lw=1.6, ls="--", label="perfect prediction")
    ax.set(xlabel="predicted", ylabel="observed", title="Observed against predicted",
           xlim=lim, ylim=lim)
    ax.legend(loc="upper left")
    fig.tight_layout()
    return _save(fig, name)


# ------------------------------------------------------------ IRR forest
def irr_forest(coefs: pd.DataFrame, models: list[str], terms: list[str],
               name: str = "07_irr_forest", title: str = "Incidence rate ratios"):
    """One row per term, one coloured marker per model, 95% intervals drawn."""
    d = coefs[coefs["model"].isin(models) & coefs["term"].isin(terms)].copy()
    terms = [t for t in terms if t in set(d["term"])]
    models = [m for m in models if m in set(d["model"])][:3]

    fig, ax = plt.subplots(figsize=(8.2, 0.72 * len(terms) * max(len(models), 1) + 1.8))
    offs = np.linspace(0.26, -0.26, len(models)) if len(models) > 1 else [0.0]
    for mi, m in enumerate(models):
        for ti, t in enumerate(terms):
            row = d[(d["model"] == m) & (d["term"] == t)]
            if row.empty:
                continue
            row = row.iloc[0]
            ypos = ti + offs[mi]
            ax.plot([row["IRR_ci_lo"], row["IRR_ci_hi"]], [ypos, ypos],
                    color=SERIES[mi], lw=2, solid_capstyle="round", zorder=2)
            ax.plot([row["IRR"]], [ypos], marker="o", ms=8, color=SERIES[mi],
                    markeredgecolor=SURFACE, markeredgewidth=1.6, zorder=3)
    ax.axvline(1.0, color=REF, lw=1.4, ls="--", zorder=1, label="no association (IRR = 1)")
    ax.set_yticks(range(len(terms)))
    ax.set_yticklabels([t.replace("_", " ") for t in terms])
    ax.invert_yaxis()
    ax.set(xlabel="incidence rate ratio (log scale)", title=title)
    ax.set_xscale("log")
    ax.grid(axis="y", visible=False)
    handles = [Line2D([], [], color=SERIES[i], lw=2, marker="o", ms=7, label=m)
               for i, m in enumerate(models)]
    handles.append(Line2D([], [], color=REF, lw=1.4, ls="--", label="IRR = 1"))
    ax.legend(handles=handles, loc="lower right")
    fig.tight_layout()
    return _save(fig, name)


def interaction_effect(marg: pd.DataFrame, name: str = "08_interaction",
                       title: str = "Rainfall effect by moderator value"):
    """Rain effect with its interval across values of the moderating variable."""
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    x = np.arange(len(marg))
    ax.fill_between(x, marg["IRR_ci_lo"], marg["IRR_ci_hi"], color=SERIES[0], alpha=0.16, lw=0)
    ax.plot(x, marg["IRR_per_mm"], color=SERIES[0], marker="o", lw=2)
    ax.axhline(1.0, color=REF, lw=1.4, ls="--", label="no association")
    for xi, r in zip(x, marg.itertuples()):
        ax.annotate(f"{r.IRR_per_mm:.4f}", (xi, r.IRR_per_mm), fontsize=8.5, color=INK_2,
                    xytext=(0, 9), textcoords="offset points", ha="center")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r.at}\n({r.moderator_value:g})" for r in marg.itertuples()])
    ax.set(xlabel=str(marg["moderator"].iloc[0]).replace("_", " "),
           ylabel="IRR per additional mm of rain", title=title)
    ax.legend(loc="lower left")
    fig.tight_layout()
    return _save(fig, name)


def cv_error(cmp: pd.DataFrame, name: str = "09_cv_error",
             title: str = "Out-of-sample error by model and split"):
    """Grouped bars: one group per model, one bar per validation split."""
    splits = list(dict.fromkeys(cmp["split"]))[:3]
    models = list(dict.fromkeys(cmp["model"]))
    fig, ax = plt.subplots(figsize=(max(7.0, 1.5 * len(models) + 2), 4.0))
    w = 0.8 / max(len(splits), 1)
    for si, s in enumerate(splits):
        sub = cmp[cmp["split"] == s].set_index("model").reindex(models)
        xs = np.arange(len(models)) + si * w - 0.4 + w / 2
        ax.bar(xs, sub["rmse"].to_numpy(), width=w * 0.88, color=SERIES[si],
               edgecolor=SURFACE, linewidth=1.0, label=s)
    ax.set_xticks(np.arange(len(models)))
    ax.set_xticklabels([m.replace(" ", "\n") for m in models], fontsize=8.5)
    ax.set(ylabel="out-of-sample RMSE", title=title)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    fig.tight_layout()
    return _save(fig, name)
