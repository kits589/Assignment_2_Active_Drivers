"""Does rain cut turnout, or shift length?

The hourly count drops either way, so the main model cannot separate them, and
the two want opposite incentives. ``driver_shifts.csv`` is one row per driver
per day, which can. Three outcomes against the same days and controls: turnout,
hours worked, rides completed.

Supplementary, not part of the main specification. Here because Deliverable 4
needs it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

import config

# The shift log runs past the end of the observational window and into two
# bonus experiments. Those are a different data-generating process, so they are
# excluded here exactly as they would be from any model.
OBSERVATIONAL_END = "2025-06-30"


def _driver_days() -> pd.DataFrame:
    """One row per driver per day, experiments removed, controls attached."""
    s = pd.read_csv(config.DATA_DIR / "driver_shifts.csv")
    s["dt"] = pd.to_datetime(s["date"])
    s = s[(s["phase"] == "none") & (s["dt"] <= OBSERVATIONAL_END)].copy()
    zones = pd.read_csv(config.DATA_DIR / "zones.csv")[["zone", "demand_weight"]]
    s = s.merge(zones, on="zone", how="left", validate="many_to_one")
    s["weekend"] = (s["dt"].dt.dayofweek >= 5).astype(int)
    return s


def margin_test() -> pd.DataFrame:
    """Rainfall against turnout, hours worked and rides completed.

    Poisson for turnout since it is a count, OLS for the two per-driver
    outcomes. All three cluster by date: rainfall is a city-wide daily shock.

    One row per outcome. Compare them on ``pct_change_per_mm``, not on
    ``coef_per_mm`` - those are on different scales.
    """
    s = _driver_days()
    rhs = "rain_mm_day + dist_to_charger_km + demand_weight + weekend"
    rows = []

    # Turnout has to be built at the zone-day level: it is a property of the
    # zone-day, not of an individual driver's row.
    day = (
        s.groupby(["date", "zone"])
        .agg(turnout=("driver_id", "nunique"),
             rain_mm_day=("rain_mm_day", "first"),
             dist_to_charger_km=("dist_to_charger_km", "median"),
             demand_weight=("demand_weight", "first"),
             weekend=("weekend", "first"))
        .reset_index()
    )
    pois = smf.glm(f"turnout ~ {rhs}", data=day,
                   family=sm.families.Poisson()).fit(
        cov_type="cluster", cov_kwds={"groups": day["date"]})
    beta = float(pois.params["rain_mm_day"])
    rows.append({
        "outcome": "turnout (drivers who worked)",
        "column": "distinct driver_id per zone-day",
        "model": "Poisson (log link)",
        "coef_per_mm": beta,
        "std_err": float(pois.bse["rain_mm_day"]),
        "p_value": float(pois.pvalues["rain_mm_day"]),
        "mean_dry": float(day.loc[day.rain_mm_day == 0, "turnout"].mean()),
        "mean_wet": float(day.loc[day.rain_mm_day > 0, "turnout"].mean()),
        # log link: a one-mm change multiplies the mean by exp(beta)
        "pct_change_per_mm": 100 * (np.exp(beta) - 1),
        "n": int(len(day)),
    })

    for label, dv in [("hours worked per driver", "shift_hours"),
                      ("rides completed per driver", "rides")]:
        m = smf.ols(f"{dv} ~ {rhs}", data=s).fit(
            cov_type="cluster", cov_kwds={"groups": s["date"]})
        b = float(m.params["rain_mm_day"])
        dry = float(s.loc[s.rain_mm_day == 0, dv].mean())
        rows.append({
            "outcome": label,
            "column": dv,
            "model": "OLS",
            "coef_per_mm": b,
            "std_err": float(m.bse["rain_mm_day"]),
            "p_value": float(m.pvalues["rain_mm_day"]),
            "mean_dry": dry,
            "mean_wet": float(s.loc[s.rain_mm_day > 0, dv].mean()),
            # linear: express as a share of the dry-day mean so the three
            # outcomes can be compared in one column
            "pct_change_per_mm": 100 * b / dry,
            "n": int(len(s)),
        })

    return pd.DataFrame(rows)


def margin_figure(tab: pd.DataFrame, name: str = "10_margin_check") -> "object":
    """Three panels: dry against wet means for each outcome."""
    import matplotlib.pyplot as plt

    from . import plots

    plots.style()
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    for ax, (_, r) in zip(axes, tab.iterrows()):
        vals = [r["mean_dry"], r["mean_wet"]]
        bars = ax.bar(["dry", "wet"], vals, width=0.55,
                      color=[plots.SERIES[0], plots.SERIES[1]],
                      edgecolor=plots.SURFACE, linewidth=2)
        for b, v in zip(bars, vals):
            ax.annotate(f"{v:,.2f}", (b.get_x() + b.get_width() / 2, v),
                        ha="center", va="bottom", fontsize=8.5,
                        color=plots.INK_2, xytext=(0, 3),
                        textcoords="offset points")
        sig = "p < 0.001" if r["p_value"] < 1e-3 else f"p = {r['p_value']:.2f}"
        ax.set_title(f"{r['outcome']}\n{r['pct_change_per_mm']:+.3f}% per mm, {sig}",
                     fontsize=9)
        lo, hi = min(vals), max(vals)
        pad = max((hi - lo) * 1.6, hi * 0.04)
        ax.set_ylim(max(0, lo - pad), hi + pad)
        ax.grid(axis="x", visible=False)
    fig.suptitle("Rain shortens the shift; it does not stop the turnout",
                 fontsize=10.5, color=plots.INK)
    fig.tight_layout()
    out = config.FIG_DIR / f"{name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out
