"""Load, merge and validate the zone-hour panel.

Section 2.1 of the brief: pin down the unit of analysis and show whether
observations repeat. The asserts in here aren't defensive boilerplate. Each one
is a structural claim the write-up leans on, so if one trips, the write-up is
wrong and I want to know immediately.
"""
from __future__ import annotations

import pandas as pd

import config


def load_raw() -> dict[str, pd.DataFrame]:
    """Read the source CSVs that this project uses."""
    d = config.DATA_DIR
    return {
        "ops": pd.read_csv(d / "hourly_ops2.csv"),
        "zones": pd.read_csv(d / "zones.csv"),
        "rainfall": pd.read_csv(d / "hourly_rainfall.csv"),
        "stations": pd.read_csv(d / "charging_stations.csv"),
    }


def build_panel(raw: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    """Return the analysis panel: one row per zone-date-hour."""
    raw = raw if raw is not None else load_raw()
    ops, zones = raw["ops"].copy(), raw["zones"].copy()

    missing = set(ops["zone"]) - set(zones["zone"])
    if missing:
        raise ValueError(f"zones.csv is missing zone definitions for: {sorted(missing)}")

    panel = ops.merge(
        zones[["zone", config.DEMAND, config.DIST]], on="zone", how="left", validate="many_to_one"
    )
    if len(panel) != len(ops):
        raise ValueError("zone merge changed the row count - zones.csv is not unique by zone")
    return panel


def validate(panel: pd.DataFrame) -> dict[str, object]:
    """Assert the structural facts the analysis depends on; return them for the report."""
    key = ["date", "hour", "zone"]
    dup = int(panel.duplicated(key).sum())
    if dup:
        raise ValueError(f"{dup} duplicate {config.UNIT_LABEL} rows on {key}")

    nulls = panel.isna().sum()
    if nulls.any():
        raise ValueError(f"unexpected missing values: {nulls[nulls > 0].to_dict()}")

    y = panel[config.OUTCOME]
    if y.min() < 0:
        raise ValueError("negative counts in the outcome")

    n_zones, n_dates, n_hours = panel["zone"].nunique(), panel["date"].nunique(), panel["hour"].nunique()
    facts = {
        "rows": len(panel),
        "n_zones": n_zones,
        "n_dates": n_dates,
        "n_hours": n_hours,
        "balanced": len(panel) == n_zones * n_dates * n_hours,
        "date_min": panel["date"].min(),
        "date_max": panel["date"].max(),
        "hours_observed": sorted(panel["hour"].unique().tolist()),
        "rows_per_zone": int(panel["zone"].value_counts().iloc[0]),
        "rows_per_date": int(panel["date"].value_counts().iloc[0]),
        "outcome_min": int(y.min()),
        "outcome_max": int(y.max()),
        "n_zero_outcome": int((y == 0).sum()),
        # Feeds Section 2.4. Both zone-level predictors take one value per
        # zone, so these come back as 8 and not 26,064. Worth asserting.
        "n_unique_demand_weight": int(panel[config.DEMAND].nunique()),
        "n_unique_dist": int(panel[config.DIST].nunique()),
        "rain_constant_across_zones": bool(
            (panel.groupby(["date", "hour"])[config.RAIN].nunique() == 1).all()
        ),
    }
    return facts


def rainfall_source_comparison(raw: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    """Compare the three rainfall series sitting in the data folder.

    They disagree badly enough that picking one is a modelling decision I have
    to defend, not a merge I can do quietly and move on from.
    """
    raw = raw if raw is not None else load_raw()
    d = config.DATA_DIR
    shifts = pd.read_csv(d / "driver_shifts.csv", usecols=["date", "rain_mm_day"])

    ops_day = raw["ops"].groupby("date")[config.RAIN].sum().rename("ops_hourly_daily_total")
    rf_day = raw["rainfall"].groupby("date")["rain_mm"].sum().rename("hourly_rainfall_daily_total")
    sh_day = shifts.groupby("date")["rain_mm_day"].mean().rename("shifts_rain_mm_day")

    merged = pd.concat([ops_day, rf_day, sh_day], axis=1).dropna()
    return merged.corr()
