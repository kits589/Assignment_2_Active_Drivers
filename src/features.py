"""Build the model variables and the Stage 2 encodings.

Transformations become real columns instead of going inline in the patsy
formula. That way a CV refit on a training fold uses the same definition the
test fold gets. Splines are the one exception: ``bs()`` keeps its knots in the
design info, which is what you want, since each fold should re-place them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config


def add_features(panel: pd.DataFrame) -> pd.DataFrame:
    df = panel.copy()
    df["dt"] = pd.to_datetime(df["date"])
    df["dow"] = df["dt"].dt.dayofweek
    df["weekend"] = (df["dow"] >= 5).astype(int)
    df["peak_hour"] = df["hour"].isin(config.PEAK_HOURS).astype(int)
    df["peak_hour_wide"] = df["hour"].isin(config.PEAK_HOURS_WIDE).astype(int)

    # Clustering / grouping keys for Section 4.
    df["zoneday"] = df["zone"] + "|" + df["date"]
    df["week"] = df["dt"].dt.isocalendar().week.astype(int)
    df["zoneweek"] = df["zone"] + "|W" + df["week"].astype(str)

    # --- Stage 2 rainfall encodings -------------------------------------
    r = df[config.RAIN]
    df["rain_any"] = (r > 0).astype(int)              # occurrence
    df["rain_log"] = np.log1p(r)                      # diminishing returns
    df["rain_sq"] = r ** 2                            # quadratic curvature
    df["rain_sqrt"] = np.sqrt(r)
    # Intensity bands, kept interpretable for an operations audience.
    df["rain_band"] = pd.cut(
        r, bins=[-0.001, 0.0, 2.5, 7.5, np.inf], labels=["none", "light", "moderate", "heavy"]
    ).astype(str)

    # --- centred copies, used before forming interactions (Section 3B) ---
    for col in config.CONTINUOUS:
        df[f"{col}_c"] = df[col] - df[col].mean()
    df["rain_c_sq"] = df[f"{config.RAIN}_c"] ** 2

    return df


def centred_name(col: str) -> str:
    return f"{col}_c"


def build_frame() -> pd.DataFrame:
    """Full pipeline: load -> merge -> validate -> derive features."""
    from . import io_load

    raw = io_load.load_raw()
    panel = io_load.build_panel(raw)
    io_load.validate(panel)
    return add_features(panel)
