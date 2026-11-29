"""Section 6: leakage-safe out-of-sample validation.

Shuffle the rows and you end up with 9am and 10am of the same zone-day either
side of the split. Supply is heavily autocorrelated within a zone-day, so the
test answer is already sitting in the training set and the score comes out
flattering. Two splits below, one for each leakage channel (time, and zone).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

import config

from . import models_count


# ------------------------------------------------------------------ splits
def rolling_origin_folds(
    df: pd.DataFrame,
    min_train_weeks: int | None = None,
    n_folds: int | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding window: train on weeks up to k, test on week k+1.

    Nothing from the future ever reaches a training set.
    """
    min_train_weeks = min_train_weeks or config.CV_MIN_TRAIN_WEEKS
    n_folds = n_folds or config.CV_N_FOLDS

    d = df.reset_index(drop=True)
    # Count weeks from the first date in the panel. Using the ISO week number
    # would reorder the folds if the series crossed a new year.
    origin = d[config.TIME_COL].min()
    wk = ((d[config.TIME_COL] - origin).dt.days // 7).to_numpy()
    weeks = np.sort(np.unique(wk))

    folds = []
    for k in range(min_train_weeks, len(weeks)):
        tr = np.where(wk < weeks[k])[0]
        te = np.where(wk == weeks[k])[0]
        if len(tr) and len(te):
            folds.append((tr, te))
    return folds[-n_folds:] if n_folds and len(folds) > n_folds else folds


def leave_one_zone_out(df: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    """One fold per zone. The only honest test of the zone-level predictors.

    ``demand_weight`` and charger distance don't vary inside a zone, so as long
    as every zone appears in training the model is never actually extrapolating
    on them. Hold a whole zone out and it has to.
    """
    d = df.reset_index(drop=True)
    z = d[config.ZONE_COL].to_numpy()
    return [
        (np.where(z != zone)[0], np.where(z == zone)[0])
        for zone in sorted(pd.unique(z))
    ]


def random_rows_unsafe(df: pd.DataFrame, n_folds: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    """A leaky random split. Here on purpose, to size the optimism it buys.

    Reported next to the safe splits for contrast. Never used for selection.
    """
    rng = np.random.default_rng(config.RANDOM_SEED)
    idx = rng.permutation(len(df))
    parts = np.array_split(idx, n_folds)
    return [(np.setdiff1d(idx, p), p) for p in parts]


SPLITS = {
    "rolling origin (week ahead)": rolling_origin_folds,
    "leave-one-zone-out": leave_one_zone_out,
}


# -------------------------------------------------------------- evaluation
def _metrics(y: np.ndarray, yhat: np.ndarray) -> dict:
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    err = y - yhat
    with np.errstate(divide="ignore", invalid="ignore"):
        mape = np.nanmean(np.abs(err) / np.where(y == 0, np.nan, y)) * 100
    return {
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "mape": float(mape),
        "bias": float(np.mean(err)),
        "n_test": int(len(y)),
    }


def cross_validate(
    df: pd.DataFrame,
    formula: str,
    kind: str = "poisson",
    folds: list[tuple[np.ndarray, np.ndarray]] | None = None,
    split: str = "rolling origin (week ahead)",
) -> tuple[dict, pd.DataFrame]:
    """Refit on each training block, score on the held-out one.

    Everything is re-estimated per fold, spline knots and the NB alpha
    included. Fitting those once on the full data would be a subtle leak.
    """
    d = df.reset_index(drop=True)
    folds = folds if folds is not None else SPLITS[split](d)
    outcome = config.OUTCOME

    rows = []
    for i, (tr, te) in enumerate(folds):
        train, test = d.iloc[tr], d.iloc[te]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = models_count.fit(kind, train, formula)
                yhat = models_count.predict_mean(res, kind, test)
            m = _metrics(test[outcome].to_numpy(), yhat)
        except Exception as exc: # fold can be unidentified, e.g. a rain band with no rows
            m = {"rmse": np.nan, "mae": np.nan, "mape": np.nan, "bias": np.nan,
                 "n_test": int(len(te)), "error": type(exc).__name__}
        m.update({"fold": i, "n_train": int(len(tr))})
        rows.append(m)

    per_fold = pd.DataFrame(rows)
    summary = {
        "split": split,
        "kind": kind,
        "n_folds": int(len(folds)),
        # Weight folds by test size, not equally. This is the error a planner
        # would actually see over the whole evaluation window.
        "rmse": float(
            np.sqrt(np.nansum(per_fold["rmse"] ** 2 * per_fold["n_test"]) / per_fold["n_test"].sum())
        ),
        "mae": float(np.nansum(per_fold["mae"] * per_fold["n_test"]) / per_fold["n_test"].sum()),
        "mape": float(np.nansum(per_fold["mape"] * per_fold["n_test"]) / per_fold["n_test"].sum()),
        "rmse_fold_sd": float(per_fold["rmse"].std(ddof=1)),
        "n_failed_folds": int(per_fold.get("error", pd.Series(dtype=object)).notna().sum())
        if "error" in per_fold
        else 0,
    }
    return summary, per_fold


def compare(
    df: pd.DataFrame,
    specs: dict[str, tuple[str, str]],
    splits: list[str] | None = None,
) -> pd.DataFrame:
    """Score several (name -> (formula, kind)) specifications on each split."""
    splits = splits or list(SPLITS)
    rows = []
    for split in splits:
        folds = SPLITS[split](df.reset_index(drop=True))
        for name, (formula, kind) in specs.items():
            s, _ = cross_validate(df, formula, kind=kind, folds=folds, split=split)
            s["model"] = name
            rows.append(s)
    out = pd.DataFrame(rows)
    cols = ["split", "model", "kind", "n_folds", "rmse", "mae", "mape", "rmse_fold_sd"]
    return out[cols + [c for c in out.columns if c not in cols]]
