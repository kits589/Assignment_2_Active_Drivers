"""Section 2: exploratory and diagnostic analysis.

Everything here returns a table that ends up in Deliverable 1. The point is
that no later modelling decision should be unsupported by something printed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor

import config


# ------------------------------------------------- 2.1 unit of analysis
def dependence_structure(df: pd.DataFrame) -> pd.DataFrame:
    """Show that observations repeat, and at which scales."""
    rows = []
    for label, key in [
        ("zone", ["zone"]),
        ("date", ["date"]),
        ("hour of day", ["hour"]),
        ("zone-day", ["zone", "date"]),
        ("zone-week", ["zoneweek"]),
    ]:
        key = [k for k in key if k in df.columns]
        if not key:
            continue
        counts = df.groupby(key).size()
        rows.append(
            {
                "grouping": label,
                "n_groups": int(len(counts)),
                "obs_per_group_min": int(counts.min()),
                "obs_per_group_median": float(counts.median()),
                "obs_per_group_max": int(counts.max()),
            }
        )
    return pd.DataFrame(rows)


# ------------------------------------------------- 2.2 outcome variable
def outcome_summary(df: pd.DataFrame, outcome: str | None = None) -> pd.DataFrame:
    y = df[outcome or config.OUTCOME].astype(float)
    qs = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
    stats = {
        "n": len(y),
        "min": y.min(),
        "max": y.max(),
        "mean": y.mean(),
        "median": y.median(),
        "variance": y.var(ddof=1),
        "std_dev": y.std(ddof=1),
        "variance_to_mean_ratio": y.var(ddof=1) / y.mean(),
        "skewness": y.skew(),
        "kurtosis_excess": y.kurtosis(),
    }
    stats.update({f"q{int(q*100):02d}": y.quantile(q) for q in qs})
    return pd.DataFrame({"statistic": list(stats), "value": list(stats.values())})


def mean_variance_by_group(df: pd.DataFrame, by: str, outcome: str | None = None) -> pd.DataFrame:
    """Break the variance-to-mean ratio down by group to see where it comes from.

    If it's differences in level between groups doing the work, and not spread
    within them, then the "overdispersion" is a missing-covariate problem and
    switching count family won't fix it.
    """
    y = outcome or config.OUTCOME
    g = df.groupby(by)[y].agg(["count", "mean", "var"])
    g["variance_to_mean_ratio"] = g["var"] / g["mean"]
    return g.reset_index()


# -------------------------------------------------------- 2.3 zero check
def zero_check(df: pd.DataFrame, formula: str, outcome: str | None = None) -> dict:
    """Zeros we actually see vs the count a fitted Poisson expects."""
    y = df[outcome or config.OUTCOME].astype(float)
    res = smf.glm(formula, data=df, family=sm.families.Poisson()).fit()
    mu = np.asarray(res.fittedvalues, dtype=float)
    expected_zeros = float(np.exp(-mu).sum())
    return {
        "n_obs": int(len(y)),
        "observed_min": float(y.min()),
        "observed_zeros": int((y == 0).sum()),
        "observed_ones": int((y == 1).sum()),
        "poisson_expected_zeros": expected_zeros,
        "poisson_max_p_zero": float(np.exp(-mu).max()),
        "zero_truncation_appropriate": bool(y.min() >= 1),
        "zero_inflation_warranted": bool((y == 0).sum() > 0 and (y == 0).sum() > 1.5 * expected_zeros),
    }


# --------------------------------------------------- 2.4 predictor review
def predictor_summary(df: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    cols = cols or config.MAIN_TERMS
    rows = []
    for c in cols:
        s = df[c].astype(float)
        rows.append(
            {
                "variable": c,
                "n_unique": int(s.nunique()),
                "min": s.min(),
                "q25": s.quantile(0.25),
                "median": s.median(),
                "q75": s.quantile(0.75),
                "max": s.max(),
                "mean": s.mean(),
                "std_dev": s.std(ddof=1),
                "pct_zero": float((s == 0).mean() * 100),
                "skewness": s.skew(),
            }
        )
    return pd.DataFrame(rows)


def predictor_correlations(df: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    cols = (cols or config.MAIN_TERMS) + [config.OUTCOME]
    return df[cols].astype(float).corr()


def effective_sample_size(df: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    """How much independent information each predictor really carries.

    A zone-level constant only ever varies across zones, so it carries 8
    observations no matter how many rows the panel has. Easy thing to forget
    when the row count is in the tens of thousands.
    """
    cols = cols or config.MAIN_TERMS
    rows = []
    for c in cols:
        within_zone_sd = df.groupby("zone")[c].std(ddof=0).fillna(0.0)
        rows.append(
            {
                "variable": c,
                "n_rows": len(df),
                "n_distinct_values": int(df[c].nunique()),
                "varies_within_zone": bool((within_zone_sd > 1e-9).any()),
                "max_within_zone_sd": float(within_zone_sd.max()),
                "effective_n": int(df["zone"].nunique()) if not (within_zone_sd > 1e-9).any() else len(df),
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------- 3B multicollinearity
def vif_table(df: pd.DataFrame, rhs: str) -> pd.DataFrame:
    """Variance inflation factors for a patsy right-hand side."""
    X = patsy.dmatrix(rhs, df, return_type="dataframe")
    cols = [c for c in X.columns if c != "Intercept"]
    Xv = X[["Intercept"] + cols] if "Intercept" in X.columns else X
    vals = []
    for c in cols:
        i = list(Xv.columns).index(c)
        try:
            vals.append(float(variance_inflation_factor(Xv.values, i)))
        except Exception:
            vals.append(float("nan"))
    out = pd.DataFrame({"term": cols, "VIF": vals})
    out["concern"] = pd.cut(
        out["VIF"],
        bins=[-np.inf, 5, 10, np.inf],
        labels=["low (<5)", "moderate (5-10)", "serious (>10)"],
    ).astype(str)
    return out.sort_values("VIF", ascending=False).reset_index(drop=True)


def zone_fixed_effect_collinearity(df: pd.DataFrame) -> dict:
    """Check whether zone fixed effects swallow the zone-level predictors whole.

    They do, which is the reason this analysis can't control for zone identity
    and estimate a charger-distance effect at the same time. Pick one.
    """
    rhs_zone = f"C(zone) + {config.RAIN} + " + " + ".join(config.BINARIES)
    rhs_both = rhs_zone + f" + {config.DIST} + {config.DEMAND}"
    X1 = patsy.dmatrix(rhs_zone, df, return_type="dataframe")
    X2 = patsy.dmatrix(rhs_both, df, return_type="dataframe")
    r1, r2 = np.linalg.matrix_rank(X1.values), np.linalg.matrix_rank(X2.values)
    return {
        "rhs_with_zone_fe": rhs_zone,
        "n_cols_without_zone_level_vars": X1.shape[1],
        "rank_without_zone_level_vars": int(r1),
        "n_cols_with_zone_level_vars": X2.shape[1],
        "rank_with_zone_level_vars": int(r2),
        "added_columns": X2.shape[1] - X1.shape[1],
        "added_rank": int(r2 - r1),
        "perfectly_collinear": bool(r2 - r1 < X2.shape[1] - X1.shape[1]),
    }
