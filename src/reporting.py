"""Turn fitted results into the coefficient / IRR / CI tables the brief requires."""
from __future__ import annotations

import numpy as np
import pandas as pd

# These aren't rate ratios. Don't exponentiate them.
NUISANCE = {"alpha", "lnalpha", "Group Var", "scale"}


def coef_table(res, model: str = "", stage: str = "", alpha: float = 0.05) -> pd.DataFrame:
    """Coefficients, incidence rate ratios and 95% intervals.

    IRR = exp(beta). Build the interval on the log scale and exponentiate the
    endpoints; computing it directly on the IRR scale would make it symmetric,
    which it isn't.
    """
    params = pd.Series(res.params)
    bse = pd.Series(res.bse).reindex(params.index)
    try:
        ci = pd.DataFrame(res.conf_int(alpha=alpha)).reindex(params.index)
        lo, hi = ci.iloc[:, 0], ci.iloc[:, 1]
    except Exception:
        z = 1.959963984540054
        lo, hi = params - z * bse, params + z * bse

    with np.errstate(divide="ignore", invalid="ignore"):
        zval = params / bse
    try:
        pval = pd.Series(res.pvalues).reindex(params.index)
    except Exception:
        from scipy import stats

        pval = pd.Series(2 * stats.norm.sf(np.abs(zval)), index=params.index)

    out = pd.DataFrame(
        {
            "stage": stage,
            "model": model,
            "term": params.index,
            "coef": params.values,
            "std_err": bse.values,
            "z": zval.values,
            "p_value": pval.values,
            "ci_lo": lo.values,
            "ci_hi": hi.values,
        }
    )
    is_beta = ~out["term"].isin(NUISANCE)
    for src, dst in (("coef", "IRR"), ("ci_lo", "IRR_ci_lo"), ("ci_hi", "IRR_ci_hi")):
        out[dst] = np.where(is_beta, np.exp(out[src]), np.nan)
    return out.reset_index(drop=True)


def dispersion(res) -> float:
    """Pearson chi-square divided by residual degrees of freedom."""
    try:
        pr = np.asarray(res.resid_pearson, dtype=float)
        dfr = float(getattr(res, "df_resid", np.nan))
        return float(np.nansum(pr ** 2) / dfr)
    except Exception:
        return float("nan")


def fit_stats(res, model: str = "", stage: str = "", qic: float | None = None) -> dict:
    """Log-likelihood, AIC, BIC, dispersion and parameter count where defined."""

    def g(attr):
        try:
            v = float(getattr(res, attr))
            return v if np.isfinite(v) else np.nan
        except Exception:
            return np.nan

    k = np.nan
    for attr in ("df_model",):
        v = g(attr)
        if np.isfinite(v):
            k = v + 1  # plus the intercept
            break
    if not np.isfinite(k):
        k = float(len(np.atleast_1d(res.params)))

    return {
        "stage": stage,
        "model": model,
        "log_lik": g("llf"),
        "aic": g("aic"),
        "bic": g("bic"),
        "qic": np.nan if qic is None else float(qic),
        "dispersion": dispersion(res),
        "n_params": k,
        "n_obs": g("nobs"),
    }


def tidy_irr(df: pd.DataFrame, terms: list[str] | None = None, digits: int = 4) -> pd.DataFrame:
    """Compact presentation table: one row per term, IRR with its interval."""
    d = df[~df["term"].isin(NUISANCE)].copy()
    if terms is not None:
        d = d[d["term"].isin(terms)]
    d["IRR [95% CI]"] = [
        f"{r.IRR:.{digits}f} [{r.IRR_ci_lo:.{digits}f}, {r.IRR_ci_hi:.{digits}f}]"
        for r in d.itertuples()
    ]
    d["coef (SE)"] = [f"{r.coef:.{digits}f} ({r.std_err:.{digits}f})" for r in d.itertuples()]
    keep = ["stage", "model", "term", "coef (SE)", "IRR [95% CI]", "p_value"]
    return d[keep].reset_index(drop=True)


def save(df: pd.DataFrame, path, index: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index)


def md_table(df: pd.DataFrame, floatfmt: str = "%.4f") -> str:
    """Markdown rendering without a tabulate dependency."""
    d = df.copy()
    for c in d.columns:
        is_float = pd.api.types.is_float_dtype(d[c])
        # pandas 3.0 keeps NA as NA through .astype(str), so an object column
        # with missing values still hands you floats and the join below dies.
        # Convert cell by cell.
        d[c] = [
            ""
            if v is None or (isinstance(v, float) and pd.isna(v))
            else (floatfmt % v if is_float else str(v))
            for v in d[c]
        ]
    head = "| " + " | ".join(d.columns) + " |"
    rule = "| " + " | ".join("---" for _ in d.columns) + " |"
    rows = ["| " + " | ".join(r) + " |" for r in d.itertuples(index=False)]
    return "\n".join([head, rule, *rows])
