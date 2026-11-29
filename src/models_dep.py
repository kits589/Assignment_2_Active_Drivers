"""Section 4: dealing with the fact that observations repeat.

Three routes, all reported: cluster-robust SEs, GEE with competing working
correlations, and a hierarchical cross-check fitted on the log scale.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.genmod.cov_struct import Autoregressive, Exchangeable, Independence

import config

from . import models_count, reporting


# --------------------------------------- cluster-robust standard errors
def cluster_variants(df: pd.DataFrame, formula: str, kind: str = "poisson") -> pd.DataFrame:
    """One set of coefficients, five increasingly cautious sets of SEs."""
    frames = [
        reporting.coef_table(
            models_count.fit(kind, df, formula), model="naive SEs", stage="4. dependence"
        ),
        reporting.coef_table(
            models_count.fit_quasipoisson(df, formula),
            model="quasi-Poisson (dispersion-scaled)",
            stage="4. dependence",
        ),
    ]
    for label, key in config.CLUSTER_SPECS.items():
        res = models_count.fit(kind, df, formula, cov_type="cluster", groups=df[key])
        frames.append(
            reporting.coef_table(
                res,
                model=f"cluster by {label} (G={df[key].nunique()})",
                stage="4. dependence",
            )
        )
    return pd.concat(frames, ignore_index=True)


def se_inflation(cluster_table: pd.DataFrame) -> pd.DataFrame:
    """How much each clustered SE grew against the naive one, term by term."""
    base = cluster_table[cluster_table["model"] == "naive SEs"].set_index("term")["std_err"]
    out = cluster_table.copy()
    out["se_naive"] = out["term"].map(base)
    out["se_ratio_vs_naive"] = out["std_err"] / out["se_naive"]
    return out[
        ["model", "term", "coef", "se_naive", "std_err", "se_ratio_vs_naive", "p_value"]
    ].reset_index(drop=True)


# ------------------------------------------------------------------ GEE
COV_STRUCTS = {
    "independence": Independence,
    "exchangeable": Exchangeable,
    "AR(1)": Autoregressive,
}


def gee_variants(df: pd.DataFrame, formula: str, structures: list[str] | None = None):
    """Fit GEE under each working correlation, rank by QIC.

    QIC and not AIC/BIC: GEE maximises a quasi-likelihood, for which those two
    simply aren't defined.
    """
    structures = structures or list(COV_STRUCTS)

    def _fit(name):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return sm.GEE.from_formula(
                formula,
                groups=config.GEE_GROUP,
                time=config.GEE_TIME,
                data=df,
                family=sm.families.Poisson(),
                cov_struct=COV_STRUCTS[name](),
            ).fit()

    # Every QIC has to be computed at the same scale or the comparison is
    # meaningless (statsmodels warns about exactly this). Fit independence
    # first and reuse its scale for all of them.
    ref = _fit("independence")
    try:
        common_scale = float(ref.scale)
    except Exception:
        common_scale = None

    coefs, stats, fitted = [], [], {}
    for name in structures:
        res = ref if name == "independence" else _fit(name)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                qic = float(res.qic(scale=common_scale)[0]) if common_scale else float(res.qic()[0])
        except Exception:
            qic = float("nan")
        label = f"GEE {name}"
        coefs.append(reporting.coef_table(res, model=label, stage="4. dependence"))
        st = reporting.fit_stats(res, model=label, stage="4. dependence", qic=qic)
        st["working_correlation"] = name
        st["n_groups"] = int(df[config.GEE_GROUP].nunique())
        stats.append(st)
        fitted[name] = res
    return pd.concat(coefs, ignore_index=True), pd.DataFrame(stats), fitted


# --------------------------------------------------- hierarchical model
def mixed_log_outcome(df: pd.DataFrame, rhs: str, group: str | None = None):
    """Random-intercept cross-check, fitted on log(count).

    A Poisson mixed model is the textbook choice, and it is what I tried first.
    The variational Bayes GLMM in statsmodels will not converge on a panel this
    size under any start value or scaling I could find (see the README). Since
    the counts are strictly positive and nowhere near zero, a linear mixed
    model on the log scale gets at the one thing I need from this fit: what
    share of the leftover variation lives at the group level. Predictor
    inference stays with GEE and the cluster-robust fits.
    """
    group = group or config.MIXED_GROUP
    d = df.copy()
    d["_log_y"] = np.log(d[config.OUTCOME].astype(float))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = smf.mixedlm(f"_log_y ~ {rhs}", d, groups=d[group]).fit()
    g_var = float(np.asarray(res.cov_re)[0, 0])
    r_var = float(res.scale)
    return res, {
        "group": group,
        "n_groups": int(d[group].nunique()),
        "group_variance": g_var,
        "residual_variance": r_var,
        "icc": g_var / (g_var + r_var),
        "log_lik": float(res.llf),
    }
