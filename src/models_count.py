"""Step A of the brief: the count-model family.

Poisson, Negative Binomial, and the zero-truncated versions of both, plus the
dispersion diagnostics you need to pick between them.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.discrete.truncated_model import (
    TruncatedLFNegativeBinomialP,
    TruncatedLFPoisson,
)

KINDS = ("poisson", "quasipoisson", "nb", "ztp", "ztnb")


# ----------------------------------------------------------------- Poisson
def fit_poisson(df: pd.DataFrame, formula: str, cov_type: str | None = None, groups=None):
    kw = {}
    if cov_type == "cluster":
        kw = {"cov_type": "cluster", "cov_kwds": {"groups": np.asarray(groups)}}
    elif cov_type:
        kw = {"cov_type": cov_type}
    return smf.glm(formula, data=df, family=sm.families.Poisson()).fit(**kw)


def fit_quasipoisson(df: pd.DataFrame, formula: str, cov_type: str | None = None, groups=None):
    """Poisson mean model, variance scaled by the Pearson dispersion.

    Works whichever side of 1 the dispersion lands on. The NB cannot do that:
    under underdispersion its alpha hits the lower boundary and the family
    collapses back to Poisson. Coefficients here match Poisson exactly; only
    the SEs move, by a factor of sqrt(scale).
    """
    kw = {"scale": "X2"}
    if cov_type == "cluster":
        kw = {"cov_type": "cluster", "cov_kwds": {"groups": np.asarray(groups)}}
    elif cov_type:
        kw = {"cov_type": cov_type}
    return smf.glm(formula, data=df, family=sm.families.Poisson()).fit(**kw)


# -------------------------------------------------------- Negative Binomial
def estimate_alpha(df: pd.DataFrame, formula: str) -> tuple[float, object]:
    """ML estimate of the NB2 dispersion. Leaving alpha at 1 misfits badly here."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sm.NegativeBinomial.from_formula(formula, data=df, loglike_method="nb2").fit(disp=0)
    return float(res.params["alpha"]), res


def fit_nb(
    df: pd.DataFrame,
    formula: str,
    alpha: float | None = None,
    cov_type: str | None = None,
    groups=None,
):
    """NB2 via GLM with alpha fixed at its MLE. Needed for cluster-robust SEs."""
    if alpha is None:
        alpha, _ = estimate_alpha(df, formula)
    alpha = max(float(alpha), 1e-10)
    kw = {}
    if cov_type == "cluster":
        kw = {"cov_type": "cluster", "cov_kwds": {"groups": np.asarray(groups)}}
    elif cov_type:
        kw = {"cov_type": cov_type}
    res = smf.glm(
        formula, data=df, family=sm.families.NegativeBinomial(alpha=alpha)
    ).fit(**kw)
    res._alpha_used = alpha
    return res


# ------------------------------------------------------------ zero-truncated
def fit_ztp(df: pd.DataFrame, formula: str):
    """Zero-truncated Poisson. Likelihood is conditioned on Y >= 1."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return TruncatedLFPoisson.from_formula(formula, data=df, truncation=0).fit(disp=0)


def fit_ztnb(df: pd.DataFrame, formula: str):
    """Zero-truncated NB2.

    Warm start required: see below.
    """
    # From a cold start this walks off to llf = nan. Starting it at the
    # untruncated NB2 solution and switching to BFGS gets it to converge.
    # Both of those are load-bearing, so don't "simplify" them away.
    _, nb_mle = estimate_alpha(df, formula)
    start = np.asarray(nb_mle.params, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = TruncatedLFNegativeBinomialP.from_formula(formula, data=df, truncation=0).fit(
            start_params=start, method="bfgs", maxiter=2000, disp=0
        )
    if not np.isfinite(getattr(res, "llf", np.nan)):
        alpha = float(nb_mle.params.get("alpha", float("nan")))
        raise RuntimeError(
            "zero-truncated NB failed to converge to a finite log-likelihood "
            f"(NB2 alpha = {alpha:.3g}). When alpha is pinned at its lower boundary "
            "the data are not overdispersed and the Negative Binomial family "
            "degenerates to Poisson, so this model is not identified. Use the "
            "quasi-Poisson fit instead."
        )
    return res


FITTERS = {
    "poisson": fit_poisson,
    "quasipoisson": fit_quasipoisson,
    "nb": fit_nb,
    "ztp": fit_ztp,
    "ztnb": fit_ztnb,
}


def fit(kind: str, df: pd.DataFrame, formula: str, **kw):
    if kind not in FITTERS:
        raise ValueError(f"unknown model kind {kind!r}; expected one of {KINDS}")
    if kind in ("ztp", "ztnb"):
        return FITTERS[kind](df, formula)          # truncated models take no cov_type
    return FITTERS[kind](df, formula, **kw)


# ------------------------------------------------------------- prediction
def predict_mean(res, kind: str, newdata: pd.DataFrame) -> np.ndarray:
    """Expected count on the observed scale, for the out-of-sample scoring.

    For the truncated models the right target is E[Y | Y>=1] = mu / (1 - P(0)),
    not mu. Predicting mu here would quietly bias every truncated fit low.
    """
    if kind in ("poisson", "quasipoisson", "nb"):
        return np.asarray(res.predict(newdata), dtype=float)

    mu = np.asarray(res.predict(newdata, which="mean-main"), dtype=float)
    if kind == "ztp":
        p0 = np.exp(-mu)
    else:
        a = float(res.params.get("alpha", 0.0))
        if a <= 0:
            p0 = np.exp(-mu)
        else:
            # NB2 with mean mu and dispersion alpha: P(0) = (1 + alpha*mu)^(-1/alpha)
            p0 = np.power(1.0 + a * mu, -1.0 / a)
    return mu / np.clip(1.0 - p0, 1e-12, None)


# ------------------------------------------------------------ diagnostics
def dispersion_report(res_poisson) -> dict:
    """Dispersion diagnostics for Section 3, 'Assess Overdispersion'."""
    pr = np.asarray(res_poisson.resid_pearson, dtype=float)
    dfr = float(res_poisson.df_resid)
    pearson_chi2 = float(np.nansum(pr ** 2))
    ratio = pearson_chi2 / dfr
    return {
        "pearson_chi2": pearson_chi2,
        "df_resid": dfr,
        "pearson_dispersion": ratio,
        "deviance_dispersion": float(res_poisson.deviance / dfr),
        # Two-sided: dispersion can miss in either direction here.
        "p_value_vs_chi2": float(2 * min(stats.chi2.sf(pearson_chi2, dfr),
                                         stats.chi2.cdf(pearson_chi2, dfr))),
        "verdict": _verdict(ratio),
    }


def _verdict(ratio: float) -> str:
    if ratio < 0.9:
        return "underdispersed (variance below the Poisson mean)"
    if ratio <= 1.1:
        return "approximately equidispersed - consistent with Poisson"
    if ratio <= 2.0:
        return "mildly overdispersed"
    return "substantially overdispersed"


def lr_test_poisson_vs_nb(df: pd.DataFrame, formula: str) -> dict:
    """LR test of H0: alpha = 0 (Poisson) against NB2.

    Alpha can't go below zero, so the null sits on the boundary of the
    parameter space and the usual chi2(1) reference is wrong. The right one is
    a half-chi-square, i.e. halve the naive p-value.
    """
    pois = sm.Poisson.from_formula(formula, data=df).fit(disp=0)
    alpha, nb = estimate_alpha(df, formula)
    stat = float(2 * (nb.llf - pois.llf))
    stat = max(stat, 0.0)
    return {
        "alpha_mle": alpha,
        "llf_poisson": float(pois.llf),
        "llf_nb": float(nb.llf),
        "lr_chi2": stat,
        "p_value_boundary": float(0.5 * stats.chi2.sf(stat, 1)) if stat > 0 else 1.0,
        "aic_poisson": float(pois.aic),
        "aic_nb": float(nb.aic),
    }
