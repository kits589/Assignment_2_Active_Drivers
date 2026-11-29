"""Section 5: the four-stage ablation and sensitivity analysis.

One choice changes per stage, and each stage inherits the previous winner. That
way if a conclusion moves you know which choice moved it. Change two things at
once and the whole exercise tells you nothing.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

import config

from . import models_count, models_dep, models_form, reporting, validation

Z = 1.959963984540054


def _cv(df: pd.DataFrame, formula: str, kind: str, folds, split: str) -> dict:
    s, _ = validation.cross_validate(df, formula, kind=kind, folds=folds, split=split)
    return {"oos_rmse": s["rmse"], "oos_mae": s["mae"], "oos_mape": s["mape"]}


def _record(res, label: str, stage: str, formula: str, kind: str, cv: dict, qic=None):
    stats = reporting.fit_stats(res, model=label, stage=stage, qic=qic)
    stats.update(cv)
    stats["kind"] = kind
    stats["formula"] = formula
    coefs = reporting.coef_table(res, model=label, stage=stage)
    return coefs, stats


# ------------------------------------------------- Stage 1: distribution
def stage1_distribution(df, folds, split, cluster_key=None):
    """Poisson vs NB vs the zero-truncated versions of each.

    Predictors and the SE adjustment stay fixed. Only the count distribution moves.
    """
    stage = "1. distribution"
    cluster_key = cluster_key or config.PRIMARY_CLUSTER
    formula = models_form.build_formula()
    coefs, stats = [], []

    for kind, label in [
        ("poisson", "Poisson GLM"),
        ("nb", "Negative Binomial GLM"),
        ("ztp", "Zero-truncated Poisson"),
        ("ztnb", "Zero-truncated Negative Binomial"),
    ]:
        kw = {}
        if kind in ("poisson", "nb"):
            # Keep the SE adjustment constant, otherwise this stage confounds
            # the distribution choice with the dependence choice.
            kw = {"cov_type": "cluster", "groups": df[cluster_key]}
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = models_count.fit(kind, df, formula, **kw)
            c, s = _record(res, label, stage, formula, kind, _cv(df, formula, kind, folds, split))
            if kind == "nb":
                s["nb_alpha"] = getattr(res, "_alpha_used", np.nan)
            if kind == "ztnb":
                s["nb_alpha"] = float(res.params.get("alpha", np.nan))
            coefs.append(c)
            stats.append(s)
        except Exception as exc:
            stats.append({"stage": stage, "model": label, "kind": kind, "error": f"{type(exc).__name__}: {exc}"})
    return pd.concat(coefs, ignore_index=True), pd.DataFrame(stats)


# ------------------------------------------- Stage 2: predictor encoding
def stage2_encoding(df, folds, split, kind, cluster_key=None):
    """How rainfall enters the model: occurrence, intensity, or a flexible curve."""
    stage = "2. rainfall encoding"
    cluster_key = cluster_key or config.PRIMARY_CLUSTER
    coefs, stats = [], []

    for label, rain_term in models_form.rain_encodings().items():
        formula = models_form.build_formula(rain_term=rain_term)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                kw = {"cov_type": "cluster", "groups": df[cluster_key]} if kind in ("poisson", "nb") else {}
                res = models_count.fit(kind, df, formula, **kw)
            c, s = _record(res, label, stage, formula, kind, _cv(df, formula, kind, folds, split))
            coefs.append(c)
            stats.append(s)
        except Exception as exc:
            stats.append({"stage": stage, "model": label, "kind": kind, "error": f"{type(exc).__name__}: {exc}"})
    return pd.concat(coefs, ignore_index=True), pd.DataFrame(stats)


# ----------------------------------------------- Stage 3: interactions
def stage3_interactions(df, folds, split, kind, rain_term, cluster_key=None):
    """Main effects against the two interactions the brief asks for.

    Continuous predictors get centred before the products are built. Skip that
    and the interaction VIFs blow up for no statistical reason.
    """
    stage = "3. interactions"
    cluster_key = cluster_key or config.PRIMARY_CLUSTER
    coefs, stats, fitted = [], [], {}

    for label, inter in models_form.interaction_specs(centred=True).items():
        formula = models_form.build_formula(rain_term=rain_term, interactions=inter, centred=True)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                kw = {"cov_type": "cluster", "groups": df[cluster_key]} if kind in ("poisson", "nb") else {}
                res = models_count.fit(kind, df, formula, **kw)
            c, s = _record(res, label, stage, formula, kind, _cv(df, formula, kind, folds, split))
            s["n_interactions"] = len(inter)
            coefs.append(c)
            stats.append(s)
            fitted[label] = res
        except Exception as exc:
            stats.append({"stage": stage, "model": label, "kind": kind, "error": f"{type(exc).__name__}: {exc}"})
    return pd.concat(coefs, ignore_index=True), pd.DataFrame(stats), fitted


# ------------------------------------------------ Stage 4: dependence
def stage4_dependence(df, folds, split, kind, formula):
    """Naive SEs, cluster-robust at three scales, and the GEE working correlations.

    Clustering leaves the coefficients alone by construction, so this stage is
    really asking which findings still clear significance once the SEs widen.
    """
    stage = "4. dependence"
    coefs, stats = [], []
    cv = _cv(df, formula, kind, folds, split)

    naive = models_count.fit(kind, df, formula)
    c, s = _record(naive, "naive SEs", stage, formula, kind, cv)
    coefs.append(c)
    stats.append(s)

    quasi = models_count.fit_quasipoisson(df, formula)
    c, s = _record(quasi, "quasi-Poisson (dispersion-scaled)", stage, formula, "quasipoisson", cv)
    s["scale"] = float(quasi.scale)
    # statsmodels still reports llf/AIC/BIC on a scaled fit, but a
    # quasi-likelihood isn't a likelihood, so those numbers mean nothing and
    # certainly don't compare with the rows above. Blank them.
    s["log_lik"] = s["aic"] = s["bic"] = float("nan")
    coefs.append(c)
    stats.append(s)

    for label, key in config.CLUSTER_SPECS.items():
        res = models_count.fit(kind, df, formula, cov_type="cluster", groups=df[key])
        lab = f"cluster by {label} (G={df[key].nunique()})"
        c, s = _record(res, lab, stage, formula, kind, cv)
        s["n_clusters"] = int(df[key].nunique())
        coefs.append(c)
        stats.append(s)

    gee_coefs, gee_stats, _ = models_dep.gee_variants(df, formula)
    for col, val in cv.items():
        gee_stats[col] = val
    gee_stats["kind"] = "gee"
    gee_stats["formula"] = formula
    coefs.append(gee_coefs)
    stats.append(gee_stats)

    return pd.concat(coefs, ignore_index=True), pd.concat(
        [s if isinstance(s, pd.DataFrame) else pd.DataFrame([s]) for s in stats], ignore_index=True
    )


# ------------------------------------------------------------- orchestration
def _pick_best(stats: pd.DataFrame, by: str = "oos_rmse", tol: float = 0.005) -> pd.Series:
    """Pick the stage winner. Among near-ties, the simplest model wins.

    A plain ``idxmin`` on out-of-sample RMSE goes wrong when the candidates are
    statistically indistinguishable. Fourth-decimal gaps are fold noise, and
    picking on them is close to a coin flip that happens to favour whichever
    model has more parameters. So: anything within ``tol`` of the best counts as
    tied, fewest parameters wins the tie, and position in the list breaks the
    rest (candidates are listed simplest first).
    """
    d = stats[stats["error"].isna()] if "error" in stats.columns else stats
    d = d.dropna(subset=[by])
    if d.empty:
        raise RuntimeError(f"no model in this stage produced a usable {by}")

    best = float(d[by].min())
    tied = d[d[by] <= best * (1 + tol)].copy()
    tied["_order"] = range(len(tied))
    if "n_params" in tied.columns and tied["n_params"].notna().any():
        tied = tied.sort_values(["n_params", "_order"], kind="stable")
    else:
        tied = tied.sort_values("_order", kind="stable")
    chosen = tied.iloc[0].drop(labels="_order")
    chosen["n_tied_within_tolerance"] = int(len(tied))
    chosen["best_score_in_stage"] = best
    chosen["selection_tolerance"] = tol
    return chosen


def run(df: pd.DataFrame, split: str = "rolling origin (week ahead)") -> dict:
    """Run all four stages, carrying each stage winner forward."""
    folds = validation.SPLITS[split](df.reset_index(drop=True))
    out: dict[str, object] = {"split": split, "n_folds": len(folds)}

    c1, s1 = stage1_distribution(df, folds, split)
    best1 = _pick_best(s1)
    kind = str(best1["kind"])

    c2, s2 = stage2_encoding(df, folds, split, kind)
    best2 = _pick_best(s2)
    rain_term = models_form.rain_encodings()[str(best2["model"])]

    # Stage 3 runs on centred predictors, so swap the winning rainfall term for
    # its centred equivalent if it has one.
    centred_map = {v: k for k, v in models_form.rain_encodings().items()}
    rain_centred = models_form.rain_encodings(centred=True).get(str(best2["model"]), rain_term)

    c3, s3, fitted3 = stage3_interactions(df, folds, split, kind, rain_centred)
    best3 = _pick_best(s3)
    final_formula = str(best3["formula"])

    c4, s4 = stage4_dependence(df, folds, split, kind, final_formula)

    out.update(
        {
            "coefs": pd.concat([c1, c2, c3, c4], ignore_index=True),
            "stats": pd.concat([s1, s2, s3, s4], ignore_index=True),
            "stage1": (c1, s1),
            "stage2": (c2, s2),
            "stage3": (c3, s3),
            "stage4": (c4, s4),
            "fitted_stage3": fitted3,
            "selection": {
                "stage1_tied": int(best1.get("n_tied_within_tolerance", 1)),
                "stage2_tied": int(best2.get("n_tied_within_tolerance", 1)),
                "stage3_tied": int(best3.get("n_tied_within_tolerance", 1)),
                "tolerance": float(best1.get("selection_tolerance", 0.0)),
            },
            "chosen": {
                "kind": kind,
                "distribution": str(best1["model"]),
                "rain_encoding": str(best2["model"]),
                "rain_term": rain_centred,
                "interactions": str(best3["model"]),
                "final_formula": final_formula,
            },
        }
    )
    return out


def summary_table(res: dict, terms: list[str] | None = None) -> pd.DataFrame:
    """Deliverable 2: one comparative table across all four stages."""
    coefs, stats = res["coefs"], res["stats"]
    keep = terms or [config.RAIN, f"{config.RAIN}_c", config.DIST, f"{config.DIST}_c",
                     config.DEMAND, f"{config.DEMAND}_c", *config.BINARIES]
    c = coefs[coefs["term"].isin(keep)].copy()
    cols = ["log_lik", "aic", "bic", "qic", "dispersion", "n_params",
            "oos_rmse", "oos_mae"]
    have = [x for x in cols if x in stats.columns]
    m = c.merge(stats[["stage", "model", *have]], on=["stage", "model"], how="left")
    m["IRR [95% CI]"] = [
        f"{r.IRR:.4f} [{r.IRR_ci_lo:.4f}, {r.IRR_ci_hi:.4f}]" for r in m.itertuples()
    ]
    m["coef (SE)"] = [f"{r.coef:.4f} ({r.std_err:.4f})" for r in m.itertuples()]
    ordered = ["stage", "model", "term", "coef (SE)", "IRR [95% CI]", "p_value", *have]
    return m[ordered].reset_index(drop=True)
