"""Guard rails for the analysis.

These are not unit tests of statsmodels; they check the facts the write-up
asserts and the properties that silently break an analysis of this kind.

Run with:  python -m pytest tests -q      (from the project directory)
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import patsy
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from src import diagnostics, io_load, models_count, models_form, validation  # noqa: E402
from src.features import add_features  # noqa: E402

warnings.filterwarnings("ignore")


@pytest.fixture(scope="module")
def df():
    return add_features(io_load.build_panel())


# ------------------------------------------------------------------ schema
def test_panel_is_balanced_and_unique(df):
    facts = io_load.validate(df)
    assert facts["balanced"], "panel is not a complete zone x date x hour grid"
    assert facts["rows"] == facts["n_zones"] * facts["n_dates"] * facts["n_hours"]
    assert not df.duplicated(["date", "hour", "zone"]).any()


def test_no_missing_values(df):
    assert not df[config.MAIN_TERMS + [config.OUTCOME]].isna().any().any()


def test_outcome_is_a_strictly_positive_count(df):
    y = df[config.OUTCOME]
    assert (y >= 0).all()
    assert np.allclose(y, y.round()), "outcome must be integer-valued"
    # The whole zero-truncation argument depends on this.
    assert y.min() >= 1, "zeros present - revisit the zero-truncation decision"


def test_derived_temporal_flags(df):
    assert set(df["weekend"].unique()) <= {0, 1}
    assert df.loc[df["weekend"] == 1, "dow"].isin([5, 6]).all()
    assert df.loc[df["peak_hour"] == 1, "hour"].isin(config.PEAK_HOURS).all()
    assert df.loc[df["peak_hour"] == 0, "hour"].isin(config.PEAK_HOURS).sum() == 0


# ------------------------------------------------- documented data features
def test_zone_level_predictors_are_zone_constants(df):
    """The effective-sample-size caveat in the report depends on this holding."""
    for col in (config.DIST, config.DEMAND):
        assert (df.groupby("zone")[col].nunique() == 1).all(), f"{col} varies within a zone"


def test_rainfall_has_no_spatial_variation(df):
    assert (df.groupby(["date", "hour"])[config.RAIN].nunique() == 1).all()


def test_zone_fixed_effects_absorb_zone_level_predictors(df):
    z = diagnostics.zone_fixed_effect_collinearity(df)
    assert z["perfectly_collinear"], "zone FE no longer absorbs the zone-level predictors"


# --------------------------------------------------------- model mechanics
def test_every_rain_encoding_is_full_rank(df):
    """A rank-deficient basis fits silently through the pseudo-inverse."""
    for label, term in models_form.rain_encodings().items():
        rhs = models_form.build_formula(rain_term=term).split("~", 1)[1]
        X = patsy.dmatrix(rhs, df, return_type="dataframe")
        rank = np.linalg.matrix_rank(X.values)
        assert rank == X.shape[1], f"{label} is rank-deficient ({rank} of {X.shape[1]})"


def test_irr_is_the_exponentiated_coefficient(df):
    from src import reporting

    res = models_count.fit_poisson(df, models_form.build_formula())
    tab = reporting.coef_table(res, model="t")
    assert np.allclose(tab["IRR"], np.exp(tab["coef"]))
    assert (tab["IRR_ci_lo"] <= tab["IRR"]).all()
    assert (tab["IRR"] <= tab["IRR_ci_hi"]).all()


def test_truncated_prediction_exceeds_the_untruncated_mean(df):
    """E[Y | Y>=1] must be strictly above mu, or the truncation is mis-applied."""
    f = models_form.build_formula()
    res = models_count.fit_ztp(df, f)
    mu = np.asarray(res.predict(df, which="mean-main"), dtype=float)
    trunc = models_count.predict_mean(res, "ztp", df)
    assert (trunc >= mu - 1e-9).all()
    assert trunc.max() > mu.max() - 1e-9


def test_zero_truncated_nb_converges(df):
    """It diverges from a cold start; the warm start is load-bearing."""
    res = models_count.fit_ztnb(df, models_form.build_formula())
    assert np.isfinite(res.llf)


# ------------------------------------------------------------- validation
def test_rolling_origin_never_trains_on_the_future(df):
    d = df.reset_index(drop=True)
    for tr, te in validation.rolling_origin_folds(d):
        assert d.loc[tr, config.TIME_COL].max() < d.loc[te, config.TIME_COL].min()


def test_leave_one_zone_out_holds_out_whole_zones(df):
    d = df.reset_index(drop=True)
    folds = validation.leave_one_zone_out(d)
    assert len(folds) == d[config.ZONE_COL].nunique()
    for tr, te in folds:
        assert set(d.loc[tr, config.ZONE_COL]) & set(d.loc[te, config.ZONE_COL]) == set()


def test_folds_are_disjoint(df):
    d = df.reset_index(drop=True)
    for split in validation.SPLITS.values():
        for tr, te in split(d):
            assert len(np.intersect1d(tr, te)) == 0


def test_cross_validation_reports_every_fold(df):
    f = models_form.build_formula()
    folds = validation.rolling_origin_folds(df)[:3]
    summary, per_fold = validation.cross_validate(df, f, "poisson", folds=folds, split="t")
    assert len(per_fold) == len(folds)
    assert summary["n_failed_folds"] == 0
    assert np.isfinite(summary["rmse"]) and summary["rmse"] > 0


def test_selection_prefers_the_simpler_model_among_ties():
    """The parsimony tie-break is load-bearing: without it noise picks the model."""
    import pandas as pd

    from src import ablation

    stats = pd.DataFrame(
        {
            "model": ["simple", "complex", "far worse"],
            "kind": ["poisson", "nb", "ztp"],
            "n_params": [6.0, 10.0, 6.0],
            "oos_rmse": [5.9351, 5.9350, 9.9],
            "error": [np.nan, np.nan, np.nan],
        }
    )
    assert ablation._pick_best(stats)["model"] == "simple"


# ---------------------------------------------------------------------------
# Brief compliance: Step B names three continuous predictors, and Deliverable 4
# rests on the supplementary margin check. Both are easy to drop by accident.
# ---------------------------------------------------------------------------
def test_step_b_covers_every_continuous_predictor(df):
    """The brief asks about rain, charger distance AND demand, not just rain."""
    import config

    from src import models_form

    for col in config.CONTINUOUS:
        cands = models_form.continuous_form_candidates(col, df)
        assert "linear" in cands
        assert len(cands) >= 2, f"{col} got no alternative to a linear term"


def test_continuous_rain_forms_are_full_rank(df):
    """A rank-deficient basis fits silently through a pseudo-inverse.

    Only rainfall is checked for full rank. A step function on either zone
    constant is deliberately expected to be deficient, since it reproduces zone
    fixed effects and absorbs the other zone-level predictor; that case is
    asserted separately below.
    """
    import patsy

    import config

    from src import models_form

    for label, term in models_form.continuous_form_candidates(config.RAIN, df).items():
        others = [c for c in config.CONTINUOUS if c != config.RAIN]
        rhs = " + ".join([term] + others + config.BINARIES)
        X = patsy.dmatrix(rhs, df, return_type="dataframe")
        rank = np.linalg.matrix_rank(X.values)
        assert rank == X.shape[1], f"{label}: rank {rank} < {X.shape[1]} columns"


def test_categorical_zone_constant_is_rank_deficient(df):
    """Documents why the categorical arm has its fit statistics blanked.

    If this ever starts passing as full rank, the blanking in run_all.py is no
    longer justified and the prose around it is wrong.
    """
    import patsy

    import config

    from src import models_form

    cands = models_form.continuous_form_candidates(config.DIST, df)
    term = cands["categorical (one level per value)"]
    others = [c for c in config.CONTINUOUS if c != config.DIST]
    X = patsy.dmatrix(" + ".join([term] + others + config.BINARIES), df,
                      return_type="dataframe")
    assert np.linalg.matrix_rank(X.values) < X.shape[1]


def test_margin_check_separates_turnout_from_hours():
    """Deliverable 4's rain recommendation depends on this contrast holding."""
    from src import supplementary

    t = supplementary.margin_test()
    assert len(t) == 3
    turnout = t[t["column"].str.contains("driver_id")].iloc[0]
    hours = t[t["column"] == "shift_hours"].iloc[0]
    rides = t[t["column"] == "rides"].iloc[0]

    # turnout: no detectable rainfall effect
    assert turnout["p_value"] > 0.05
    # hours and rides: clearly negative and significant
    assert hours["coef_per_mm"] < 0 and hours["p_value"] < 1e-10
    assert rides["coef_per_mm"] < 0 and rides["p_value"] < 1e-10


def test_margin_check_excludes_the_bonus_experiments():
    """The pilot and A/B days are a different data-generating process."""
    import pandas as pd

    import config

    from src import supplementary

    s = supplementary._driver_days()
    assert (s["phase"] == "none").all()
    assert s["dt"].max() <= pd.Timestamp(supplementary.OBSERVATIONAL_END)
    raw = pd.read_csv(config.DATA_DIR / "driver_shifts.csv")
    assert len(s) < len(raw), "nothing was excluded"
