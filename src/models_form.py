"""Step B: functional form of the continuous predictors, and the interactions."""
from __future__ import annotations

import numpy as np
import pandas as pd

import config


def build_formula(
    rain_term: str | None = None,
    extra_terms: list[str] | None = None,
    interactions: list[str] | None = None,
    centred: bool = False,
    outcome: str | None = None,
    drop: list[str] | None = None,
) -> str:
    """Assemble a patsy formula from the project's declared variable roles."""
    outcome = outcome or config.OUTCOME
    drop = set(drop or [])

    def nm(col: str) -> str:
        return f"{col}_c" if centred and col in config.CONTINUOUS else col

    rain = rain_term if rain_term is not None else nm(config.RAIN)
    terms = [rain]
    terms += [nm(c) for c in (config.DIST, config.DEMAND) if c not in drop]
    terms += [b for b in config.BINARIES if b not in drop]
    terms += list(extra_terms or [])
    terms += list(interactions or [])
    return f"{outcome} ~ " + " + ".join(terms)


# ------------------------------------------------- rainfall encodings (Stage 2)
def rain_encodings(centred: bool = False) -> dict[str, str]:
    """Ways rainfall could enter the model, from a bare flag to a spline.

    This is the brief's question about occurrence vs intensity, made testable.
    """
    r = f"{config.RAIN}_c" if centred else config.RAIN
    enc = {
        "linear intensity": r,
        "binary occurrence": "rain_any",
        "occurrence + intensity": f"rain_any + {r}",
        "log1p intensity": "rain_log",
        "square-root intensity": "rain_sqrt",
        "quadratic intensity": f"{r} + I({r} ** 2)",
        "B-spline intensity (fixed knots)": f"bs({config.RAIN}, knots={config.RAIN_SPLINE_KNOTS})",
        "intensity bands": "C(rain_band)",
    }
    # The source files ship their own rainy flag next to the measurement. Worth
    # throwing into the comparison instead of assuming mine is better.
    enc.update(getattr(config, "EXTRA_RAIN_ENCODINGS", {}))
    return enc


def continuous_form_candidates(col: str, df: pd.DataFrame) -> dict[str, str]:
    """Functional forms to try for one continuous predictor, on the log scale.

    Step B wants this for all three continuous predictors, not just rainfall.
    Trouble is, two of them are zone constants with a handful of distinct
    values, so a flexible basis has almost nothing to bend around. Knots are
    capped by what the predictor can actually carry, and the caller reports
    n_unique next to the fit so nobody over-reads the result.
    """
    n_unique = int(df[col].nunique())
    out = {"linear": col}

    # A quadratic needs 3 distinct values to be identified, a cubic 4.
    if n_unique >= 3:
        out["quadratic"] = f"{col} + I({col} ** 2)"
    if n_unique >= 4:
        out["cubic"] = f"{col} + I({col} ** 2) + I({col} ** 3)"

    # Interior knots have to sit strictly inside the support and on distinct
    # values, otherwise the basis loses a column (see RAIN_SPLINE_KNOTS in
    # config.py for how badly that fails silently).
    if col == config.RAIN:
        out["B-spline (fixed knots)"] = f"bs({col}, knots={config.RAIN_SPLINE_KNOTS})"
    elif n_unique >= 6:
        # plain floats, not numpy scalars: these end up inside a patsy formula
        # string that gets printed in the output tables
        qs = sorted({round(float(q), 6) for q in df[col].quantile([1 / 3, 2 / 3])})
        if len(qs) == 2:
            out["B-spline (tertile knots)"] = f"bs({col}, knots={tuple(qs)})"

    # A step function is the honest alternative for a predictor that only ever
    # takes a few values: it stops pretending the spacing between them means
    # anything.
    if 3 <= n_unique <= 12:
        out["categorical (one level per value)"] = f"C({col})"

    return out


# ------------------------------------------------------ interactions (Stage 3)
def interaction_specs(centred: bool = True) -> dict[str, list[str]]:
    """The two interactions the brief requires, plus their combination."""

    def nm(col: str) -> str:
        return f"{col}_c" if centred and col in config.CONTINUOUS else col

    rain, mods = nm(config.RAIN), config.RAIN_MODERATORS
    specs: dict[str, list[str]] = {"main effects only": []}
    for m in mods:
        specs[f"rain x {m}"] = [f"{rain}:{nm(m)}"]
    specs["both interactions"] = [f"{rain}:{nm(m)}" for m in mods]
    return specs


def marginal_rain_effect(
    res, moderator: str, values: dict[str, float], rain_term: str
) -> pd.DataFrame:
    """Rain effect at specific values of the moderator.

    Once an interaction is in the model, reading the rain coefficient on its own
    gives you the effect at moderator = 0 and nothing else. The brief wants it
    at meaningful values, so this needs both coefficients and their covariance.
    """
    inter = [t for t in res.params.index if ":" in t and rain_term in t and moderator in t]
    if not inter:
        raise ValueError(f"no interaction term involving {rain_term} and {moderator}")
    it = inter[0]
    b_rain, b_int = float(res.params[rain_term]), float(res.params[it])
    cov = res.cov_params()
    v_r, v_i = float(cov.loc[rain_term, rain_term]), float(cov.loc[it, it])
    c_ri = float(cov.loc[rain_term, it])
    z = 1.959963984540054

    rows = []
    for label, m in values.items():
        beta = b_rain + b_int * m
        se = float(np.sqrt(max(v_r + m * m * v_i + 2 * m * c_ri, 0.0)))
        rows.append(
            {
                "moderator": moderator,
                "at": label,
                "moderator_value": m,
                "d_log_count_per_mm": beta,
                "std_err": se,
                "IRR_per_mm": float(np.exp(beta)),
                "IRR_ci_lo": float(np.exp(beta - z * se)),
                "IRR_ci_hi": float(np.exp(beta + z * se)),
                "pct_change_per_mm": float(100 * (np.exp(beta) - 1)),
            }
        )
    return pd.DataFrame(rows)
