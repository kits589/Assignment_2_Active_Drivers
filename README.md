
| Student Name | Registration Numnber | Access Number| Role and Task |
| ---| --- | --- | --- |
| Mujawu Robert |  S25M19/052 | B36078 | Part 2, Deriverable 1, Part 4, Derivarable 4 |
| Ariho Justus | S25M19/043 | B35874 | Part 3, Deriverable 2, Part 5, Part 6, Deriverable 3 |


# Modelling Active Driver Supply

Count-regression analysis of how rainfall intensity, charging-station
accessibility, passenger demand, peak hours and weekends relate to the number of
active drivers, at the zone-hour level.

Everything here is reproducible from one command. The data it needs is in
`data/`, so the folder can be moved or zipped without breaking.

## Research question

> How do rainfall intensity, charging-station accessibility, passenger demand,
> peak hours and weekends relate to the number of active drivers?

## Unit of analysis

One **zone-hour**: a geographical zone observed during one clock hour on one
date. The panel is a complete 8 zones × 181 days × 18 hours (05:00–22:00) grid:
**26,064 rows, perfectly balanced, no missing values, no duplicate keys**.

Supply is measured platform-side as `active_drivers`, the count of drivers
simultaneously active in the zone during that hour.

## How to run

```bash
pip install -r requirements.txt
python run_all.py          # ~8 minutes; writes outputs/
python -m pytest tests -q  # guard-rail tests
```

`run_all.py` is the single reproducible entry point. It writes the CSV tables to
`outputs/tables/`, the figures to `outputs/figures/`, a narrative
`outputs/report.md`, and machine-readable headline numbers to
`outputs/summary.json`. The notebook `notebooks/00_main_report.ipynb` narrates
the same results and holds Deliverables 1-4.

## Project layout

| Path | Contents |
|---|---|
| `config.py` | Every project-specific choice: variable roles, peak hours, spline knots, clustering keys, CV settings |
| `src/io_load.py` | Load, merge, validate; returns the structural facts the report asserts |
| `src/features.py` | Derived variables and the alternative rainfall encodings |
| `src/diagnostics.py` | Section 2: distributions, dispersion, zeros, VIF, effective sample size |
| `src/models_count.py` | Step A: Poisson, NB, zero-truncated Poisson and NB |
| `src/models_form.py` | Step B: functional form, interactions, marginal effects |
| `src/models_dep.py` | Section 4: cluster-robust SEs, GEE, hierarchical cross-check |
| `src/validation.py` | Section 6: leakage-safe splits and scoring |
| `src/ablation.py` | Section 5, the four-stage ablation runner |
| `src/reporting.py` | Coefficients, IRRs and confidence intervals as tables |
| `src/plots.py` | Figures |
| `tests/test_pipeline.py` | Schema, documented-fact and leakage guard rails |

## Headline findings

**The marginal overdispersion is an artefact.** Unconditionally the
variance-to-mean ratio of `active_drivers` is **7.66**, which looks like severe
overdispersion and would normally send you straight to a Negative Binomial.
Condition on the predictors and the Pearson dispersion is **1.20**. Almost all
of that apparent overdispersion is between-zone variation in level, and the
covariates account for it. This is exactly the case the brief warns about, where
a high raw ratio is really a sign of omitted variables and not of a failed
variance assumption.

Given that, the choice of count distribution barely matters. The NB dispersion
parameter comes out at α = 0.00165, and the likelihood-ratio test against
Poisson is significant (χ² = 42.1). But out-of-sample RMSE across Poisson, NB,
zero-truncated Poisson and zero-truncated NB spans 5.9322 to 5.9379, a range of
0.1%. Statistical significance and substantive importance part company here.

Rainfall acts through intensity, not occurrence. A binary "did it rain"
indicator is comfortably the worst of the nine encodings (RMSE 7.80 against
5.67 for the best), and the response is smoothly non-linear: a fixed-knot
B-spline beats a linear term by 2,111 AIC points. `log1p`, which is the reflex
transformation for a skewed zero-heavy variable, fits *worse* than leaving
rainfall alone.

Rain also bites harder away from chargers.
`rain_mm × dist_to_nearest_charger_km` is negative and significant (IRR 0.9933
per mm·km, p = 0.006) and it improves out-of-sample RMSE. `rain_mm × peak_hour`
is indistinguishable from zero (p = 0.12). So the brief's first interaction
hypothesis holds up and the second does not.

Main-effect IRRs from the final model, cluster-robust by zone-day: each extra km
to the nearest charger 0.803, each unit of demand weight 2.308, peak hour 1.221,
weekend 0.750.

**Dependence changes the inference, not the predictions.** Clustering by zone
inflates the standard error on charger distance by 8.2× and on demand weight by
7.4×. Clustering by date inflates the rainfall standard error by 8.4×, which it
would, since rainfall is one city-wide series. Every coefficient still clears
significance under every dependence assumption I tried. GEE prefers an AR(1)
working correlation on QIC (28,915 against 33,711 for independence), so there is
real serial correlation between consecutive hours.

## Decisions that would have been wrong by default

These are recorded because the default choice fails silently in each case.

1. **Spline knots are fixed, not quantile-placed.** `bs(rain_mm, df=4)` is
   rank-deficient on these data: 61% of hourly rainfall is exactly zero, so the
   25th and 50th percentiles both fall at 0 and two interior knots coincide.
   statsmodels fits it anyway through a pseudo-inverse and reports a plausible
   AIC, so the failure is completely silent. The spline uses fixed
   meteorological knots at (2.5, 7.5, 15.0) mm/h instead, which keeps it full
   rank and the breakpoints readable. `tests/test_pipeline.py` asserts every
   encoding is full rank.

2. **AIC is not comparable across the truncation boundary.** A zero-truncated
   likelihood conditions on Y ≥ 1 and so divides each density by P(Y ≥ 1) < 1,
   mechanically raising the log-likelihood on a different sample space. The
   zero-truncated rows show the best AIC in Stage 1 and this is *not* evidence of
   better fit. Model choice there rests on the out-of-sample columns.

3. **The zero-truncated NB needs a warm start.** From a cold start it diverges
   to a non-finite log-likelihood. It is fitted from the untruncated NB2
   maximum-likelihood solution using BFGS.

4. **The Poisson mixed model does not converge.** statsmodels'
   `PoissonBayesMixedGLM` (variational Bayes) diverges to coefficients of order
   10³⁸ on this panel under every start value, scaling and `scale_fe` setting
   tried. The hierarchical cross-check is therefore a linear mixed model on
   log(count), used only for the variance partition (day-level ICC = 3.3%).
   Inference rests on the GEE and cluster-robust fits, which is sufficient for
   the brief's Section 4.

5. **A random split was not more flattering here.** It came out *worse* than
   the honest rolling-origin split, which is the opposite of what I expected.
   The panel is balanced and close to stationary, so a random training set buys
   no real advantage. I have reported that instead of dropping it quietly.
   Leakage is still the wrong thing to rely on; the guarantee it breaks is about
   inference, not about this one number happening to come out high.

## Known limitations

The two zone-level predictors carry eight observations, not 26,064.
`demand_weight` and `dist_to_nearest_charger_km` are constants within a zone,
correlated at r = 0.80, and perfectly collinear with zone fixed effects: adding
both to a model that already contains zone dummies adds 2 columns and 0 rank.
So the analysis can describe between-zone differences or control for zone
identity, but not both. VIF cannot see any of this, because it works off row
counts. Leave-one-zone-out validation is the test that takes it seriously, and
RMSE there is 9.07 against 5.64 for the forward-looking split.

Charger distance is also not randomly assigned, and the geometry is worse than
the correlation suggests. Seven of the eight zones sit between 0.25 and 0.79 km
from a charger; CBD_Downtown is at 1.55 km and is also the busiest zone in the
panel. The coefficient is therefore identified almost entirely by one zone,
which is why the raw correlation with supply is *positive* (+0.62) and only
turns negative once demand is controlled. Treat it as an association across
eight zones, not as the effect of moving a charger.

Rainfall has no spatial variation at all. `rain_mm` is identical across all
eight zones within a date-hour, so it cannot be separated from any other
city-wide hourly shock.

And the three rainfall series in the data folder disagree. As daily totals,
`hourly_ops2` against `hourly_rainfall` correlate at r = 0.11, and
`hourly_ops2` against `driver_shifts.rain_mm_day` at r = 0.24. This project
uses the `rain_mm` column attached to the outcome, which is the series the
brief names and the only one measured at the outcome's resolution. I have not
tried to adjudicate between them, so the disagreement stands as a stated
limitation: at least one series is substantially mismeasured, and measurement
error in a predictor pulls its coefficient toward zero.
