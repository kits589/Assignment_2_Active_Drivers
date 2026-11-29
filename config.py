"""Configuration for the zone-hour analysis of active driver supply.

Every modelling choice the analysis depends on is declared here rather than
buried in ``src/``: variable roles, peak hours, spline knots, clustering keys
and the cross-validation settings. If you want to know what this analysis
assumes, read this file.
"""
from pathlib import Path

PROJECT_NAME = "Modelling Active Driver Supply (zone-hour)"
UNIT_LABEL = "zone-hour"
UNIT_PLURAL = "zone-hours"
# Cells for the right-hand panel of the mean-variance figure. If the
# covariates are doing their job these should be roughly homogeneous.
CELL_GROUP = ["zone", "hour", "weekend"]
HOUR_COL = "hour"

UNIT_DESCRIPTION = (
    "One geographical zone observed during one clock hour on one calendar date. "
    "Supply is measured platform-side as the number of drivers simultaneously "
    "active in the zone during that hour."
)

ROOT = Path(__file__).resolve().parent

# Source CSVs: prefer a local data/ folder so this project is self-contained
# and can be moved anywhere. Falls back to the directory above, which is where
# the files sit if you are running against the original data drop.
DATA_DIR = ROOT / "data" if (ROOT / "data" / "hourly_ops2.csv").exists() else ROOT.parent
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
TAB_DIR = OUT_DIR / "tables"

# ---------------------------------------------------------------- variables
OUTCOME = "active_drivers"
RAIN = "rain_mm"
DIST = "dist_to_nearest_charger_km"
DEMAND = "demand_weight"
BINARIES = ["peak_hour", "weekend"]

CONTINUOUS = [RAIN, DIST, DEMAND]
MAIN_TERMS = CONTINUOUS + BINARIES

# Peak commuting hours. Derived from the observed hour profile of `active_drivers`
# (sharp lifts at 07-08 and 17-19 against a flat ~32.5 baseline, 14-16 trough).
PEAK_HOURS = (7, 8, 17, 18, 19)
PEAK_HOURS_WIDE = (7, 8, 9, 16, 17, 18, 19)   # sensitivity alternative

# Rainfall spline knots, mm per hour. Do not switch these to quantiles. 60.8%
# of hourly rainfall is exactly zero, so the 25th and 50th percentiles both
# land on 0, two knots coincide and the basis drops a column. statsmodels then
# fits it through a pseudo-inverse without complaining, which is how you end up
# reporting an AIC for a model that quietly lost a degree of freedom. The
# values below are light / moderate / heavy rain thresholds.
RAIN_SPLINE_KNOTS = (2.5, 7.5, 15.0)

# Band edges for the categorical rainfall encoding (mm per hour).
RAIN_BAND_BINS = (-0.001, 0.0, 2.5, 7.5, float("inf"))

# hourly_ops2.csv has its own `is_rainy` column. It disagrees with rain_mm > 0
# on 1,440 rows, because it's thresholded on the day rather than the hour. Keep
# it as a Stage 2 arm instead of assuming my version is the better one.
EXTRA_RAIN_ENCODINGS = {"shipped is_rainy flag": "is_rainy"}

# Interactions required by the brief: rain x <moderator>
RAIN_MODERATORS = [DIST, "peak_hour"]

# ------------------------------------------------------------- dependence
# Panel is hours nested in zone-days nested in zones.
CLUSTER_SPECS = {
    "zone-day": "zoneday",      # 1448 clusters - serial correlation within a day
    "date": "date",             # 181 clusters  - city-wide daily shocks
    "zone": "zone",             # 8 clusters    - far too few to trust; diagnostic only
}
PRIMARY_CLUSTER = "zoneday"
GEE_GROUP = "zoneday"
GEE_TIME = "hour"               # meaningful temporal ordering inside a group
MIXED_GROUP = "date"            # random intercept for city-wide day shocks

# ------------------------------------------------------------- validation
TIME_COL = "dt"
ZONE_COL = "zone"
CV_MIN_TRAIN_WEEKS = 8
CV_N_FOLDS = 18                 # expanding-window rolling origin, one week ahead
RANDOM_SEED = 20251122
