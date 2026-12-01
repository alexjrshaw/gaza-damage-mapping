"""
Constants for zero-shot transfer city evaluation.

Mirrors src/constants.py structure for Gaza, adapted for three
conflict cities from the Ballinger (2025) PWTT dataset.

Cities:
    ALP - Aleppo, Syria       assessed 2016-09-18 (UNOSAT product 1118)
    RAQ - Raqqa, Syria        assessed 2017-10-21 (UNOSAT product 1192)
    MOS - Mosul, Iraq         assessed 2017-08-04 (UNOSAT product 1188)

Sentinel-1 coverage confirmed:
    ALP: 187 images across 3 orbits (October 2014 - September 2016)
    RAQ: 173 images across 2 orbits (October 2015 - October 2017)
    MOS: 270 images across 3 orbits (August 2015 - August 2017)

Valid orbits (>1 image only):
    ALP: 116, 14, 21
    RAQ: 116, 123
    MOS: 72, 152, 145

Time period design (mirrors Gaza/Dietrich et al.):
    - PRE_PERIOD: fixed one-year baseline (T0 equivalent), used for SAR
      feature computation AND included as first POST_PERIOD entry to
      generate label=0 examples where pre==post (mirrors Gaza exactly)
    - POST_PERIODS: 2-month windows from ~pre-period start -> assessment date
      Windows ending before conflict_start -> label=0
      Windows ending after conflict_start  -> label=1 (if date_first_severe <= end_post)

Conflict start dates and rationale:
    ALP: 2016-02-05 - Syrian government forces cut rebel supply lines,
         beginning the final siege of Aleppo. Note: actual conflict began
         July 2012, prior to Sentinel-1 coverage. Windows before 2016-02-05
         represent active but lower-intensity conflict, not true peacetime.
    RAQ: 2016-11-06 - Launch of Operation Wrath of Euphrates (SDF campaign
         to isolate and capture Raqqa from ISIS).
    MOS: 2016-10-16 - Start of the Battle of Mosul (Iraqi forces to retake
         city from ISIS, the largest urban battle since 2003).

label=0 / label=1 window counts:
    ALP: 9 label=0 (1 pre-period baseline + 8 assessment windows), 4 label=1
    RAQ: 7 label=0 (1 pre-period baseline + 6 assessment windows), 6 label=1
    MOS: 8 label=0 (1 pre-period baseline + 7 assessment windows), 5 label=1
"""

from pathlib import Path

# Project paths
_THIS_FILE = Path(__file__)
SRC_PATH = _THIS_FILE.parent.parent.parent  # src/
PROJECT_PATH = SRC_PATH.parent  # repo root

TRANSFER_RAW_DIR = PROJECT_PATH / "test_sites" / "raw"
TRANSFER_DATA_DIR = PROJECT_PATH / "test_sites" / "processed"
TRANSFER_CACHE_DIR = PROJECT_PATH / "data" / "transfer_cities" / "intermediate_features_cache"
TRANSFER_FEATURES_DIR = PROJECT_PATH / "data" / "transfer_cities" / "features_ready"
TRANSFER_RUNS_DIR = PROJECT_PATH / "data" / "transfer_cities" / "runs"

# GEE asset folder for transfer city intermediate features
TRANSFER_GEE_FOLDER = "projects/gaza-damage-mapping/assets/transfer-cities/"

# Shared S1 bands (unchanged from Gaza)
S1_BANDS = ["VV", "VH"]

# Aleppo (ALP) - Syria, assessed 2016-09-18

# Aleppo
ALP_CONFLICT_START = "2016-02-05"
ALP_ASSESSMENT_DATE = "2016-09-18"
ALP_ORBITS = [116, 14, 21]

# Fixed one-year pre-conflict baseline - mirrors Gaza PRE_PERIOD
# Starts at first available Sentinel-1 image for Aleppo (2014-10-06)
ALP_PRE_PERIOD = ("2014-10-06", "2015-10-05")

# 2-month post-windows: pre-period entry first (T0 equivalent, label=0),
# then 2-month steps from 2014-10-06 -> 2016-09-18
# Windows ending before ALP_CONFLICT_START (2016-02-05) -> label=0
# Windows ending after  ALP_CONFLICT_START              -> label=1
ALP_POST_PERIODS = [
    ("2014-10-06", "2015-10-05"),  # Pre-period as post-window (T0) -> label=0
    ("2014-10-06", "2014-12-05"),  # label=0
    ("2014-12-06", "2015-02-04"),  # label=0
    ("2015-02-05", "2015-04-06"),  # label=0
    ("2015-04-07", "2015-06-06"),  # label=0
    ("2015-06-07", "2015-08-06"),  # label=0
    ("2015-08-07", "2015-10-06"),  # label=0
    ("2015-10-07", "2015-12-06"),  # label=0
    ("2015-12-07", "2016-02-04"),  # label=0
    ("2016-02-05", "2016-04-05"),  # label=1 - post-escalation
    ("2016-04-06", "2016-06-05"),  # label=1
    ("2016-06-06", "2016-08-05"),  # label=1
    ("2016-08-06", "2016-09-18"),  # label=1 - final window (assessment date)
]

# Raqqa (RAQ) - Syria, assessed 2017-10-21

# Raqqa
RAQ_CONFLICT_START = "2016-11-06"
RAQ_ASSESSMENT_DATE = "2017-10-21"
RAQ_ORBITS = [116, 123]

# Fixed one-year pre-conflict baseline
RAQ_PRE_PERIOD = ("2015-10-21", "2016-10-20")

# 2-month post-windows: pre-period entry first (T0), then 2-month steps
# Windows ending before RAQ_CONFLICT_START (2016-11-06) -> label=0
# Windows ending after  RAQ_CONFLICT_START              -> label=1
RAQ_POST_PERIODS = [
    ("2015-10-21", "2016-10-20"),  # Pre-period as post-window (T0) -> label=0
    ("2015-10-21", "2015-12-20"),  # label=0
    ("2015-12-21", "2016-02-19"),  # label=0
    ("2016-02-20", "2016-04-20"),  # label=0
    ("2016-04-21", "2016-06-20"),  # label=0
    ("2016-06-21", "2016-08-20"),  # label=0
    ("2016-08-21", "2016-10-20"),  # label=0
    ("2016-10-21", "2016-12-20"),  # label=1 - Operation Wrath of Euphrates launched Nov 2016
    ("2016-12-21", "2017-02-19"),  # label=1
    ("2017-02-20", "2017-04-21"),  # label=1
    ("2017-04-22", "2017-06-21"),  # label=1
    ("2017-06-22", "2017-08-21"),  # label=1
    ("2017-08-22", "2017-10-21"),  # label=1 - final window (assessment date)
]

# Mosul (MOS) - Iraq, assessed 2017-08-04

# Mosul
MOS_CONFLICT_START = "2016-10-16"
MOS_ASSESSMENT_DATE = "2017-08-04"
MOS_ORBITS = [72, 152, 145]

# Fixed one-year pre-conflict baseline
MOS_PRE_PERIOD = ("2015-08-04", "2016-08-03")

# 2-month post-windows: pre-period entry first (T0), then 2-month steps
# Windows ending before MOS_CONFLICT_START (2016-10-16) -> label=0
# Windows ending after  MOS_CONFLICT_START              -> label=1
MOS_POST_PERIODS = [
    ("2015-08-04", "2016-08-03"),  # Pre-period as post-window (T0) -> label=0
    ("2015-08-04", "2015-10-03"),  # label=0
    ("2015-10-04", "2015-12-03"),  # label=0
    ("2015-12-04", "2016-02-02"),  # label=0
    ("2016-02-03", "2016-04-03"),  # label=0
    ("2016-04-04", "2016-06-03"),  # label=0
    ("2016-06-04", "2016-08-03"),  # label=0
    ("2016-08-04", "2016-10-03"),  # label=0
    ("2016-10-04", "2016-12-03"),  # label=1 - Battle of Mosul begins Oct 16
    ("2016-12-04", "2017-02-02"),  # label=1
    ("2017-02-03", "2017-04-04"),  # label=1
    ("2017-04-05", "2017-06-04"),  # label=1
    ("2017-06-05", "2017-08-04"),  # label=1 - final window (assessment date)
]

# Yei (YEI) - South Sudan, assessed 2017-03-05

YEI_CONFLICT_START = "2016-07-01"
YEI_ASSESSMENT_DATE = "2017-03-05"
YEI_ORBITS = [21, 102]

# Pre-period starts at first available S1 image (2015-01-11)
# Only 8 images available in pre-period - noted as limitation
YEI_PRE_PERIOD = ("2015-01-11", "2016-06-30")

# Windows ending before YEI_CONFLICT_START (2016-07-01) -> label=0
# Windows ending after  YEI_CONFLICT_START              -> label=1
YEI_POST_PERIODS = [
    ("2015-01-11", "2016-06-30"),  # Pre-period as post-window (T0) -> label=0
    ("2015-01-11", "2015-03-10"),  # label=0
    ("2015-03-11", "2015-05-10"),  # label=0
    ("2015-05-11", "2015-07-10"),  # label=0
    ("2015-07-11", "2015-09-10"),  # label=0
    ("2015-09-11", "2015-11-10"),  # label=0
    ("2015-11-11", "2016-01-10"),  # label=0
    ("2016-01-11", "2016-03-10"),  # label=0
    ("2016-03-11", "2016-06-30"),  # label=0
    ("2016-07-01", "2016-09-01"),  # label=1
    ("2016-09-02", "2016-11-02"),  # label=1
    ("2016-11-03", "2017-01-03"),  # label=1
    ("2017-01-04", "2017-03-05"),  # label=1 - final window (assessment date)
]

# Lookup by city ID

TRANSFER_CITIES = {
    "ALP": {
        "city_name": "Aleppo",
        "country": "Syria",
        "conflict_start": ALP_CONFLICT_START,
        "assessment_date": ALP_ASSESSMENT_DATE,
        "orbits": ALP_ORBITS,
        "pre_period": ALP_PRE_PERIOD,
        "post_periods": ALP_POST_PERIODS,
        "unosat_labels": TRANSFER_DATA_DIR / "alp" / "unosat_labels.geojson",
        "unosat_aoi": TRANSFER_DATA_DIR / "alp" / "unosat_aoi.geojson",
        "gee_start": "2014-10-01",
        "gee_end": "2017-01-01",
        "label_0_windows": 9,
        "label_1_windows": 4,
    },
    "RAQ": {
        "city_name": "Raqqa",
        "country": "Syria",
        "conflict_start": RAQ_CONFLICT_START,
        "assessment_date": RAQ_ASSESSMENT_DATE,
        "orbits": RAQ_ORBITS,
        "pre_period": RAQ_PRE_PERIOD,
        "post_periods": RAQ_POST_PERIODS,
        "unosat_labels": TRANSFER_DATA_DIR / "raq" / "unosat_labels.geojson",
        "unosat_aoi": TRANSFER_DATA_DIR / "raq" / "unosat_aoi.geojson",
        "gee_start": "2015-01-01",
        "gee_end": "2018-01-01",
        "label_0_windows": 7,
        "label_1_windows": 6,
    },
    "MOS": {
        "city_name": "Mosul",
        "country": "Iraq",
        "conflict_start": MOS_CONFLICT_START,
        "assessment_date": MOS_ASSESSMENT_DATE,
        "orbits": MOS_ORBITS,
        "pre_period": MOS_PRE_PERIOD,
        "post_periods": MOS_POST_PERIODS,
        "unosat_labels": TRANSFER_DATA_DIR / "mos" / "unosat_labels.geojson",
        "unosat_aoi": TRANSFER_DATA_DIR / "mos" / "unosat_aoi.geojson",
        "gee_start": "2015-01-01",
        "gee_end": "2018-01-01",
        "label_0_windows": 8,
        "label_1_windows": 5,
    },
    "YEI": {
        "city_name": "Yei",
        "country": "South Sudan",
        "conflict_start": YEI_CONFLICT_START,
        "assessment_date": YEI_ASSESSMENT_DATE,
        "orbits": YEI_ORBITS,
        "pre_period": YEI_PRE_PERIOD,
        "post_periods": YEI_POST_PERIODS,
        "unosat_labels": TRANSFER_DATA_DIR / "yei" / "unosat_labels.geojson",
        "unosat_aoi": TRANSFER_DATA_DIR / "yei" / "unosat_aoi.geojson",
        "gee_start": "2015-01-01",
        "gee_end": "2017-06-01",
        "label_0_windows": 9,
        "label_1_windows": 4,
    },
}

# Retrained Mosul comparison (east-bank test points only)
# Added for the local-retraining comparison: evaluates the Mosul-retrained
# model (trained on west-bank points, see main_local_mosul_retrain.py)
# against the east-bank points only, since the west-bank points were used
# for training and would inflate apparent performance if included here.
TRANSFER_CITIES["MOS_RETRAINED_EAST_ONLY"] = {
    **TRANSFER_CITIES["MOS"],
    "unosat_labels": PROJECT_PATH
    / "test_sites"
    / "processed"
    / "mos"
    / "unosat_labels_east_bank_only.geojson",
}
# ---------------------------------------------------------------------------
# Damascus proof of concept - paste at the end of src/data/transfer_cities/constants_transfer.py
# (after TRANSFER_CITIES["MOS_RETRAINED_EAST_ONLY"], the same place and style).
#
# Two entries, one assessment date each, exactly as the four transfer cities:
#
#   DAM   UNOSAT 1132, image date 2016-04-02, AOIs 1, 7, 9    windows  T0, t1, t2, t3
#         label 0: T0, t1, t2 (end <= conflict_start)           label 1: t3
#   DAM2  UNOSAT 1201 epoch 2, image date 2017-12-03, AOI 1   windows  T0, t1, t2, t13
#         label 0: T0, t1, t2                                    label 1: t13  (one assessment window)
#
# conflict_start = 2016-02-05, the same compromise as Aleppo (t1 and t2 are the pre-conflict windows).
# ORBITS: fill in from the orbit survey of the study box (orbit_survey.py), as for the transfer cities.
# The evaluation counts every window that ends after conflict_start as label 1, so DAM2 lists only t13 after t2.
# ---------------------------------------------------------------------------
DAM_CONFLICT_START = "2016-02-05"
DAM_ORBITS = [14, 21, 87]
DAM_PRE_PERIOD = ("2014-10-06", "2015-10-05")  # T0, one-year baseline from the first Sentinel-1A image
DAM_T1 = ("2015-10-06", "2015-12-05")  # label 0
DAM_T2 = ("2015-12-06", "2016-02-05")  # label 0
DAM_T3 = ("2016-02-06", "2016-04-05")  # label 1 (UNOSAT 1132 image date 2016-04-02)
DAM_T13 = ("2017-10-06", "2017-12-05")  # label 1 (UNOSAT 1201 epoch 2 image date 2017-12-03)

TRANSFER_CITIES["DAM"] = {
    "city_name": "Damascus",
    "country": "Syria",
    "conflict_start": DAM_CONFLICT_START,
    "assessment_date": "2016-04-02",
    "orbits": DAM_ORBITS,
    "pre_period": DAM_PRE_PERIOD,
    "post_periods": [DAM_T1, DAM_T2, DAM_T3],
    "unosat_labels": TRANSFER_DATA_DIR / "dam" / "unosat_labels.geojson",
    "unosat_aoi": TRANSFER_DATA_DIR / "dam" / "unosat_aoi.geojson",
    "gee_start": "2014-10-01",
    "gee_end": "2016-04-06",
    "label_0_windows": 3,
    "label_1_windows": 1,
}

# Retrain on AOI 7, test on AOIs 1 and 9 (same pattern as MOS_RETRAINED_EAST_ONLY: same windows, own label file)
TRANSFER_CITIES["DAM_TRAIN_AOI7"] = {
    **TRANSFER_CITIES["DAM"],
    "unosat_labels": TRANSFER_DATA_DIR / "dam" / "unosat_labels_train_aoi7.geojson",
}
TRANSFER_CITIES["DAM_TEST_AOI1_9"] = {
    **TRANSFER_CITIES["DAM"],
    "unosat_labels": TRANSFER_DATA_DIR / "dam" / "unosat_labels_test_aoi1_9.geojson",
}

TRANSFER_CITIES["DAM2"] = {
    "city_name": "Damascus (1201, Dec 2017)",
    "country": "Syria",
    "conflict_start": DAM_CONFLICT_START,
    "assessment_date": "2017-12-03",
    "orbits": DAM_ORBITS,
    "pre_period": DAM_PRE_PERIOD,
    "post_periods": [DAM_T1, DAM_T2, DAM_T13],
    "unosat_labels": TRANSFER_DATA_DIR / "dam2" / "unosat_labels.geojson",
    "unosat_aoi": TRANSFER_DATA_DIR / "dam2" / "unosat_aoi.geojson",
    "gee_start": "2014-10-01",
    "gee_end": "2017-12-06",
    "label_0_windows": 3,
    "label_1_windows": 1,
}

# ---------------------------------------------------------------------------
# Damascus retrain entries - paste at the end of constants_transfer.py, AFTER the DAM / DAM_TRAIN_AOI7 /
# DAM_TEST_AOI1_9 / DAM2 block you already added. Same pattern as MOS_RETRAINED_EAST_ONLY: the same windows and the
# same label files as the zero-shot entries, under a name of their own because evaluate_pixel_transfer.py reads
# probability_rasters/{city_id}, so each model's rasters need their own folder name.
#
#   DAM_TEST_AOI1_9              zero-shot, Test A  (probability_rasters/DAM_TEST_AOI1_9 is a symlink to .../DAM)
#   DAM2                         zero-shot, Test B
#   DAM_RETRAINED_TEST_AOI1_9    AOI 7-trained model, Test A  (written by damascus_retrain_pixel_inference.py --target dam)
#   DAM2_RETRAINED               AOI 7-trained model, Test B  (written by ... --target dam2)
# ---------------------------------------------------------------------------
TRANSFER_CITIES["DAM_RETRAINED_TEST_AOI1_9"] = {**TRANSFER_CITIES["DAM_TEST_AOI1_9"]}
TRANSFER_CITIES["DAM2_RETRAINED"] = {**TRANSFER_CITIES["DAM2"]}

# ---------------------------------------------------------------------------
# Damascus production windows - paste at the END of src/data/transfer_cities/constants_transfer.py, after the DAM / DAM2 /
# DAM_RETRAINED entries. It exists only so that  orbit_survey.py --city DAM_PROD  and  ee_production.py plan --city DAM_PROD
# can read the full window list (T0, t1 ... t14) the same way they read Aleppo's or Raqqa's. Nothing else uses it.
#
# Window numbering that results (ee_production.py city windows are w01, w02, ...):
#   w01 T0 (baseline)  w02 t1  w03 t2  |  w04 t3  w05 t4 ... w14 t13  w15 t14
# pre windows for Equation 3: w01 w02 w03 (T0, t1, t2)      post windows: w04 ... w15 (t3 ... t14)
# ---------------------------------------------------------------------------
DAM_T4 = ("2016-04-06", "2016-06-05")
DAM_T5 = ("2016-06-06", "2016-08-05")
DAM_T6 = ("2016-08-06", "2016-10-05")
DAM_T7 = ("2016-10-06", "2016-12-05")
DAM_T8 = ("2016-12-06", "2017-02-05")
DAM_T9 = ("2017-02-06", "2017-04-05")
DAM_T10 = ("2017-04-06", "2017-06-05")
DAM_T11 = ("2017-06-06", "2017-08-05")
DAM_T12 = ("2017-08-06", "2017-10-05")
DAM_T14 = ("2025-10-06", "2025-12-05")  # exploratory (eight years after the labels)

TRANSFER_CITIES["DAM_PROD"] = {
    **TRANSFER_CITIES["DAM"],
    "city_name": "Damascus (production windows)",
    "post_periods": [DAM_T1, DAM_T2, DAM_T3, DAM_T4, DAM_T5, DAM_T6, DAM_T7, DAM_T8, DAM_T9, DAM_T10, DAM_T11, DAM_T12, DAM_T13, DAM_T14],
}

# ---------------------------------------------------------------------------
# Damascus study box, run locally as in Gaza - paste at the END of src/data/transfer_cities/constants_transfer.py, after the
# DAM_PROD entry. It describes the whole study box (36.19 33.44 36.52 33.58) as one "city" for the transfer-city scripts:
#   export_feature_rasters_transfer.py --city DAM_BOX      (28-band features per window x orbit x z12 tile)
#   download_feature_rasters_transfer.py --city DAM_BOX
#   pixel_inference_transfer.py --city DAM_BOX             (Gaza model, orbit-averaged probabilities)
# Same windows as DAM_PROD (w01 = T0, w02 = t1 ... w15 = t14) and the same fixed orbit list as DAM and DAM2 (Gaza's orbit method:
# every orbit for every tile, probabilities averaged over the orbits that have data). The only box-specific settings are the AOI
# file (the box polygon, written by the one-line command in the instructions) and gee_end, which must cover t14.
# ---------------------------------------------------------------------------
TRANSFER_CITIES["DAM_BOX"] = {
    **TRANSFER_CITIES["DAM_PROD"],
    "city_name": "Damascus (study box)",
    "unosat_aoi": TRANSFER_DATA_DIR / "dam_box" / "unosat_aoi.geojson",
    "gee_start": "2014-10-01",
    "gee_end": "2025-12-06",  # t14 ends 2025-12-05; the end date is exclusive in Earth Engine (as DAM: t3 ends 2016-04-05, gee_end 2016-04-06)
}

# ---------------------------------------------------------------------------
# Syria-wide city assessments, Aleppo and Raqqa - paste at the END of src/data/transfer_cities/constants_transfer.py, after the
# Damascus entries (it reuses DAM_CONFLICT_START, DAM_PRE_PERIOD and DAM_T1 ... DAM_T14, so it must come after the DAM_PROD block).
#
# REPLACES the two blocks pasted earlier ("Aleppo and Deir ez-Zor city assessments" and "Raqqa city assessment"): delete those
# blocks from constants_transfer.py first, including the Deir ez-Zor entries, which are not used.
#
# Exactly the Damascus window set, full 2-month windows, for all three cities:
#   T0 = 2014-10-06 .. 2015-10-05, t1 ... t13 (2015-10-06 .. 2017-12-05), t14 = 2025-10-06 .. 2025-12-05, conflict_start 2016-02-05.
#   Box run (dense inference): T0, t1 ... t14 (w01 ... w15), as DAM_BOX.   pre windows w01-w03, post windows w04-w15.
#   Accuracy test (label points):  label 0: T0, t1, t2     label 1: the window that contains the UNOSAT image date
#       ALP_CITY   UNOSAT 1118, image date 2016-09-18   label 1: t6  (2016-08-06 .. 2016-10-05)
#       RAQ_CITY   UNOSAT 1192, image date 2017-10-21   label 1: t13 (2017-10-06 .. 2017-12-05)
#       *_TRAIN / *_TEST   the east / west label strips (same windows, own label file), as DAM_TRAIN_AOI7 and DAM_TEST_AOI1_9
#
# Keys: ALP_CITY*, ALP_BOX, RAQ_CITY*, RAQ_BOX are the Syria-wide run. The dissertation's "ALP" and "RAQ" transfer-city entries are
# not touched, so their feature rasters, probabilities and accuracy results stay separate (they are stored under the entry key).
# ORBITS: fill in from the orbit survey of each box (orbit_survey.py --city ALP_BOX / RAQ_BOX).
# The retrained-model entries (as DAM_RETRAINED_TEST_AOI1_9 / DAM2_RETRAINED) come after the retraining step.
# ---------------------------------------------------------------------------
ALP_CITY_ORBITS = [116, 14, 21]  # orbit survey of the Aleppo box
RAQ_CITY_ORBITS = [116, 123]  # orbit survey of the Raqqa box (43 covers only 2 tiles, which 116 and 123 also cover)

TRANSFER_CITIES["ALP_CITY"] = {
    "city_name": "Aleppo, Syria-wide run (1118, Sep 2016)",
    "country": "Syria",
    "conflict_start": DAM_CONFLICT_START,
    "assessment_date": "2016-09-18",
    "orbits": ALP_CITY_ORBITS,
    "pre_period": DAM_PRE_PERIOD,
    "post_periods": [DAM_T1, DAM_T2, DAM_T6],
    "unosat_labels": TRANSFER_DATA_DIR / "alp_city" / "unosat_labels.geojson",
    "unosat_aoi": TRANSFER_DATA_DIR / "alp_city" / "unosat_aoi.geojson",
    "gee_start": "2014-10-01",
    "gee_end": "2016-10-06",  # t6 ends 2016-10-05; the end date is exclusive in Earth Engine (as DAM)
    "label_0_windows": 3,
    "label_1_windows": 1,
}
TRANSFER_CITIES["ALP_CITY_TRAIN"] = {
    **TRANSFER_CITIES["ALP_CITY"],
    "unosat_labels": TRANSFER_DATA_DIR / "alp_city" / "unosat_labels_train.geojson",
}
TRANSFER_CITIES["ALP_CITY_TEST"] = {
    **TRANSFER_CITIES["ALP_CITY"],
    "unosat_labels": TRANSFER_DATA_DIR / "alp_city" / "unosat_labels_test.geojson",
}
TRANSFER_CITIES["ALP_BOX"] = {
    **TRANSFER_CITIES["ALP_CITY"],
    "city_name": "Aleppo, Syria-wide run (study box)",
    "post_periods": [DAM_T1, DAM_T2, DAM_T3, DAM_T4, DAM_T5, DAM_T6, DAM_T7, DAM_T8, DAM_T9, DAM_T10, DAM_T11, DAM_T12, DAM_T13, DAM_T14],
    "unosat_aoi": TRANSFER_DATA_DIR / "alp_box" / "unosat_aoi.geojson",
    "gee_end": "2025-12-06",  # t14 ends 2025-12-05 (as DAM_BOX)
}

TRANSFER_CITIES["RAQ_CITY"] = {
    "city_name": "Raqqa, Syria-wide run (1192, Oct 2017)",
    "country": "Syria",
    "conflict_start": DAM_CONFLICT_START,
    "assessment_date": "2017-10-21",
    "orbits": RAQ_CITY_ORBITS,
    "pre_period": DAM_PRE_PERIOD,
    "post_periods": [DAM_T1, DAM_T2, DAM_T13],
    "unosat_labels": TRANSFER_DATA_DIR / "raq_city" / "unosat_labels.geojson",
    "unosat_aoi": TRANSFER_DATA_DIR / "raq_city" / "unosat_aoi.geojson",
    "gee_start": "2014-10-01",
    "gee_end": "2017-12-06",  # t13 ends 2017-12-05
    "label_0_windows": 3,
    "label_1_windows": 1,
}
TRANSFER_CITIES["RAQ_CITY_TRAIN"] = {
    **TRANSFER_CITIES["RAQ_CITY"],
    "unosat_labels": TRANSFER_DATA_DIR / "raq_city" / "unosat_labels_train.geojson",
}
TRANSFER_CITIES["RAQ_CITY_TEST"] = {
    **TRANSFER_CITIES["RAQ_CITY"],
    "unosat_labels": TRANSFER_DATA_DIR / "raq_city" / "unosat_labels_test.geojson",
}
TRANSFER_CITIES["RAQ_BOX"] = {
    **TRANSFER_CITIES["RAQ_CITY"],
    "city_name": "Raqqa, Syria-wide run (study box)",
    "post_periods": [DAM_T1, DAM_T2, DAM_T3, DAM_T4, DAM_T5, DAM_T6, DAM_T7, DAM_T8, DAM_T9, DAM_T10, DAM_T11, DAM_T12, DAM_T13, DAM_T14],
    "unosat_aoi": TRANSFER_DATA_DIR / "raq_box" / "unosat_aoi.geojson",
    "gee_end": "2025-12-06",
}

# ---------------------------------------------------------------------------
# Syria-wide retrain entries - paste at the END of constants_transfer.py, after the ALP_CITY / RAQ_CITY block of
# constants_syria_wide_snippet.py. Same pattern as DAM_RETRAINED_TEST_AOI1_9: the same windows and the same label file as the
# zero-shot test entry, under a name of its own because evaluate_pixel_transfer.py reads probability_rasters/{city_id}, so each
# model's rasters need their own folder name.
#
#   ALP_CITY_TEST / RAQ_CITY_TEST                zero-shot (Gaza model), west-strip labels (probability_rasters/<key> is a symlink to .../ALP_CITY)
#   ALP_CITY_RETRAINED_TEST / RAQ_CITY_RETRAINED_TEST   east-strip-trained model, the same labels
#                                                (written by syria_retrain_pixel_inference.py --city ALP / RAQ)
# ---------------------------------------------------------------------------
TRANSFER_CITIES["ALP_CITY_RETRAINED_TEST"] = {**TRANSFER_CITIES["ALP_CITY_TEST"]}
TRANSFER_CITIES["RAQ_CITY_RETRAINED_TEST"] = {**TRANSFER_CITIES["RAQ_CITY_TEST"]}
