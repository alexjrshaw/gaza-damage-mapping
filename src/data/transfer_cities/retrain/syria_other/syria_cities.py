"""
City settings shared by the Syria-wide (Aleppo, Raqqa) accuracy, retraining and threshold scripts in this folder.

Each script is the Damascus script of the same name with its Damascus-only names (DAM, DAM2, AOI 7 ...) replaced by the entries
below, which read the constants entries added for the Syria-wide run (constants_syria_wide_snippet.py and
constants_syria_retrained_addendum.py). Nothing else about the method changes. Save this file next to the other scripts of the
folder (src/data/transfer_cities/retrain/syria/).

Per city:
  city            the label-area entry: the feature rasters (feature_rasters/<city>) and the zero-shot probabilities
  test            the zero-shot test entry: the east-strip-trained model's TEST labels (the west strip); its probability folder is a
                  symlink to <city>, as DAM_TEST_AOI1_9 is to DAM
  retrained_test  the same labels scored with the retrained model (probability_rasters/<retrained_test>)
  train_labels    the training strip (east), written by preprocess_city_unosat.py
  box             the study-box entry (all windows), used by the box run
  box_dir         test_sites/processed/<box_dir>: the box polygon; also data/transfer_cities/<box_dir>: the buildings file
  retrained_threshold   the retrained model's own threshold (lowest threshold with precision >= 90%, syria_optimal_threshold.py)
  footprint_bbox  west,south,east,north for the Overture footprint download of the box (the box plus a small margin)
"""
import argparse
import sys

ROOT = "/scratch/s1214882/gaza-damage-mapping"

CITIES = {
    "ALP": dict(
        name="Aleppo",
        city="ALP_CITY",
        test="ALP_CITY_TEST",
        retrained_test="ALP_CITY_RETRAINED_TEST",
        train_labels="test_sites/processed/alp_city/unosat_labels_train.geojson",
        box="ALP_BOX",
        box_dir="alp_box",
        retrained_threshold=0.555,
        footprint_bbox="37.02,36.08,37.35,36.35",
        final_window="t6",
    ),
    "RAQ": dict(
        name="Raqqa",
        city="RAQ_CITY",
        test="RAQ_CITY_TEST",
        retrained_test="RAQ_CITY_RETRAINED_TEST",
        train_labels="test_sites/processed/raq_city/unosat_labels_train.geojson",
        box="RAQ_BOX",
        box_dir="raq_box",
        retrained_threshold=0.565,
        footprint_bbox="38.88,35.85,39.13,36.06",
        final_window="t13",
    ),
}


def add_city_arg(parser, many=False):
    """--city ALP (one city) or --city ALP RAQ (default: both) for the scripts that loop over cities."""
    if many:
        parser.add_argument("--city", nargs="+", choices=sorted(CITIES), default=sorted(CITIES), help="default: both")
    else:
        parser.add_argument("--city", required=True, choices=sorted(CITIES))
    return parser


def tests(code, model):
    """[(label, constants key)] of the accuracy test of one city for 'zero-shot' or 'retrained' (the west strip, scored at the final window)."""
    c = CITIES[code]
    key = c["test"] if model == "zero-shot" else c["retrained_test"]
    return [(f"{c['name']}, west strip, scored at {c['final_window']}", key)]


def city_from_argv():
    """The --city value, read before the other arguments, for scripts whose module-level paths depend on the city."""
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--city", choices=sorted(CITIES))
    code = p.parse_known_args()[0].city
    if code is None:
        if any(a in ("-h", "--help") for a in sys.argv[1:]):
            return "ALP"
        sys.exit("--city ALP or --city RAQ is required")
    return code


def threshold_tag(t):
    """The tNNN part of the buildings_damage_tNNN.parquet name that the classify script writes for threshold t (0-1)."""
    return f"t{round(int(t * 255) / 255 * 100):03d}"
