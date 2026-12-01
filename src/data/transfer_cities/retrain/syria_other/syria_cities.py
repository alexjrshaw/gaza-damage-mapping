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
"""
ROOT = "/scratch/s1214882/gaza-damage-mapping"

CITIES = {
    "ALP": dict(
        name="Aleppo",
        city="ALP_CITY",
        test="ALP_CITY_TEST",
        retrained_test="ALP_CITY_RETRAINED_TEST",
        train_labels="test_sites/processed/alp_city/unosat_labels_train.geojson",
        box="ALP_BOX",
        final_window="t6",
    ),
    "RAQ": dict(
        name="Raqqa",
        city="RAQ_CITY",
        test="RAQ_CITY_TEST",
        retrained_test="RAQ_CITY_RETRAINED_TEST",
        train_labels="test_sites/processed/raq_city/unosat_labels_train.geojson",
        box="RAQ_BOX",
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
