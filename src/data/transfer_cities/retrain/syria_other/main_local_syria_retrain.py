"""
Local training pipeline for the Syria-wide Aleppo / Raqqa retraining comparison against the Gaza-trained zero-shot result.
This is main_local_damascus_retrain.py with the city taken from --city. The method is unchanged.

    1. Data source: data/transfer_cities/features_ready/<city>_features.parquet (build_syria_training_table.py).
    2. Train/test split: spatial, by longitude, at the Damascus ratio (22.2% / 77.8%). Train = the east strip, taken from
       test_sites/processed/<alp_city|raq_city>/unosat_labels_train.geojson (written by preprocess_city_unosat.py). Test = the west
       strip (unosat_labels_test.geojson); test geometry filtering happens later in evaluate_pixel_transfer.py on
       <city>_RETRAINED_TEST, which carries the west-strip label file.

This script only trains and saves model.pkl (data/transfer_cities/runs/<city>_retrained/model.pkl). Evaluation is pixel-level and
goes through the same scripts as every other transfer result:

    [this script] -> syria_retrain_pixel_inference.py --city ALP -> evaluate_pixel_transfer.py --city ALP_CITY_RETRAINED_TEST

Usage:
    python3 src/data/transfer_cities/retrain/syria/main_local_syria_retrain.py --city ALP
    python3 src/data/transfer_cities/retrain/syria/main_local_syria_retrain.py --city RAQ
"""
import argparse

import geopandas as gpd
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from syria_cities import CITIES, add_city_arg

_args = add_city_arg(argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])).parse_args()
_city = CITIES[_args.city]["city"]
FEATURES_FP = f"data/transfer_cities/features_ready/{_city}_features.parquet"
TRAIN_LABELS_FP = CITIES[_args.city]["train_labels"]
MODEL_OUT_FP = f"data/transfer_cities/runs/{_city}_retrained/model.pkl"

REDUCER_NAMES = ["mean", "stdDev", "median", "min", "max", "skew", "kurtosis"]
S1_BANDS = ["VV", "VH"]


def get_feature_cols() -> list[str]:
    """Same 28-feature set and order as Gaza: 7 stats x 2 bands x (pre + post)."""
    cols = []
    for band in S1_BANDS:
        for period in ["pre_1x1", "post_1x1"]:
            for stat in REDUCER_NAMES:
                cols.append(f"{band}_{period}_{stat}")
    return cols


def load_and_split() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the city's features and split by strip: east strip train, west strip test."""
    print(f"Loading {_city} features...")
    df = pd.read_parquet(FEATURES_FP)
    print(f"  {len(df):,} rows, {df['unosat_id'].nunique():,} unique points")

    print("Loading the east-strip (train) label ids...")
    train_ids = set(gpd.read_file(TRAIN_LABELS_FP)["unosat_id"])

    is_train = df["unosat_id"].isin(train_ids)
    df_train = df[is_train].copy()
    df_test = df[~is_train].copy()

    n_train_pts = df_train["unosat_id"].nunique()
    n_test_pts = df_test["unosat_id"].nunique()
    n_total_pts = n_train_pts + n_test_pts
    print("\nSpatial split by longitude:")
    print(f"  Train (east strip): {n_train_pts:,} points ({n_train_pts / n_total_pts * 100:.1f}%)")
    print(f"  Test  (west strip): {n_test_pts:,} points ({n_test_pts / n_total_pts * 100:.1f}%)")
    print("  (Damascus ratio: 22.2% / 77.8%; Gaza reference ratio: 46.4% / 53.6%)")
    return df_train, df_test


def train_classifier(df_train: pd.DataFrame, feature_cols: list[str]) -> RandomForestClassifier:
    """Identical hyperparameters to Gaza/Dietrich et al. (models_local.py::classifier_factory_local)."""
    df_train = df_train.dropna(subset=feature_cols)
    X_train = df_train[feature_cols].values
    y_train = df_train["label"].values

    print(f"\nTraining set: {len(df_train):,} rows")
    print(f"Label distribution: {pd.Series(y_train).value_counts().sort_index().to_dict()}")

    clf = RandomForestClassifier(
        n_estimators=50,
        min_samples_leaf=3,
        max_leaf_nodes=10_000,
        class_weight=None,
        n_jobs=-1,
        random_state=0,
        verbose=1,
    )
    print("Fitting Random Forest...")
    clf.fit(X_train, y_train)
    print("Training complete.")
    return clf


def main():
    df_train, df_test = load_and_split()
    feature_cols = get_feature_cols()

    clf = train_classifier(df_train, feature_cols)

    import pickle
    from pathlib import Path

    out_fp = Path(MODEL_OUT_FP)
    out_fp.parent.mkdir(exist_ok=True, parents=True)
    with open(out_fp, "wb") as f:
        pickle.dump(clf, f)
    print(f"\nModel saved to {out_fp}")
    print(
        "\nNext steps:\n"
        f"  1. python3 src/data/transfer_cities/retrain/syria/syria_retrain_pixel_inference.py --city {_args.city}\n"
        f"  2. python3 src/data/transfer_cities/pixel_inference/evaluate_pixel_transfer.py --city {CITIES[_args.city]['retrained_test']}"
    )


if __name__ == "__main__":
    main()
