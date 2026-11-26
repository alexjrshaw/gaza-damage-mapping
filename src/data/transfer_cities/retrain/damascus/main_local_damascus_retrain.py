"""
Local training pipeline for Damascus, as a retraining comparison against the Gaza-trained zero-shot transfer result.

Mirrors main_local_mosul_retrain.py (which mirrors src/classification/main_local.py's training step). The only
adaptations:
    1. Data source: data/transfer_cities/features_ready/DAM_features.parquet (build_damascus_training_table.py).
    2. Train/test split: by AOI, as Gaza splits by governorate. Train = AOI 7 (Palestinian Camp, 3,724 labels),
       taken from test_sites/processed/dam/unosat_labels_train_aoi7.geojson (the unosat_id lists of the two files
       match). Test = AOIs 1 and 9 (13,040 labels); test geometry filtering happens later in evaluate_pixel_transfer.py
       on DAM_RETRAINED_TEST_AOI1_9 (AOIs 1 and 9), and on DAM2_RETRAINED (the 1201 labels, all in AOI 1).

This script only trains and saves model.pkl. Evaluation is pixel-level and goes through the same scripts as every other
transfer result:

    [this script] (train, save model.pkl)
        -> damascus_retrain_pixel_inference.py --target dam  /  --target dam2
        -> evaluate_pixel_transfer.py --city DAM_RETRAINED_TEST_AOI1_9  /  --city DAM2_RETRAINED

Usage:
    python3 src/data/transfer_cities/retrain/main_local_damascus_retrain.py
"""
import geopandas as gpd
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

FEATURES_FP = "data/transfer_cities/features_ready/DAM_features.parquet"
TRAIN_LABELS_FP = "test_sites/processed/dam/unosat_labels_train_aoi7.geojson"
MODEL_OUT_FP = "data/transfer_cities/runs/DAM_retrained/model.pkl"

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


def load_and_split_damascus() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load Damascus features and split by AOI: AOI 7 train, AOIs 1 and 9 test."""
    print("Loading Damascus features...")
    df = pd.read_parquet(FEATURES_FP)
    print(f"  {len(df):,} rows, {df['unosat_id'].nunique():,} unique points")

    print("Loading the AOI 7 (train) label ids...")
    train_ids = set(gpd.read_file(TRAIN_LABELS_FP)["unosat_id"])

    is_train = df["unosat_id"].isin(train_ids)
    df_train = df[is_train].copy()
    df_test = df[~is_train].copy()

    n_train_pts = df_train["unosat_id"].nunique()
    n_test_pts = df_test["unosat_id"].nunique()
    n_total_pts = n_train_pts + n_test_pts
    print("\nSpatial split by AOI:")
    print(f"  Train (AOI 7):      {n_train_pts:,} points ({n_train_pts / n_total_pts * 100:.1f}%)")
    print(f"  Test  (AOIs 1, 9):  {n_test_pts:,} points ({n_test_pts / n_total_pts * 100:.1f}%)")
    print("  (Gaza reference ratio: 46.4% / 53.6%)")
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
    df_train, df_test = load_and_split_damascus()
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
        "  1. python3 src/data/transfer_cities/retrain/damascus_retrain_pixel_inference.py --target dam\n"
        "  2. python3 src/data/transfer_cities/retrain/damascus_retrain_pixel_inference.py --target dam2\n"
        "  3. python3 src/data/transfer_cities/pixel_inference/evaluate_pixel_transfer.py --city DAM_RETRAINED_TEST_AOI1_9\n"
        "  4. python3 src/data/transfer_cities/pixel_inference/evaluate_pixel_transfer.py --city DAM2_RETRAINED"
    )


if __name__ == "__main__":
    main()
