"""
Pixel-level inference for the Syria-wide Aleppo / Raqqa retraining comparison.

This is damascus_retrain_pixel_inference.py with the city chosen by --city (or set_city() when imported by the box runner).
Classifies the city's existing label-area feature rasters with the east-strip-trained model so that its output is evaluated by the
same downstream script (evaluate_pixel_transfer.py) as every other pixel-level result.

Per city (ALP shown):
    ORBITS       the orbits of the ALP_CITY entry in constants_transfer.py (Damascus: 14, 21, 87)
    MODEL_FP     data/transfer_cities/runs/ALP_CITY_retrained/model.pkl (see main_local_syria_retrain.py)
    target       feature_rasters/ALP_CITY -> probability_rasters/ALP_CITY_RETRAINED_TEST  (evaluated on the west-strip labels)
Classification, orbit aggregation (mean) and output scaling (Uint8, 0-255) are identical to Damascus.

Usage:
    python3 src/data/transfer_cities/retrain/syria/syria_retrain_pixel_inference.py --city ALP
    python3 src/data/transfer_cities/retrain/syria/syria_retrain_pixel_inference.py --city RAQ
"""
import argparse
import pickle
import warnings
from pathlib import Path

import numpy as np
import rasterio
from omegaconf import OmegaConf
from tqdm.auto import tqdm

from src.classification.utils import get_features_names
from src.constants import DATA_PATH, PRE_PERIOD
from src.data.transfer_cities.constants_transfer import TRANSFER_CITIES
from syria_cities import CITIES, add_city_arg

TRANSFER = DATA_PATH / "transfer_cities"

# Set by set_city(): the city's orbits, its retrained model, and the (feature rasters, probability rasters) pair.
ORBITS = None
MODEL_FP = None
TARGET = None


def set_city(code: str) -> None:
    """Point the module (and so classify_window / run_local_inference) at ALP or RAQ."""
    global ORBITS, MODEL_FP, TARGET
    c = CITIES[code]
    ORBITS = list(TRANSFER_CITIES[c["city"]]["orbits"])
    MODEL_FP = TRANSFER / "runs" / f"{c['city']}_retrained" / "model.pkl"
    TARGET = (TRANSFER / "feature_rasters" / c["city"], TRANSFER / "probability_rasters" / c["retrained_test"])

# Unchanged: same feature config, reducer set and extraction window, so the 28 feature names and order match Gaza's.
CFG = OmegaConf.create(
    dict(
        data=dict(
            s1=dict(subset_bands=None),
            extract_winds="1x1",
            time_periods=dict(pre=PRE_PERIOD, post="2months"),
        ),
        reducer_names=["mean", "stdDev", "median", "min", "max", "skew", "kurtosis"],
    )
)
FEATURE_COLS = get_features_names(CFG)


def load_model(fp: Path = None):
    """Load trained sklearn RF model."""
    fp = fp or MODEL_FP
    print(f"Loading model from {fp}...")
    with open(fp, "rb") as f:
        clf = pickle.load(f)
    print("  Model loaded.")
    return clf


def load_tile(fp: Path) -> tuple[np.ndarray, list[str], dict]:
    """Load a single feature GeoTIFF tile. Unchanged from local_pixel_inference.py."""
    with rasterio.open(fp) as src:
        data = src.read().astype(np.float32)
        band_names = list(src.descriptions)
        profile = src.profile.copy()
    return data, band_names, profile


def classify_tile(data: np.ndarray, band_names: list[str], clf, feature_cols: list[str]) -> np.ndarray:
    """Unchanged from local_pixel_inference.py."""
    n_bands, H, W = data.shape

    band_index = {name: i for i, name in enumerate(band_names)}
    try:
        order = [band_index[col] for col in feature_cols]
    except KeyError as e:
        raise ValueError(f"Band {e} not found in GeoTIFF. Available: {band_names}")
    data = data[order]

    X = data.reshape(n_bands, -1).T
    valid_mask = ~np.any(np.isnan(X), axis=1)
    prob_flat = np.full(H * W, np.nan, dtype=np.float32)
    if valid_mask.any():
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            prob_flat[valid_mask] = clf.predict_proba(X[valid_mask])[:, 1]
    return prob_flat.reshape(H, W)


def aggregate_orbits(probs: list[np.ndarray], method: str = "mean") -> np.ndarray:
    """Unchanged from local_pixel_inference.py."""
    stack = np.stack(probs, axis=0)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        if method == "mean":
            return np.nanmean(stack, axis=0)
        elif method == "max":
            return np.nanmax(stack, axis=0)
        elif method == "min":
            return np.nanmin(stack, axis=0)
        elif method == "median":
            return np.nanmedian(stack, axis=0)
        else:
            raise ValueError(f"Unknown aggregation method: {method}")


def save_probability_tile(prob: np.ndarray, profile: dict, fp_out: Path) -> None:
    """Unchanged from local_pixel_inference.py."""
    fp_out.parent.mkdir(exist_ok=True, parents=True)
    prob_uint8 = np.where(np.isnan(prob), 0, prob * 255).astype(np.uint8)

    out_profile = profile.copy()
    out_profile.update(dtype=rasterio.uint8, count=1, nodata=0, compress="lzw")

    with rasterio.open(fp_out, "w", **out_profile) as dst:
        dst.write(prob_uint8[np.newaxis, :, :])


def classify_window(
    window_str: str,
    clf,
    feature_rasters_dir: Path,
    probability_rasters_dir: Path,
    aggregation_method: str = "mean",
    force_recreate: bool = False,
) -> None:
    """Unchanged from local_pixel_inference.py (uses module-level ORBITS)."""
    out_dir = probability_rasters_dir / window_str
    out_dir.mkdir(exist_ok=True, parents=True)

    tile_ids = set()
    for orbit in ORBITS:
        orbit_dir = feature_rasters_dir / window_str / f"orbit{orbit}"
        if orbit_dir.exists():
            tile_ids.update(fp.stem.replace("qk_", "") for fp in orbit_dir.glob("qk_*.tif"))

    if not tile_ids:
        print(f"  No tiles found for {window_str} - skipping")
        return

    print(f"  {len(tile_ids)} tiles, aggregating {len(ORBITS)} orbits with {aggregation_method}")

    n_skipped = 0
    for qk_id in tqdm(sorted(tile_ids), desc=f"  {window_str}"):
        fp_out = out_dir / f"qk_{qk_id}.tif"

        if fp_out.exists() and not force_recreate:
            n_skipped += 1
            continue

        orbit_probs = []
        reference_profile = None

        for orbit in ORBITS:
            fp = feature_rasters_dir / window_str / f"orbit{orbit}" / f"qk_{qk_id}.tif"
            if not fp.exists():
                continue

            data, band_names, profile = load_tile(fp)
            if reference_profile is None:
                reference_profile = profile
            prob = classify_tile(data, band_names, clf, FEATURE_COLS)
            orbit_probs.append(prob)

        if not orbit_probs:
            continue

        prob_agg = aggregate_orbits(orbit_probs, method=aggregation_method)
        save_probability_tile(prob_agg, reference_profile, fp_out)

    if n_skipped:
        print(f"  Skipped {n_skipped} already-classified tiles")


def run_local_inference(
    feature_rasters_dir: Path,
    probability_rasters_dir: Path,
    aggregation_method: str = "mean",
    force_recreate: bool = False,
) -> None:
    """Unchanged from local_pixel_inference.py."""
    clf = load_model()

    if not feature_rasters_dir.exists():
        print(f"Feature rasters directory not found: {feature_rasters_dir}")
        return

    windows = sorted(d.name for d in feature_rasters_dir.iterdir() if d.is_dir())
    if not windows:
        print("No windows found.")
        return

    print(f"\nFound {len(windows)} windows to classify")
    print(f"Output: {probability_rasters_dir}\n")

    for window_str in windows:
        print(f"Window: {window_str}")
        classify_window(
            window_str=window_str,
            clf=clf,
            feature_rasters_dir=feature_rasters_dir,
            probability_rasters_dir=probability_rasters_dir,
            aggregation_method=aggregation_method,
            force_recreate=force_recreate,
        )
        print()

    print("Local inference complete.")
    print(f"Probability rasters saved to: {probability_rasters_dir}")


if __name__ == "__main__":
    args = add_city_arg(argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])).parse_args()
    set_city(args.city)
    feature_dir, prob_dir = TARGET
    run_local_inference(feature_dir, prob_dir, force_recreate=True)
