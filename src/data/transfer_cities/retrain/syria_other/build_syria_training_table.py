"""
Build the point-level training table for the Syria-wide Aleppo / Raqqa retrain:
    data/transfer_cities/features_ready/ALP_CITY_features.parquet   (or RAQ_CITY_features.parquet)
This is build_damascus_training_table.py with the city taken from --city. The method is unchanged.

WHY THIS SCRIPT EXISTS. As for Damascus, the table is read from the city's 28-band feature rasters (exported for the zero-shot
evaluation, one GeoTIFF per window x orbit x quadkey tile): the value of each of the 28 bands at the pixel that holds each UNOSAT
point. The features are the same 28 (7 reducers x VV/VH x pre/post, pre = the T0 baseline, post = the window), computed by the
same Earth Engine code that feeds the zero-shot inference.

LAYOUT. One row per (unosat_id, window, orbit); columns:
    unosat_id, window, orbit, end_post, label, + the 28 feature columns (names read from the GeoTIFF band descriptions,
    in Gaza's order, VV_pre_1x1_mean ... VH_post_1x1_kurtosis).
LABEL (Gaza equation 1, as in extract_features_local.py): window ends on or before conflict_start -> 0;
window ends after conflict_start and the point's date_first_severe <= window end -> 1; otherwise the row is dropped.
Rows with any missing feature (point outside the orbit's coverage) are dropped.

Takes ALL points of the entry (east and west strips); main_local_syria_retrain.py then splits by strip, as the Damascus script
splits by strip.

Usage (login node, after the city's feature rasters are downloaded):
    python3 src/data/transfer_cities/retrain/syria/build_syria_training_table.py --city ALP
    python3 src/data/transfer_cities/retrain/syria/build_syria_training_table.py --city RAQ
"""
import argparse
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio

sys.path.insert(0, "/scratch/s1214882/gaza-damage-mapping")

from src.constants import DATA_PATH
from src.data.transfer_cities.constants_transfer import TRANSFER_CITIES
from syria_cities import CITIES, add_city_arg

_args = add_city_arg(argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])).parse_args()
CITY = CITIES[_args.city]["city"]
FEATURE_RASTERS_DIR = DATA_PATH / "transfer_cities" / "feature_rasters" / CITY
OUT_FP = DATA_PATH / "transfer_cities" / "features_ready" / f"{CITY}_features.parquet"

REDUCER_NAMES = ["mean", "stdDev", "median", "min", "max", "skew", "kurtosis"]
S1_BANDS = ["VV", "VH"]


def get_feature_cols() -> list[str]:
    """Same 28-feature set and order as Gaza (and main_local_mosul_retrain.py)."""
    return [f"{b}_{p}_{s}" for b in S1_BANDS for p in ["pre_1x1", "post_1x1"] for s in REDUCER_NAMES]


def sample_tile(fp: Path, xs: np.ndarray, ys: np.ndarray, feature_cols: list[str]):
    """Feature values (n_points x 28) at the pixel of each point inside the tile; rows for points outside are NaN."""
    out = np.full((len(xs), len(feature_cols)), np.nan, dtype=np.float32)
    with rasterio.open(fp) as src:
        names = list(src.descriptions)
        index = {n: i for i, n in enumerate(names)}
        missing = [c for c in feature_cols if c not in index]
        if missing:
            raise ValueError(f"{fp}: bands {missing[:3]} not found. Available: {names}")
        rows, cols = rasterio.transform.rowcol(src.transform, xs, ys)
        rows, cols = np.asarray(rows), np.asarray(cols)
        inside = (rows >= 0) & (rows < src.height) & (cols >= 0) & (cols < src.width)
        if inside.any():
            data = src.read().astype(np.float32)
            order = [index[c] for c in feature_cols]
            out[inside] = data[order][:, rows[inside], cols[inside]].T
    return out, inside


def main() -> None:
    cfg = TRANSFER_CITIES[CITY]
    conflict_start = cfg["conflict_start"]
    all_periods = [cfg["pre_period"]] + list(cfg["post_periods"])
    feature_cols = get_feature_cols()

    labels = gpd.read_file(cfg["unosat_labels"])
    ids = labels["unosat_id"].to_numpy()
    xs, ys = labels.geometry.x.to_numpy(), labels.geometry.y.to_numpy()
    first_severe = pd.to_datetime(labels["date_first_severe"]).to_numpy()
    print(f"{CITY}: {len(labels):,} points, {len(all_periods)} windows, orbits {cfg['orbits']}")

    frames = []
    for i, period in enumerate(all_periods):
        window_str = f"w{i + 1:02d}_{period[0]}_{period[1]}"
        end_post = period[1]
        for orbit in cfg["orbits"]:
            tiles = sorted((FEATURE_RASTERS_DIR / window_str / f"orbit{orbit}").glob("qk_*.tif"))
            if not tiles:
                print(f"  {window_str}/orbit{orbit}: no tiles, skipped")
                continue
            vals = np.full((len(labels), len(feature_cols)), np.nan, dtype=np.float32)
            for fp in tiles:
                v, inside = sample_tile(fp, xs, ys, feature_cols)
                vals[inside] = v[inside]
            ok = ~np.isnan(vals).any(axis=1)
            if end_post <= conflict_start:
                lab = np.zeros(len(labels), dtype=int)
                keep = ok
            else:
                lab = np.ones(len(labels), dtype=int)
                keep = ok & (first_severe <= np.datetime64(end_post))
            df = pd.DataFrame(vals[keep], columns=feature_cols)
            df.insert(0, "label", lab[keep])
            df.insert(0, "end_post", end_post)
            df.insert(0, "orbit", orbit)
            df.insert(0, "window", window_str)
            df.insert(0, "unosat_id", ids[keep])
            frames.append(df)
            print(f"  {window_str}/orbit{orbit}: {len(tiles)} tiles, {int(keep.sum()):,} of {len(labels):,} points with features")

    if not frames:
        sys.exit(f"No feature rasters found. Run the download step for {CITY} first.")
    out = pd.concat(frames, ignore_index=True).drop_duplicates(["unosat_id", "window", "orbit"])
    OUT_FP.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT_FP)
    print(f"\n{len(out):,} rows, {out['unosat_id'].nunique():,} unique points; labels {out['label'].value_counts().sort_index().to_dict()}")
    print(f"Saved {OUT_FP}")


if __name__ == "__main__":
    main()
