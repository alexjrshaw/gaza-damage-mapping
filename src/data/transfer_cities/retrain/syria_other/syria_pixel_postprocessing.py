"""
Pixel-level postprocessing for an Aleppo or Raqqa study box (ALP_BOX, RAQ_BOX).

This is src/postprocessing/pixel_postprocessing.py (Gaza), unchanged apart from the settings that are specific to the city, exactly as
damascus_pixel_postprocessing.py is; the city is taken from --city:
    - probability rasters, merged rasters and outputs are those of <box> (zero-shot Gaza model) or <box>_RETRAINED
    - buildings: data/transfer_cities/<alp_box|raq_box>/<alp_box|raq_box>_buildings.parquet (made by syria_prepare_buildings.py,
      same columns as gaza_buildings.parquet: building_id, geometry_wkb, area_m2, lon, lat, adm1_name)
    - admin units are governorates (adm1_name) instead of Gaza's adm2_name
    - window naming follows w{i}_{start}_{end}, merged files are <alp_box|raq_box>_{window}.tif
    - the conflict start is the Damascus one (2016-02-05), the same for all three cities, instead of GAZA_WAR_START

Steps (as in Gaza): 1. merge quadkey tiles into one GeoTIFF per window; 2. assign pixels to buildings per admin unit
(area-weighted mean and max); 3. aggregate all admin results -> buildings_preds.parquet.

Usage:
    python3 src/data/transfer_cities/retrain/syria_other/syria_pixel_postprocessing.py --city ALP --model zero-shot
    python3 src/data/transfer_cities/retrain/syria_other/syria_pixel_postprocessing.py --city ALP --model retrained
"""

import argparse
import sys
import warnings
from pathlib import Path

import geopandas as gpd
import pandas as pd
import xarray as xr
from osgeo import gdal

sys.path.insert(0, "/scratch/s1214882/gaza-damage-mapping")

from src.constants import DATA_PATH
from src.data.transfer_cities.constants_transfer import TRANSFER_CITIES
from src.postprocessing.utils import vectorise_xarray_3d
from src.utils.time import timeit
from syria_cities import CITIES, city_from_argv

# Constants

CODE = city_from_argv()
CITY = CITIES[CODE]["box"]
PREFIX = CITIES[CODE]["box_dir"]
CONFLICT_START = TRANSFER_CITIES[CITY]["conflict_start"]  # "2016-02-05"
PROBABILITY_RASTERS_DIR = DATA_PATH / "transfer_cities" / "probability_rasters" / CITY
BUILDINGS_FP = DATA_PATH / "transfer_cities" / PREFIX / f"{PREFIX}_buildings.parquet"
MERGED_RASTERS_DIR = DATA_PATH / "transfer_cities" / "merged_probability_rasters" / CITY
OUTPUT_DIR = DATA_PATH / "transfer_cities" / "pixel_postprocessing" / CITY
UTM_CRS = "EPSG:32637"


# Step 1: merge tiles


def merge_tiles_for_window(window_str: str, force_recreate: bool = False) -> Path | None:
    """
    Merge all quadkey tiles for one window into a single GeoTIFF.

    Mirrors Dietrich et al. download_and_merge() logic.
    Uses gdal.Warp to mosaic tiles - identical approach to Dietrich et al.

    Args:
        window_str: Window identifier e.g. 'w07_2023-10-07_2023-12-06'

    Returns:
        Path to merged GeoTIFF, or None if no tiles found.
    """
    MERGED_RASTERS_DIR.mkdir(exist_ok=True, parents=True)
    fp_out = MERGED_RASTERS_DIR / f"{PREFIX}_{window_str}.tif"

    if fp_out.exists() and not force_recreate:
        print(f"  {window_str}: already merged")
        return fp_out

    tile_dir = PROBABILITY_RASTERS_DIR / window_str
    if not tile_dir.exists():
        print(f"  {window_str}: no tiles found - skipping")
        return None

    tif_files = sorted(str(fp) for fp in tile_dir.glob("qk_*.tif"))
    if not tif_files:
        print(f"  {window_str}: no .tif files found - skipping")
        return None

    print(f"  {window_str}: merging {len(tif_files)} tiles...")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gdal.Warp(str(fp_out), tif_files, format="GTiff")
    print(f"  {window_str}: merged -> {fp_out.name}")
    return fp_out


def merge_all_windows(force_recreate: bool = False) -> list[Path]:
    """Merge tiles for all available windows."""
    print("=" * 60)
    print("Step 1: Merging quadkey tiles per window")
    print("=" * 60)

    windows = sorted(d.name for d in PROBABILITY_RASTERS_DIR.iterdir() if d.is_dir())
    merged = []
    for window_str in windows:
        fp = merge_tiles_for_window(window_str, force_recreate)
        if fp is not None:
            merged.append(fp)

    print(f"\nMerged {len(merged)} windows")
    return merged


# Step 2: assign to buildings


def load_buildings() -> gpd.GeoDataFrame:
    """Load HOTOSM building footprints."""
    from shapely.wkb import loads as wkb_loads

    df = pd.read_parquet(BUILDINGS_FP)
    df["geometry"] = df["geometry_wkb"].apply(lambda x: wkb_loads(bytes(x)))
    gdf = gpd.GeoDataFrame(df, geometry="geometry", crs="EPSG:4326")
    gdf = gdf[gdf["area_m2"] >= 50].copy()
    return gdf


def get_post_date_from_window(window_str: str) -> str:
    """Extract start date from window string e.g. 'w07_2023-10-07_2023-12-06' -> '2023-10-07'."""
    parts = window_str.split("_")
    return f"{parts[1]}"


def create_buildings_with_preds_for_admin(
    adm1_name: str,
    merged_fps: list[Path],
    folder_preds: Path,
    verbose: int = 0,
) -> None:
    """
    Assign pixel predictions to buildings for one admin unit.

    Mirrors Dietrich et al. create_gdf_overture_with_preds() logic, adapted for HOTOSM footprints:
        1. Load buildings for admin unit
        2. Read and stack prediction rasters
        3. Vectorise pixels -> polygons
        4. Intersect with building polygons
        5. Compute area-weighted mean and max per building per date
        6. Save as GeoJSON

    Args:
        adm1_name: Governorate name e.g. 'Damascus'
        merged_fps: List of merged GeoTIFF paths
        folder_preds: Output folder for per-admin GeoJSONs
        verbose: Verbosity level
    """
    fp_out = folder_preds / f"{adm1_name.replace(' ', '_')}.geojson"
    if fp_out.exists():
        if verbose:
            print(f"  {adm1_name}: already processed")
        return

    # Load buildings for this admin unit
    gdf_buildings = load_buildings()
    gdf_buildings = gdf_buildings[gdf_buildings["adm1_name"] == adm1_name].copy()
    gdf_buildings = gdf_buildings.set_index("building_id")

    if len(gdf_buildings) == 0:
        print(f"  {adm1_name}: no buildings found")
        return

    if verbose:
        print(f"  {adm1_name}: {len(gdf_buildings):,} buildings")

    from shapely.geometry import box

    total_bounds = box(*gdf_buildings.total_bounds)

    # Get post dates from window strings
    post_dates = [get_post_date_from_window(fp.stem.replace(f"{PREFIX}_", "")) for fp in merged_fps]

    # Read and stack prediction rasters - mirrors Dietrich et al. exactly
    from src.data.utils import read_fp_within_geo

    dates_var = xr.Variable("date", pd.to_datetime(post_dates))
    preds = xr.concat(
        [read_fp_within_geo(fp, total_bounds) for fp in merged_fps], dim=dates_var
    ).squeeze(dim="band")

    if verbose:
        print(f"  {adm1_name}: rasters stacked {preds.shape}")

    # Vectorise pixels - reuses Dietrich et al.'s vectorise_xarray_3d unchanged
    gdf_pixels = vectorise_xarray_3d(preds, post_dates)
    if verbose:
        print(f"  {adm1_name}: {len(gdf_pixels):,} pixels vectorised")

    # Intersect buildings with pixels - identical to Dietrich et al.
    overlap = gpd.overlay(gdf_buildings.reset_index(), gdf_pixels, how="intersection").set_index(
        "building_id"
    )

    if len(overlap) == 0:
        print(f"  {adm1_name}: no overlaps found")
        return

    if verbose:
        print(f"  {adm1_name}: {len(overlap):,} overlaps")

    # Compute intersection area - identical to Dietrich et al.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        overlap["polygon_area"] = overlap.area

    # Compute area-weighted mean - identical to Dietrich et al.
    cols_weighted = [f"{d}_weighted_value" for d in post_dates]
    overlap[cols_weighted] = overlap[post_dates].multiply(overlap["polygon_area"], axis=0)
    grps = overlap.groupby("building_id")
    gdf_weighted_mean = grps[cols_weighted].sum().divide(grps["polygon_area"].sum(), axis=0)
    gdf_weighted_mean = gdf_weighted_mean.stack().reset_index(level=1)
    gdf_weighted_mean.columns = ["post_date", "weighted_mean"]
    gdf_weighted_mean["post_date"] = gdf_weighted_mean["post_date"].apply(lambda x: x.split("_")[0])
    gdf_weighted_mean.set_index("post_date", append=True, inplace=True)

    # Compute max - identical to Dietrich et al.
    gdf_max = overlap.groupby("building_id")[post_dates].max().stack().to_frame(name="max")
    gdf_max.index.names = ["building_id", "post_date"]

    # Merge with buildings - identical to Dietrich et al.
    gdf_buildings_with_preds = gdf_buildings.join(gdf_weighted_mean).join(gdf_max).sort_index()

    # Save
    gdf_buildings_with_preds.reset_index().to_file(fp_out, driver="GeoJSON")
    print(
        f"  {adm1_name}: saved {len(gdf_buildings_with_preds):,} building-date rows -> {fp_out.name}"
    )


def create_all_buildings_with_preds(
    merged_fps: list[Path],
    cpu: int = 3,
) -> None:
    """
    Assign pixel predictions to buildings for all admin units.

    Mirrors Dietrich et al. multi-processing aggregation logic.
    Processes each governorate separately to manage memory.
    """
    print("\n" + "=" * 60)
    print("Step 2: Assigning predictions to buildings per admin unit")
    print("=" * 60)

    folder_preds = OUTPUT_DIR / "admin_preds"
    folder_preds.mkdir(exist_ok=True, parents=True)

    # Get all admin units from buildings
    df = pd.read_parquet(BUILDINGS_FP)
    adm1_names = sorted(df["adm1_name"].dropna().unique())
    print(f"Processing {len(adm1_names)} admin units: {adm1_names}")

    args = [
        (adm1_name, merged_fps, folder_preds, 1)
        for adm1_name in adm1_names
        if not (folder_preds / f"{adm1_name.replace(' ', '_')}.geojson").exists()
    ]

    if not args:
        print("All admin units already processed.")
        return

    # Process sequentially to avoid memory issues
    # (multiprocessing version available but memory-intensive)
    for adm1_name, fps, folder, verbose in args:
        create_buildings_with_preds_for_admin(adm1_name, fps, folder, verbose)


# Step 3: aggregate


def process_admin_file(adm1_name: str) -> pd.DataFrame | None:
    """Load one admin GeoJSON and pivot to wide format."""
    folder_preds = OUTPUT_DIR / "admin_preds"
    fp = folder_preds / f"{adm1_name.replace(' ', '_')}.geojson"
    try:
        gdf = gpd.read_file(fp)
        return gdf.pivot_table(
            index="building_id",
            columns="post_date",
            values="weighted_mean",
        )
    except Exception as e:
        print(f"Error processing {adm1_name}: {e}")
        return None


def aggregate_all_preds() -> pd.DataFrame:
    """
    Aggregate all admin predictions into buildings_preds.parquet.

    Mirrors Dietrich et al. aggregate_all_preds() logic.
    """
    print("\n" + "=" * 60)
    print("Step 3: Aggregating all admin predictions")
    print("=" * 60)

    df = pd.read_parquet(BUILDINGS_FP)
    adm1_names = sorted(df["adm1_name"].dropna().unique())

    folder_preds = OUTPUT_DIR / "admin_preds"
    available = [
        a for a in adm1_names if (folder_preds / f"{a.replace(' ', '_')}.geojson").exists()
    ]
    print(f"Aggregating {len(available)} admin units...")

    df_preds = []
    for adm1_name in available:
        result = process_admin_file(adm1_name)
        if result is not None:
            df_preds.append(result)

    if not df_preds:
        print("No admin predictions found.")
        return pd.DataFrame()

    df_preds = pd.concat(df_preds, axis=0)

    # Merge with building metadata - mirrors Dietrich et al.
    df_buildings = pd.read_parquet(BUILDINGS_FP).set_index("building_id")
    df_buildings_with_preds = df_buildings.join(df_preds, how="left")

    # Save
    fp_out = OUTPUT_DIR / "buildings_preds.parquet"
    df_buildings_with_preds.to_parquet(fp_out)
    print(f"Saved to {fp_out}")
    print(f"Shape: {df_buildings_with_preds.shape}")

    # Summary
    post_war_cols = [c for c in df_preds.columns if c >= CONFLICT_START]
    if post_war_cols:
        df_buildings_with_preds["max_post_war"] = df_buildings_with_preds[post_war_cols].max(axis=1)
        summary = (
            df_buildings_with_preds.groupby("adm1_name")
            .agg(
                n_buildings=("max_post_war", "count"),
                mean_damage=("max_post_war", "mean"),
                pct_over_50=("max_post_war", lambda x: (x > 127).mean() * 100),
            )
            .round(3)
        )
        print("(mean_damage and pct_over_50 use 0-255 scale, threshold=127)")
        print(summary.to_string())

    return df_buildings_with_preds


# Main


@timeit
def pixel_postprocessing(force_recreate: bool = False) -> pd.DataFrame:
    """
    Full pixel-level postprocessing pipeline.

    Local equivalent of Dietrich et al. drive_to_result() pipeline step.
    """
    OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

    # Step 1: Merge tiles
    merged_fps = merge_all_windows(force_recreate)
    if not merged_fps:
        print("No merged rasters available. Run local_pixel_inference.py first.")
        return pd.DataFrame()

    # Step 2: Assign to buildings
    create_all_buildings_with_preds(merged_fps)

    # Step 3: Aggregate
    return aggregate_all_preds()


# Entry point
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    ap.add_argument("--city", choices=sorted(CITIES), required=True)
    ap.add_argument("--model", choices=["zero-shot", "retrained"], required=True)
    args = ap.parse_args()
    if args.model == "retrained":  # the retrained model's rasters and outputs sit in their own folders
        PROBABILITY_RASTERS_DIR = PROBABILITY_RASTERS_DIR.with_name(f"{CITY}_RETRAINED")
        MERGED_RASTERS_DIR = MERGED_RASTERS_DIR.with_name(f"{CITY}_RETRAINED")
        OUTPUT_DIR = OUTPUT_DIR.with_name(f"{CITY}_RETRAINED")
    pixel_postprocessing()
