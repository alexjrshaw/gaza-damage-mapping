"""
Make the buildings file of an Aleppo or Raqqa study box in the same layout as Gaza's gaza_buildings.parquet, so that the Gaza
postprocessing (syria_pixel_postprocessing.py) can read it unchanged. This is damascus_prepare_buildings.py with the city taken
from --city.

Gaza's file: building_id, geometry_wkb, area_m2, lon, lat, adm2_name, adm2_id (HOTOSM footprints).
This file:   building_id, geometry_wkb, area_m2, lon, lat, adm1_name         (Overture footprints with polygons, inside the box polygon)

    - footprints: data/syria/footprints/overture_buildings_geom_<alp_box|raq_box>.parquet (footprint_tiles.py download --bbox ...
      --extra-columns geometry; the exact command is in README_syria_box_stage.txt)
    - kept: footprints whose centroid lies inside the box polygon (ALP_BOX / RAQ_BOX)
    - area_m2: polygon area in UTM 37N (EPSG:32637); lon, lat: centroid (EPSG:4326)
    - adm1_name: the governorate (syr_admin1) containing the centroid; the same layer and field that damage_by_area.py uses
Footprints under 50 m2 are dropped here, as in Gaza's preprocessing.py (load_buildings() applies the same 50 m2 filter again, as in Gaza).

Usage (repository root, alex environment):
    python3 src/data/transfer_cities/retrain/syria_other/syria_prepare_buildings.py --city ALP
    python3 src/data/transfer_cities/retrain/syria_other/syria_prepare_buildings.py --city RAQ
"""
import argparse
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds
import shapely

sys.path.insert(0, "/scratch/s1214882/gaza-damage-mapping")

from src.constants import DATA_PATH
from src.data.transfer_cities.constants_transfer import TRANSFER_CITIES
from syria_cities import CITIES, city_from_argv

CODE = city_from_argv()
CITY = CITIES[CODE]["box"]
BOX_DIR = CITIES[CODE]["box_dir"]
FOOTPRINTS_FP = DATA_PATH / "syria" / "footprints" / f"overture_buildings_geom_{BOX_DIR}.parquet"
ADMIN_GDB = DATA_PATH.parent / "src" / "syria" / "data" / "raw" / "syr_admin_boundaries.gdb" / "syr_admin_boundaries.gdb"  # the zip unpacked one level deeper
ADMIN_LAYER = "syr_admin1"
ADMIN_FIELD = "adm1_name"
OUT_FP = DATA_PATH / "transfer_cities" / BOX_DIR / f"{BOX_DIR}_buildings.parquet"
UTM_CRS = "EPSG:32637"
MIN_BUILDING_AREA_M2 = 50  # as in Gaza preprocessing.py


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    ap.add_argument("--city", choices=sorted(CITIES), required=True)
    ap.add_argument("--footprints", type=Path, default=FOOTPRINTS_FP)
    a = ap.parse_args()

    aoi = gpd.read_file(TRANSFER_CITIES[CITY]["unosat_aoi"]).to_crs(4326)
    box = shapely.union_all(aoi.geometry.values)
    W, S, E, N = box.bounds
    print(f"study box {W:.4f} {S:.4f} {E:.4f} {N:.4f}")

    dataset = ds.dataset(str(a.footprints), format="parquet")
    names = dataset.schema.names
    if "geometry" not in names:
        sys.exit(f"{a.footprints} has no polygon geometry column. Columns: {names}")
    if all(f in names for f in ("xmin", "ymin", "xmax", "ymax")):
        expr = (pc.field("xmax") >= W) & (pc.field("xmin") <= E) & (pc.field("ymax") >= S) & (pc.field("ymin") <= N)
    elif "bbox" in names:
        expr = ((pc.field("bbox", "xmax") >= W) & (pc.field("bbox", "xmin") <= E)
                & (pc.field("bbox", "ymax") >= S) & (pc.field("bbox", "ymin") <= N))
    else:
        expr = None

    kept = []
    for batch in dataset.to_batches(columns=["geometry"], filter=expr, batch_size=200_000):
        if batch.num_rows == 0:
            continue
        g = shapely.from_wkb(batch.column("geometry").to_numpy(zero_copy_only=False))
        g = g[~shapely.is_missing(g) & ~shapely.is_empty(g)]
        # centroid computed in UTM and converted back, as in Gaza (only_in_gaza_and_relevant_properties)
        c = gpd.GeoSeries(g, crs=4326).to_crs(UTM_CRS).centroid.to_crs(4326)
        inside = shapely.contains_xy(box, c.x.to_numpy(), c.y.to_numpy())
        if inside.any():
            kept.append(g[inside])
    if not kept:
        sys.exit("No footprints inside the study box. Check --footprints.")
    geoms = np.concatenate(kept)
    gdf = gpd.GeoDataFrame(geometry=geoms, crs=4326)
    print(f"{len(gdf):,} footprints with their centroid in the box")

    gdf_proj = gdf.to_crs(UTM_CRS)
    gdf["area_m2"] = gdf_proj.geometry.area.to_numpy()
    cen = gdf_proj.geometry.centroid.to_crs(4326)
    gdf["lon"], gdf["lat"] = cen.x.to_numpy(), cen.y.to_numpy()

    gdf = gdf[gdf["area_m2"] >= MIN_BUILDING_AREA_M2].reset_index(drop=True)
    print(f"{len(gdf):,} footprints of at least {MIN_BUILDING_AREA_M2} m2")

    adm = gpd.read_file(ADMIN_GDB, layer=ADMIN_LAYER).to_crs(4326)
    if ADMIN_FIELD not in adm.columns:
        sys.exit(f"{ADMIN_LAYER} has no field {ADMIN_FIELD}. Fields: {[c for c in adm.columns if c != 'geometry']}")
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(gdf["lon"], gdf["lat"]), crs=4326)  # centroid sjoin, as in Gaza add_admin_info
    jn = gpd.sjoin(pts, adm[[ADMIN_FIELD, "geometry"]], how="left", predicate="within")
    jn = jn[~jn.index.duplicated(keep="first")]
    gdf[ADMIN_FIELD] = jn[ADMIN_FIELD].reindex(gdf.index).to_numpy()
    n_none = gdf[ADMIN_FIELD].isna().sum()
    if n_none:
        print(f"{n_none:,} footprints fall in no governorate polygon; they are left out, as Gaza leaves out buildings without an admin unit")
    gdf = gdf[gdf[ADMIN_FIELD].notna()].reset_index(drop=True)

    out = pd.DataFrame({
        "building_id": np.arange(len(gdf)),
        "geometry_wkb": shapely.to_wkb(gdf.geometry.values),
        "area_m2": gdf["area_m2"],
        "lon": gdf["lon"],
        "lat": gdf["lat"],
        ADMIN_FIELD: gdf[ADMIN_FIELD],
    })
    OUT_FP.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT_FP)
    print(f"\nSaved {len(out):,} buildings to {OUT_FP}")
    print(out.groupby(ADMIN_FIELD).agg(n_buildings=("building_id", "count"), n_50m2_or_more=("area_m2", lambda x: (x >= 50).sum())).to_string())


if __name__ == "__main__":
    main()
