"""
Health facilities (OSM points) against the building damage flags, for one study box (--city DAM, ALP or RAQ). Same structure as syria_schools_rag.py.

Input: data/syria/validation/health/Health_filtered.shp (the shapefile needs all its parts in the same folder). There is no independent damage data
for the health facilities, so every result is the model's estimate for the buildings at and around the point.
For each facility inside the study box it gives:
  1. the nearest building footprint within 25 m (if any), whether the point lies inside it, and that building's damage flags;
  2. the buildings within 25, 50 and 100 m of the point (a point is often beside its building, not on it), and how many of them each model flags.
It prints one count per amenity (hospital, clinic, doctors, ...): how many facilities have a footprint and how many of those footprints are flagged.

Uses the flags that make_damage_geopackage.py wrote (data/transfer_cities/pixel_postprocessing/<BOX>/<box_dir>_damage.gpkg). Nothing is recomputed.

Usage (repository root, alex environment):
    python3 src/data/transfer_cities/retrain/syria_other/syria_health_damage.py --city ALP
Output, next to the damage GeoPackage:
    <box_dir>_health_damage.gpkg   layer "health_damage" (points, EPSG:4326), for ArcGIS Pro
    <box_dir>_health_damage.csv
Fields: shp_record (the facility's record number in the shapefile), name, name_en, amenity, healthcare, osm_id, footprint_within_25m, building_id, dist_m
(0 = the point is inside the footprint), point_inside_footprint, the flags damaged_zs_t050, damaged_zs_t067 and the retrained one, and for each radius R:
n_bld_Rm, <flag>_n_Rm (how many of those buildings are flagged) and <flag>_share_Rm.
"""
import argparse
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

sys.path.insert(0, "/scratch/s1214882/gaza-damage-mapping")

from src.constants import DATA_PATH

PP = DATA_PATH / "transfer_cities" / "pixel_postprocessing"
IN = DATA_PATH / "syria" / "validation"
BOX = {"DAM": ("DAM_BOX", "dam_box"), "ALP": ("ALP_BOX", "alp_box"), "RAQ": ("RAQ_BOX", "raq_box")}
UTM = 32637  # UTM 37N, as the footprints
MAX_DIST_M = 25  # a facility is matched to a footprint only within this distance
RADII = (25, 50, 100)  # metres, for the buildings around the point


def match(points, bld, cols):
    """Nearest footprint within MAX_DIST_M for each point (points and bld both in UTM); unmatched points keep NaN."""
    j = gpd.sjoin_nearest(points, bld[["building_id", "geometry"] + cols], how="left", max_distance=MAX_DIST_M, distance_col="dist_m")
    j = j.sort_values("dist_m")
    j = j[~j.index.duplicated(keep="first")].sort_index()
    return j.drop(columns=["index_right"], errors="ignore")


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    ap.add_argument("--city", choices=sorted(BOX), required=True)
    a = ap.parse_args()
    box, box_dir = BOX[a.city]
    gpkg = PP / box / f"{box_dir}_damage.gpkg"
    if not gpkg.exists():
        sys.exit(f"{gpkg} not found: run make_damage_geopackage.py --city {a.city} first")

    bld = gpd.read_file(gpkg, layer="buildings").to_crs(UTM)
    flags = [c for c in bld.columns if c.startswith("damaged_")]
    area = shapely.box(*bld.total_bounds).buffer(MAX_DIST_M)
    print(f"{a.city}: {len(bld):,} buildings, flags: {', '.join(flags)}")

    h = gpd.read_file(IN / "health" / "Health_filtered.shp").to_crs(UTM)
    h["shp_record"] = h.index
    hg = h[h.within(area)].reset_index(drop=True)
    print(f"HEALTH FACILITIES: {len(hg)} of {len(h)} in the shapefile are inside the study area")
    if not len(hg):
        sys.exit("No health facilities in this study area.")

    out = match(hg, bld, flags)
    out["footprint_within_25m"] = out["building_id"].notna().astype(int)
    out["point_inside_footprint"] = np.where(out["footprint_within_25m"] == 1, (out["dist_m"] == 0).astype(int), np.nan)
    for r in RADII:
        buf = gpd.GeoDataFrame(geometry=hg.geometry.buffer(r), crs=hg.crs)
        j = gpd.sjoin(buf, bld[["building_id"] + flags + ["geometry"]], how="left", predicate="intersects")
        g = j.groupby(level=0)
        out[f"n_bld_{r}m"] = g["building_id"].count().astype(int)
        for f in flags:
            out[f"{f[8:]}_n_{r}m"] = g[f].sum().astype(int)
            out[f"{f[8:]}_share_{r}m"] = (out[f"{f[8:]}_n_{r}m"] / out[f"n_bld_{r}m"].replace(0, np.nan)).round(4)

    print(f"\nHEALTH FACILITIES BY AMENITY: how many have a footprint within {MAX_DIST_M} m, and how many of those footprints each model flags as damaged")
    rows = []
    for k in sorted(out["amenity"].dropna().unique()) + ["ALL"]:
        g = out if k == "ALL" else out[out["amenity"] == k]
        m = g[g["footprint_within_25m"] == 1]
        rows.append({"amenity": k, "facilities": len(g), "with footprint": len(m), "no footprint": len(g) - len(m), **{f[8:]: f"{int(m[f].sum())}/{len(m)}" for f in flags}})
    print(pd.DataFrame(rows).to_string(index=False))

    keep = ["shp_record"] + [c for c in ("name", "name_en", "amenity", "healthcare", "osm_id") if c in out.columns]
    keep += ["footprint_within_25m", "building_id", "dist_m", "point_inside_footprint"] + flags
    keep += [c for c in out.columns if c.startswith("n_bld_") or "_n_" in c or "_share_" in c]
    g = out[keep + ["geometry"]].to_crs(4326)
    fp = PP / box / f"{box_dir}_health_damage.gpkg"
    fp.unlink(missing_ok=True)
    g.to_file(fp, layer="health_damage", driver="GPKG")
    pd.DataFrame(g.drop(columns="geometry")).to_csv(PP / box / f"{box_dir}_health_damage.csv", index=False)
    print(f"\nWrote {fp} (layer 'health_damage') and the CSV next to it.")


if __name__ == "__main__":
    main()
