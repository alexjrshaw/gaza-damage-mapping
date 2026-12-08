"""
Schools of the RAG list against the building damage flags, for one study box (--city DAM, ALP or RAQ).

Input: school_RAG_list.xlsx (one row per school; columns CLASS, RAG, RAG_DESC and the coordinates LAT_WGS84 / LON_WGS84). RAG is the schools'
operational status, not a damage grade:
    GREEN    fully operational, or only non-structural disruption (staffing, supplies, access)
    AMBER    partially operational with structural damage present (conflict, earthquake, general deterioration, occupied for other use)
    RED      non-operational (school confirmed not functioning; the cause is not given)
    UNKNOWN  no operational data returned
For each school inside the study box it gives:
  1. the nearest building footprint within 25 m (if any) and that building's damage flags, so each school can be seen as sitting on a
     damaged building, an undamaged building, or no footprint at all;
  2. the buildings within 100 m and within 250 m of the school, and how many of them each model flags (the area around the school, which does not
     depend on matching the point to one footprint).
It prints one count per group (GREEN, AMBER, RED, UNKNOWN): how many schools have a footprint and how many of those footprints are flagged.

Uses the flags that make_damage_geopackage.py wrote (data/transfer_cities/pixel_postprocessing/<BOX>/<box_dir>_damage.gpkg). Nothing is recomputed.

Usage (repository root, alex environment; put the spreadsheet in data/syria/validation/schools/ or give --xlsx):
    python3 src/data/transfer_cities/retrain/syria_other/syria_schools_rag.py --city ALP
Output, next to the damage GeoPackage:
    <box_dir>_schools_rag.gpkg   layer "schools_rag" (points, EPSG:4326), for ArcGIS Pro
    <box_dir>_schools_rag.csv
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
MAX_DIST_M = 25  # a school is matched to a footprint only within this distance
RADII = (100, 250)  # metres, for the area around the school
GROUPS = ("GREEN", "AMBER", "RED", "UNKNOWN")


def match(points, bld, cols):
    """Nearest footprint within MAX_DIST_M for each point (points and bld both in UTM); unmatched points keep NaN."""
    j = gpd.sjoin_nearest(points, bld[["building_id", "geometry"] + cols], how="left", max_distance=MAX_DIST_M, distance_col="dist_m")
    j = j.sort_values("dist_m")
    j = j[~j.index.duplicated(keep="first")].sort_index()
    return j.drop(columns=["index_right"], errors="ignore")


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    ap.add_argument("--city", choices=sorted(BOX), required=True)
    ap.add_argument("--xlsx", default=str(IN / "schools" / "school_RAG_list.xlsx"))
    a = ap.parse_args()
    box, box_dir = BOX[a.city]
    gpkg = PP / box / f"{box_dir}_damage.gpkg"
    if not gpkg.exists():
        sys.exit(f"{gpkg} not found: run make_damage_geopackage.py --city {a.city} first")

    bld = gpd.read_file(gpkg, layer="buildings").to_crs(UTM)
    flags = [c for c in bld.columns if c.startswith("damaged_")]
    area = shapely.box(*bld.total_bounds).buffer(MAX_DIST_M)
    print(f"{a.city}: {len(bld):,} buildings, flags: {', '.join(flags)}")

    s = pd.read_excel(a.xlsx)
    s["row"] = s.index + 2  # the row number in the spreadsheet
    s["lat"] = pd.to_numeric(s["LAT_WGS84"], errors="coerce")
    s["lon"] = pd.to_numeric(s["LON_WGS84"], errors="coerce")
    s = s.dropna(subset=["lat", "lon"])
    sg = gpd.GeoDataFrame(s, geometry=gpd.points_from_xy(s["lon"], s["lat"]), crs=4326).to_crs(UTM)
    sg = sg[sg.within(area)].reset_index(drop=True)
    print(f"SCHOOLS: {len(sg)} of {len(s)} in the list are inside the study area")
    if not len(sg):
        sys.exit("No schools in this study area.")

    out = match(sg, bld, flags)
    out["footprint_within_25m"] = out["building_id"].notna().astype(int)
    for r in RADII:
        buf = gpd.GeoDataFrame(geometry=sg.geometry.buffer(r), crs=sg.crs)
        j = gpd.sjoin(buf, bld[["building_id"] + flags + ["geometry"]], how="left", predicate="intersects")
        g = j.groupby(level=0)
        out[f"n_bld_{r}m"] = g["building_id"].count().astype(int)
        for f in flags:
            out[f"{f[8:]}_n_{r}m"] = g[f].sum().astype(int)
            out[f"{f[8:]}_share_{r}m"] = (out[f"{f[8:]}_n_{r}m"] / out[f"n_bld_{r}m"].replace(0, np.nan)).round(4)

    print(f"\nSCHOOLS BY GROUP: how many have a footprint within {MAX_DIST_M} m, and how many of those footprints each model flags as damaged")
    rows = []
    for k in list(GROUPS) + ["ALL"]:
        g = out if k == "ALL" else out[out["RAG"] == k]
        if not len(g):
            continue
        m = g[g["footprint_within_25m"] == 1]
        rows.append({"group": k, "schools": len(g), "with footprint": len(m), "no footprint": len(g) - len(m), **{f[8:]: f"{int(m[f].sum())}/{len(m)}" for f in flags}})
    print(pd.DataFrame(rows).to_string(index=False))

    keep = ["row", "NAME_AR", "DISTRICT", "SUB_DIST", "LOCATION", "CLASS", "RAG", "RAG_DESC", "PART_RSNS", "footprint_within_25m", "building_id", "dist_m"]
    keep += flags + [c for c in out.columns if c.startswith("n_bld_") or "_n_" in c or "_share_" in c]
    g = out[keep + ["geometry"]].to_crs(4326)
    fp = PP / box / f"{box_dir}_schools_rag.gpkg"
    fp.unlink(missing_ok=True)
    g.to_file(fp, layer="schools_rag", driver="GPKG")
    pd.DataFrame(g.drop(columns="geometry")).to_csv(PP / box / f"{box_dir}_schools_rag.csv", index=False)
    print(f"\nWrote {fp} (layer 'schools_rag') and the CSV next to it.")


if __name__ == "__main__":
    main()
