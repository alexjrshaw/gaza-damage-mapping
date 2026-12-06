"""
Schools validation and health-facility damage for one study box (--city DAM, ALP or RAQ).

Uses the building damage flags that make_damage_geopackage.py already wrote (data/transfer_cities/pixel_postprocessing/<BOX>/<box_dir>_damage.gpkg),
so run that first. Nothing about the model or the thresholds changes; the flags are Equation 3 over w04-w15 (damage at any time up to late 2025).

1. SCHOOLS (supervisor's 2025 schools list, 130 damaged / 130 undamaged): each school with a GPS error of at most MAX_GPS_M is matched to the
   nearest building footprint within MAX_DIST_M. For each flag set (zero-shot t=0.5, zero-shot t=0.67, retrained) the table gives
   recall (damaged schools flagged), specificity (undamaged schools not flagged), balanced accuracy and precision, with 95% Wilson intervals.
   It is shown for all damaged schools and for the conflict-involved ones only. The list is balanced 50/50 by design, so precision is not
   comparable with the city-wide figures; use recall and specificity.
2. HEALTH FACILITIES (OSM points): each facility is matched to the nearest footprint within MAX_DIST_M and given the flag of that building.

Input files on Forth (the shapefile needs all its parts, .shp .shx .dbf .prj .cpg, in the same folder):
    data/syria/validation/schools/syria_school_damage_training.xlsx
    data/syria/validation/health/Health_filtered.shp

Usage (repository root, alex environment):
    python3 src/data/transfer_cities/retrain/syria_other/syria_schools_health.py --city DAM
Output, next to the damage GeoPackage:
    <box_dir>_schools_health.gpkg   layers "schools" and "health_facilities" (EPSG:4326), for ArcGIS Pro
    <box_dir>_schools_validation.csv, <box_dir>_health_facilities.csv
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
IN = DATA_PATH / "syria" / "validation"  # schools/ and health/ subfolders
BOX = {"DAM": ("DAM_BOX", "dam_box"), "ALP": ("ALP_BOX", "alp_box"), "RAQ": ("RAQ_BOX", "raq_box")}
UTM = 32637  # UTM 37N, as the footprints
MAX_DIST_M = 25  # a point is matched to a footprint only within this distance
MAX_GPS_M = 20  # schools with a worse GPS error are not used for validation


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def match(points, bld, cols):
    """Nearest footprint within MAX_DIST_M for each point (points and bld both in UTM); unmatched points keep NaN."""
    j = gpd.sjoin_nearest(points, bld[["building_id", "geometry"] + cols], how="left", max_distance=MAX_DIST_M, distance_col="dist_m")
    j = j.sort_values("dist_m")
    j = j[~j.index.duplicated(keep="first")].sort_index()
    return j.drop(columns=["index_right"], errors="ignore")


def pct(k, n):
    lo, hi = wilson(k, n)
    return f"{k / n * 100:5.1f}% ({lo * 100:4.1f}-{hi * 100:4.1f})" if n else "   n/a"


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
    cols = flags + [c for c in ("max_post_zs", "max_post_rt") if c in bld.columns]
    area = shapely.box(*bld.total_bounds).buffer(MAX_DIST_M)
    print(f"{a.city}: {len(bld):,} buildings, flags: {', '.join(flags)}")

    # schools
    s = pd.read_excel(IN / "schools" / "syria_school_damage_training.xlsx").rename(
        columns={"reason: conflict damage": "conflict", "reason: earthquake damage": "earthquake", "reason: general damage": "general"}
    )
    sg = gpd.GeoDataFrame(s, geometry=gpd.points_from_xy(s["longitude"], s["latitude"]), crs=4326).to_crs(UTM)
    sg = sg[sg.within(area)]
    n_area = len(sg)
    sg = sg[sg["gps_precision"] <= MAX_GPS_M]
    sm = match(sg, bld, cols)
    sm = sm[sm["building_id"].notna()].copy()
    print(f"\nSCHOOLS: {n_area} inside the study area, {len(sg)} with GPS error <= {MAX_GPS_M} m, {len(sm)} matched to a footprint within {MAX_DIST_M} m")
    print(f"         damaged {int((sm['label'] == 'Damaged').sum())}, undamaged {int((sm['label'] == 'Undamaged').sum())}")
    dmg, und = sm["label"] == "Damaged", sm["label"] == "Undamaged"
    subsets = {"all damaged schools": dmg, "conflict-involved damaged schools": dmg & (sm["conflict"] == 1)}
    for sname, sel in subsets.items():
        print(f"\n  {sname} (n={int(sel.sum())}) vs undamaged (n={int(und.sum())});  95% Wilson interval in brackets")
        print(f"  {'flag':14s} {'recall':>22s} {'specificity':>22s} {'balanced acc':>13s} {'precision':>10s}")
        for f in flags:
            tp, fn = int(sm.loc[sel, f].sum()), int((sm.loc[sel, f] == 0).sum())
            fp, tn = int(sm.loc[und, f].sum()), int((sm.loc[und, f] == 0).sum())
            rec, spec = tp / (tp + fn) if tp + fn else np.nan, tn / (tn + fp) if tn + fp else np.nan
            prec = tp / (tp + fp) if tp + fp else np.nan
            print(f"  {f[8:]:14s} {pct(tp, tp + fn):>22s} {pct(tn, tn + fp):>22s} {(rec + spec) / 2 * 100:12.1f}% {prec * 100:9.1f}%")
    for f in flags:
        sm["outcome_" + f[8:]] = np.select(
            [dmg & (sm[f] == 1), dmg & (sm[f] == 0), und & (sm[f] == 1)], ["TP", "FN", "FP"], default="TN"
        )

    # health facilities
    h = gpd.read_file(IN / "health" / "Health_filtered.shp").to_crs(UTM)
    h = h[h.within(area)]
    hm = match(h, bld, cols)
    hm["matched"] = hm["building_id"].notna()
    print(f"\nHEALTH FACILITIES: {len(h)} inside the study area, {int(hm['matched'].sum())} matched to a footprint within {MAX_DIST_M} m")
    t = hm[hm["matched"]]
    rows = []
    for am, g in [("all", t)] + [(k, v) for k, v in t.groupby("amenity")]:
        rows.append({"amenity": am, "matched": len(g), **{f[8:]: int(g[f].sum()) for f in flags}})
    print("  estimated damaged (building flagged), by amenity:")
    print(pd.DataFrame(rows).to_string(index=False))

    # outputs
    out = PP / box / f"{box_dir}_schools_health.gpkg"
    out.unlink(missing_ok=True)
    keep_s = ["school_code", "school_name_arabic", "governorate", "gps_precision", "conflict", "earthquake", "general", "status", "label",
              "building_id", "dist_m"] + cols + [c for c in sm.columns if c.startswith("outcome_")]
    keep_h = [c for c in ("name", "name_en", "amenity", "healthcare", "osm_id", "building_id", "dist_m") if c in hm.columns] + cols
    for name, gdf, keep, csv in [
        ("schools", sm, keep_s, f"{box_dir}_schools_validation.csv"),
        ("health_facilities", hm[hm["matched"]], keep_h, f"{box_dir}_health_facilities.csv"),
    ]:
        g = gdf[keep + ["geometry"]].to_crs(4326)
        g.to_file(out, layer=name, driver="GPKG")
        pd.DataFrame(g.drop(columns="geometry")).to_csv(PP / box / csv, index=False)
    print(f"\nWrote {out} (layers 'schools', 'health_facilities') and the two CSV files next to it.")


if __name__ == "__main__":
    main()
