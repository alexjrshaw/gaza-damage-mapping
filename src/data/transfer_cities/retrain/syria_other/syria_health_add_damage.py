"""Health facilities spreadsheet with the model damage results added on the end.

Writes a NEW file, pixel_postprocessing/syria_health_with_damage.xlsx. The raw
Health_filtered.shp and the per-city *_health_damage.csv files are only read.

Sheet 1: the shapefile's own attribute columns (unchanged), then LONGITUDE and
         LATITUDE (WGS84, because a spreadsheet cannot hold the point geometry),
         then the damage columns.
Sheet 2: what each added column means.

Usage (from anywhere):
    python syria_health_add_damage.py --shp /path/to/Health_filtered.shp
"""
import argparse
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd

ROOT = Path(__file__).resolve().parents[5]
PP = ROOT / "data" / "transfer_cities" / "pixel_postprocessing"
CITIES = {
    "DAM": ("DAM_BOX", "dam_box", 0.41),
    "ALP": ("ALP_BOX", "alp_box", 0.555),
    "RAQ": ("RAQ_BOX", "raq_box", 0.565),
}
RADII = (25, 50, 100)


def flag01(v):
    """1 / 0 for a True / False value, None (blank) when the value is missing."""
    if pd.isna(v):
        return None
    return int(str(v).strip().lower() in ("true", "1", "1.0"))


def norm_id(v):
    if pd.isna(v):
        return ""
    s = str(v).strip()
    return s[:-2] if s.endswith(".0") else s


def need(df, col, label):
    if col not in df.columns:
        sys.exit(f"{label}: column '{col}' not found. Columns are: {list(df.columns)}")
    return col


def city_frame(city):
    box, pre, thr = CITIES[city]
    df = pd.read_csv(PP / box / f"{pre}_health_damage.csv")
    need(df, "shp_record", city)
    zs50 = need(df, "damaged_zs_t050", city)
    zs67 = need(df, "damaged_zs_t067", city)
    rt = [c for c in df.columns if c.startswith("damaged_rt_")]
    if len(rt) != 1:
        sys.exit(f"{city}: expected one damaged_rt_* column, found {rt}")
    rt = rt[0]

    out = pd.DataFrame({"shp_record": df["shp_record"], "osm_id_csv": df["osm_id"].map(norm_id)})
    out["DAMAGE_AREA"] = box
    out["FOOTPRINT_WITHIN_25M"] = df[need(df, "footprint_within_25m", city)].map(flag01)
    out["FOOTPRINT_DIST_M"] = df[need(df, "dist_m", city)].round(1)
    out["POINT_INSIDE_FOOTPRINT"] = df[need(df, "point_inside_footprint", city)].map(flag01)
    out["FLAG_ZEROSHOT_0.5"] = df[zs50].map(flag01)
    out["FLAG_ZEROSHOT_0.67"] = df[zs67].map(flag01)
    out["FLAG_RETRAINED"] = df[rt].map(flag01)
    out["RETRAINED_THRESHOLD"] = thr
    for r in RADII:
        out[f"BLDG_{r}M"] = df[need(df, f"n_bld_{r}m", city)]
        zs_share = need(df, f"zs_t067_share_{r}m", city)
        rt_share = [c for c in df.columns if c.startswith("rt_") and c.endswith(f"_share_{r}m")]
        if len(rt_share) != 1:
            sys.exit(f"{city}: expected one rt_*_share_{r}m column, found {rt_share}")
        out[f"FLAGGED_SHARE_{r}M_ZS0.67"] = df[zs_share].round(3)
        out[f"FLAGGED_SHARE_{r}M_RETRAINED"] = df[rt_share[0]].round(3)
    return out


NOTES = [
    ("LONGITUDE, LATITUDE", "Point location in WGS84 (taken from the shapefile geometry)."),
    ("DAMAGE_AREA", "Which city box the facility falls in. Blank = outside all three boxes, so no damage result."),
    ("FOOTPRINT_WITHIN_25M", "1 = a building footprint lies within 25 m of the point; 0 = none. Flags below are blank when 0."),
    ("FOOTPRINT_DIST_M", "Distance in metres to the nearest footprint (0 = the point is inside the footprint)."),
    ("POINT_INSIDE_FOOTPRINT", "1 = the point falls inside a building footprint (distance 0)."),
    ("FLAG_ZEROSHOT_0.5", "1 = the nearest footprint is flagged damaged by the zero-shot Gaza model at probability 0.5 (cumulative to Dec 2025); 0 = not flagged."),
    ("FLAG_ZEROSHOT_0.67", "As above at the stricter 0.67 threshold."),
    ("FLAG_RETRAINED", "As above for the locally retrained model, at the threshold in the next column."),
    ("RETRAINED_THRESHOLD", "Retrained-model threshold: Damascus 0.41, Aleppo 0.555, Raqqa 0.565."),
    ("BLDG_25M / 50M / 100M", "Number of building footprints within that distance of the point."),
    ("FLAGGED_SHARE_xxM_ZS0.67", "Share (0 to 1) of those buildings flagged damaged by the zero-shot model at 0.67."),
    ("FLAGGED_SHARE_xxM_RETRAINED", "Share (0 to 1) of those buildings flagged damaged by the retrained model."),
    ("Note", "Model estimates only: there is no independent damage data for the health facilities. Flags show damage cumulative to early Dec 2025, not when it happened."),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shp", required=True, help="path to Health_filtered.shp")
    args = ap.parse_args()

    shp = gpd.read_file(args.shp)
    print(f"{args.shp}: {len(shp)} features")
    osm_col = {c.lower(): c for c in shp.columns}.get("osm_id")
    if osm_col is None:
        sys.exit(f"No osm_id column in the shapefile. Columns are: {list(shp.columns)}")

    dmg = pd.concat([city_frame(c) for c in CITIES], ignore_index=True)
    if dmg["shp_record"].duplicated().any():
        sys.exit("A shp_record appears in more than one city file.")

    # find how shp_record counts the shapefile rows (0-based or 1-based) and check osm_id on every row
    shp_ids = shp[osm_col].map(norm_id).tolist()
    best = None
    for off in (0, 1):
        idx = dmg["shp_record"].astype(int) - off
        if idx.min() < 0 or idx.max() >= len(shp):
            continue
        bad = int((idx.map(lambda i: shp_ids[i]) != dmg["osm_id_csv"]).sum())
        if best is None or bad < best[1]:
            best = (off, bad)
    if best is None or best[1] > 0:
        sys.exit(f"shp_record does not line up with the shapefile rows (best: {best}). Nothing written.")
    off = best[0]
    print(f"shp_record is {off}-based; osm_id matches on all {len(dmg)} damage rows")
    dmg["_row"] = dmg["shp_record"].astype(int) - off

    g = shp.to_crs(4326).geometry
    base = pd.DataFrame(shp.drop(columns="geometry"))
    base["LONGITUDE"] = g.x.round(6)
    base["LATITUDE"] = g.y.round(6)
    base["_row"] = range(len(base))
    keep = [c for c in dmg.columns if c not in ("shp_record", "osm_id_csv")]
    out = base.merge(dmg[keep], on="_row", how="left").drop(columns="_row")

    new_cols = [c for c in keep if c != "_row"]
    # whole-number columns stay whole numbers despite the blanks
    for c in new_cols:
        if c.startswith(("FOOTPRINT_WITHIN", "POINT_INSIDE", "FLAG_", "BLDG_")):
            out[c] = out[c].astype("Int64")

    path = PP / "syria_health_with_damage.xlsx"
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        out.to_excel(xw, sheet_name="Health facilities", index=False)
        pd.DataFrame(NOTES, columns=["Column", "Meaning"]).to_excel(xw, sheet_name="Damage columns", index=False)
        xw.sheets["Health facilities"].freeze_panes = "A2"
    print(f"wrote {path}  ({len(out)} rows, {len(base.columns)} original+coordinate columns, {len(new_cols)} damage columns)")
    print("rows with a damage result by area:\n", out["DAMAGE_AREA"].value_counts(dropna=False).to_string())
    for c in ("FLAG_ZEROSHOT_0.5", "FLAG_ZEROSHOT_0.67", "FLAG_RETRAINED"):
        print(c, "flagged:", int((out[c] == 1).sum()))


if __name__ == "__main__":
    main()
