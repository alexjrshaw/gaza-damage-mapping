#!/usr/bin/env python3
"""
Damaged-building counts for a governorate and its neighbourhoods, the way the Gaza pipeline counts them.

Gaza (src/postprocessing/classify_building_damage.py, add_admin_info): every building gets the admin unit its CENTRE
POINT lies within (gpd.sjoin, predicate "within"), Equation 3 gives damaged 0/1, and the summary per unit is

    n_buildings = count of damaged,  n_damaged = sum of damaged,  pct_damaged = mean of damaged x 100,
    mean_max_post = mean of max_post   (all rounded to 2 decimals)

Nothing else is added: no recall or precision correction. Buildings that were not assessed (damaged missing: a tile with
fewer than 10 buildings, or a polygon under 50 m2) are not in n_buildings, as with Gaza's count.

Input is the buildings_classified.parquet of classify_buildings.py (columns lon, lat, damaged, max_post).

  python3 src/syria/damage_by_area.py --classified data/syria/ee_run_TAG/buildings_classified.parquet \\
      --areas src/syria/data/raw/syr_admin_boundaries.gdb --admin1-layer syr_admin1 --admin1-where admin1Name_en=Damascus \\
      --neigh-layer syr_neighborhoods [--neigh-name-field FIELD]

Writes damage_by_area.csv next to the input (or --out): one row for the governorate, then one per neighbourhood whose
representative point lies inside the governorate.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def read(path, layer):
    import geopandas as gpd

    g = gpd.read_file(path, layer=layer) if layer else gpd.read_file(path)
    if g.crs is not None and g.crs.to_epsg() != 4326:
        g = g.to_crs(4326)
    return g[g.geometry.notna() & ~g.geometry.is_empty]


def where_filter(gdf, conds, what):
    for cond in conds or []:
        field, _, value = cond.partition("=")
        field = field.strip()
        if field not in gdf.columns:
            sys.exit(f"{what} has no field '{field}'. Fields: {', '.join(c for c in gdf.columns if c != 'geometry')}")
        wanted = {v.strip().lower() for v in value.split(",")}
        hit = gdf[field].astype(str).str.strip().str.lower().isin(wanted)
        if not hit.any():
            vals = sorted(gdf[field].dropna().astype(str).unique())
            sys.exit(f"No feature with {field} = {value} in {what}. Values: {', '.join(vals[:40])}{' ...' if len(vals) > 40 else ''}")
        gdf = gdf[hit]
    return gdf


def pick_name_field(gdf, wanted):
    cols = [c for c in gdf.columns if c != "geometry"]
    if wanted:
        if wanted not in cols:
            sys.exit(f"the neighbourhood layer has no field {wanted!r}. Fields: {cols}")
        return wanted
    for pat in (r"name.*_?en$|name_?en|enname|name_e", r"^name$|neigh.*name|nbhd.*name|name"):
        hit = [c for c in cols if re.search(pat, c, re.I)]
        if hit:
            print(f"neighbourhood name field: {hit[0]!r} (give --neigh-name-field to change; fields: {cols})")
            return hit[0]
    sys.exit(f"cannot guess the neighbourhood name field; fields: {cols}; give --neigh-name-field")


def summarise(df, key):
    """Gaza's per-unit summary."""
    return (
        df.groupby(key)
        .agg(n_buildings=("damaged", "count"), n_damaged=("damaged", "sum"),
             pct_damaged=("damaged", lambda x: x.mean() * 100), mean_max_post=("max_post", "mean"))
        .round(2)
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    ap.add_argument("--classified", required=True, help="buildings_classified.parquet")
    ap.add_argument("--areas", required=True, help="admin boundary file or geodatabase")
    ap.add_argument("--admin1-layer")
    ap.add_argument("--admin1-where", nargs="+", metavar="FIELD=VALUE", help="pick the governorate")
    ap.add_argument("--neigh-layer")
    ap.add_argument("--neigh-file", help="neighbourhoods file, if not --areas")
    ap.add_argument("--neigh-name-field")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    import geopandas as gpd
    import shapely

    b = pd.read_parquet(a.classified, columns=["lon", "lat", "damaged", "max_post"])
    n_all = len(b)
    b = b[b["damaged"].notna()].copy()
    b["damaged"] = b["damaged"].astype(int)
    print(f"{n_all:,} buildings in the file; {len(b):,} assessed (damaged 0/1); {n_all - len(b):,} not assessed and left out")
    pts = gpd.GeoDataFrame(b[["damaged", "max_post"]], geometry=gpd.points_from_xy(b.lon, b.lat), crs=4326)

    gov = where_filter(read(a.areas, a.admin1_layer), a.admin1_where, "the governorate layer")
    gov_geom = shapely.union_all(shapely.make_valid(np.asarray(gov.geometry.values)))
    gov_gdf = gpd.GeoDataFrame({"area": ["Governorate"]}, geometry=[gov_geom], crs=4326)

    rows = []
    j = gpd.sjoin(pts, gov_gdf, how="inner", predicate="within")
    s = summarise(j.assign(area="Governorate"), "area")
    rows.append(s)
    print(f"\nGovernorate: {int(s.n_buildings.iloc[0]):,} buildings, {int(s.n_damaged.iloc[0]):,} damaged ({s.pct_damaged.iloc[0]:.2f}%)")

    if a.neigh_layer or a.neigh_file:
        nb = read(a.neigh_file or a.areas, a.neigh_layer)
        name = pick_name_field(nb, a.neigh_name_field)
        rp = shapely.point_on_surface(np.asarray(nb.geometry.values))
        nb = nb[shapely.contains_xy(gov_geom, shapely.get_x(rp), shapely.get_y(rp))][[name, "geometry"]].rename(columns={name: "area"})
        print(f"{len(nb)} neighbourhoods with a representative point inside the governorate")
        jn = gpd.sjoin(pts, nb, how="inner", predicate="within")
        dup = int(jn.index.duplicated().sum())
        if dup:
            print(f"note: {dup:,} buildings lie in more than one neighbourhood polygon; each is counted once, in the first")
            jn = jn[~jn.index.duplicated(keep="first")]
        sn = summarise(jn, "area").sort_values("n_damaged", ascending=False)
        empty = sorted(set(nb["area"]) - set(sn.index))
        rows.append(sn)
        inside_gov = len(j)
        print(f"buildings in the governorate that fall in no neighbourhood polygon: {inside_gov - len(jn):,}")
        if empty:
            print(f"neighbourhoods with no assessed building: {len(empty)}")
    out = pd.concat(rows)
    out_fp = Path(a.out) if a.out else Path(a.classified).with_name("damage_by_area.csv")
    out.to_csv(out_fp)
    print("\n" + out.head(25).to_string())
    print(f"\nWrote {out_fp} ({len(out)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
