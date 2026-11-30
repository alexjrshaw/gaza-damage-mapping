#!/usr/bin/env python3
"""
Write the Aleppo and Raqqa study boxes (both squares; Deir ez-Zor is also available with --cities DEZ).

  ALP  the smallest square around the whole city, plus a margin on every side. The city is the union of the extent of ALL UNOSAT
       1118 Aleppo points (every class) and the Aleppo neighbourhood polygons; the square is centred on the middle of that extent.
  RAQ  a square of the same area as the Damascus box (36.19 33.44 36.52 33.58), centred on the Raqqa city point of
       syr_admincapitals (the governorate capital, admin level 1). DEZ is built the same way.

  python3 src/syria/make_city_boxes.py 2>&1 | tee make_city_boxes.log

Writes test_sites/processed/alp_box/unosat_aoi.geojson and dez_box/unosat_aoi.geojson (one rectangle each, same file layout as the
other unosat_aoi.geojson files). Prints each box (W S E N), its area, its z12 tile count, how many labels fall inside it, and the
orbit-survey command for it. Reads the admin boundaries, the UNOSAT layer and the label files; changes nothing else.
"""
import argparse
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from preprocess_damascus_unosat import save_aoi  # noqa: E402
from preview_damascus_labels import find_gdb, read  # noqa: E402
from preview_unosat_city_labels import z12_tiles  # noqa: E402

CITIES = {
    "ALP": dict(id="ALP_BOX", name="Aleppo", pattern=r"aleppo|halab", date="2016-09-18", out="alp_box", labels="alp_city",
                survey="data/syria/orbit_survey_alp_box", token="_1118_", layer="Damage_Sites_Aleppo_SDA", mode="extent"),
    "DEZ": dict(id="DEZ_BOX", name="Deir ez-Zor", pattern=r"deir.?ez.?zo|dayr.?az.?zawr", date="2017-11-09", out="dez_box", labels="dez_city",
                survey="data/syria/orbit_survey_dez_box", token="_1190_", layer="Damage_Sites_Deir_ez_Zor", mode="area"),
    "RAQ": dict(id="RAQ_BOX", name="Raqqa", pattern=r"raqq?a", date="2017-10-21", out="raq_box", labels="raq_city",
                survey="data/syria/orbit_survey_raq_box", token="_1192_", layer="Damage_Sites_Raqqa_CDA_Ex_wroads", mode="area"),
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    ap.add_argument("--gdb", default="src/syria/data/raw/syr_admin_boundaries.gdb/syr_admin_boundaries.gdb")
    ap.add_argument("--root", default="src/syria/data/raw", help="where the UNOSAT geodatabases are")
    ap.add_argument("--damascus-box", nargs=4, type=float, default=[36.19, 33.44, 36.52, 33.58], metavar=("W", "S", "E", "N"))
    ap.add_argument("--margin-km", type=float, default=0.5, help="Aleppo: margin added on every side of the city extent")
    ap.add_argument("--out-base", default="test_sites/processed")
    ap.add_argument("--cities", nargs="+", default=["ALP", "RAQ"], choices=sorted(CITIES))
    a = ap.parse_args(argv)
    import geopandas as gpd
    import shapely
    from pyproj import Geod

    geod = Geod(ellps="WGS84")
    w0, s0, e0, n0 = a.damascus_box
    area0 = abs(geod.polygon_area_perimeter([w0, e0, e0, w0], [s0, s0, n0, n0])[0])
    print(f"Damascus box {a.damascus_box}: {area0 / 1e6:,.1f} km2 (square side {math.sqrt(area0) / 1e3:.2f} km)")

    hoods = gpd.read_file(a.gdb, layer="syr_neighborhoods")
    caps = gpd.read_file(a.gdb, layer="syr_admincapitals")
    for code in a.cities:
        c = CITIES[code]
        sel = hoods[hoods["adm1_en"].astype("string").str.contains(c["pattern"], case=False, regex=True, na=False)]
        print(f"\n=== {code} {c['name']}: {len(sel)} neighbourhoods (adm1_en matching {c['pattern']!r}) ===")
        if sel.empty and c["mode"] == "extent":
            sys.exit("no neighbourhoods found")
        ctr_hood = None
        if not sel.empty:
            union = shapely.union_all(sel.geometry.values)
            ctr_hood = gpd.GeoSeries([union], crs=hoods.crs).to_crs(6933).centroid.to_crs(4326).iloc[0]
        cap = caps[(caps["adm_p_lvl"].astype(str) == "1") & caps["adm1_name"].astype("string").str.contains(c["pattern"], case=False, regex=True, na=False)]
        for _, r in cap.iterrows():
            print(f"  syr_admincapitals, admin level 1: {r['name']!r} at lon {r.geometry.x:.5f} lat {r.geometry.y:.5f}")
        if ctr_hood is not None:
            print(f"  centroid of the neighbourhoods: lon {ctr_hood.x:.5f} lat {ctr_hood.y:.5f}")
        else:
            print("  (no neighbourhood polygons for this city in syr_neighborhoods)")

        if c["mode"] == "extent":
            g = read(find_gdb(a.root, c["token"]), c["layer"])
            px, py = g.geometry.x.to_numpy(), g.geometry.y.to_numpy()
            b = sel.total_bounds
            w_, s_, e_, n_ = min(px.min(), b[0]), min(py.min(), b[1]), max(px.max(), b[2]), max(py.max(), b[3])
            lon, lat = (w_ + e_) / 2, (s_ + n_) / 2
            width = geod.inv(w_, lat, e_, lat)[2]
            height = geod.inv(lon, s_, lon, n_)[2]
            side = max(width, height) + 2 * a.margin_km * 1e3
            print(f"  city extent (all {len(g):,} UNOSAT points and the neighbourhoods): W {w_:.4f} S {s_:.4f} E {e_:.4f} N {n_:.4f}"
                  f" = {width / 1e3:.1f} km x {height / 1e3:.1f} km")
            print(f"  square side = the longer side + 2 x {a.margin_km} km = {side / 1e3:.2f} km; centred on the middle of the extent")
        else:
            if len(cap) != 1:
                sys.exit(f"expected one admin-level-1 capital point for {c['name']}, found {len(cap)}")
            lon, lat = cap.geometry.iloc[0].x, cap.geometry.iloc[0].y
            side = math.sqrt(area0)
            print(f"  centred on the capital point; square side {side / 1e3:.2f} km (Damascus area)")
            if ctr_hood is not None:
                print(f"  the capital point is {geod.inv(lon, lat, ctr_hood.x, ctr_hood.y)[2] / 1e3:.2f} km from the neighbourhood centroid")

        w = geod.fwd(lon, lat, 270, side / 2)[0]
        e = geod.fwd(lon, lat, 90, side / 2)[0]
        s = geod.fwd(lon, lat, 180, side / 2)[1]
        n = geod.fwd(lon, lat, 0, side / 2)[1]
        area = abs(geod.polygon_area_perimeter([w, e, e, w], [s, s, n, n])[0])
        print(f"  box W {w:.4f}  S {s:.4f}  E {e:.4f}  N {n:.4f}   area {area / 1e6:,.1f} km2 ({area / area0:.2f} x Damascus)   z12 tiles: {z12_tiles(w, s, e, n)}")

        box = shapely.box(w, s, e, n)
        if c["mode"] == "extent":
            print(f"  UNOSAT points inside the box: {int(shapely.contains_xy(box, px, py).sum()):,} of {len(g):,}")
        lab_dir = Path(a.out_base) / c["labels"]
        for fn in ("unosat_labels.geojson", "unosat_labels_train.geojson", "unosat_labels_test.geojson"):
            f = lab_dir / fn
            if not f.exists():
                print(f"  ({f} not found: run preprocess_city_unosat.py first)")
                continue
            lg = gpd.read_file(f)
            inside = int(shapely.contains_xy(box, lg.geometry.x.to_numpy(), lg.geometry.y.to_numpy()).sum())
            print(f"  {fn}: {inside:,} of {len(lg):,} labels inside the box")

        out = Path(a.out_base) / c["out"]
        out.mkdir(parents=True, exist_ok=True)
        save_aoi(out / "unosat_aoi.geojson", c["id"], c["name"] + " (study box)", c["date"], box)
        print(f"  wrote {out / 'unosat_aoi.geojson'}")
        print(f"  orbit survey: python3 src/syria/orbit_survey.py --city {c['id']} --bbox {w:.4f} {s:.4f} {e:.4f} {n:.4f} --out-dir {c['survey']}")
    print("\nWrote only the two box polygons.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
