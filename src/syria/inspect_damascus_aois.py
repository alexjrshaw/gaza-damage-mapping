#!/usr/bin/env python3
"""
Read-only: the four UNOSAT AOI boxes of the Damascus 1132/1133 geodatabase, and how the labels fall into them.

  python3 src/syria/inspect_damascus_aois.py 2>&1 | tee inspect_damascus_aois.log
  python3 src/syria/inspect_damascus_aois.py --boundary PATH/admin.gdb --boundary-layer syr_admin1 --where FIELD=Damascus \
      --neigh-layer syr_neighborhoods --region-aois 1 7 9 --separate-aoi 2 2>&1 | tee inspect_damascus_aois.log

It answers, with counts (nothing in the raw data is changed; the only file ever written is the one you name
with --write-study-area):
  1. What the 'Damascus' layer holds: one row per AOI with its attributes, bounds, area, and which AOIs overlap.
  2. For every AOI: the 1132 points in it by class and by image date (does any AOI have labels dated inside the
     baseline year or before the first 2-month window that could show them?).
  3. Where the 1201 points (2016 and 2017 epochs) lie: per AOI, outside all AOIs, their extent, and how many are
     Severe/Destroyed in 2017 but were not in 2016 (the only documented post-April-2016 damage).
  4. Rule 1 labels (latest record per building, then classes 1 and 2) per AOI, and the train/test share you would
     get for each choice of training AOI, against Gaza's 46.4% / 53.6%.
  5. The no-analysis polygons: how much of each AOI they cover.
  6. With --boundary (and --boundary-layer syr_admin1 --where FIELD=Damascus): the governorate, its neighbourhoods
     (--neigh-layer), and, with --region-aois 1 7 9 --separate-aoi 2, the two study boxes: box 1 round the
     governorate and AOIs 1, 7, 9, box 2 round AOI 2, each with its --bbox values, z14 tile count and planning cost.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from preview_damascus_labels import SEVERE, STATUS_RE, counts, day, epochs, find_gdb, keys, read, to_date  # noqa: E402

BASELINE_END = pd.Timestamp("2015-10-05")
FIRST_SEEN_FROM = pd.Timestamp("2016-02-05")  # end of t2: labels dated on or before this cannot be separated from the pre windows
GAZA_TRAIN_SHARE = 46.4
# planning cost per z14 tile, EECU-s: first window 59; each further window 19-22 (derived from 247-284 for 11 windows)
COST_FIRST, COST_EXTRA = 59.0, (19.0, 22.0)
N_WINDOWS = 14
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)


def hdr(t):
    print(f"\n=== {t} ===")


def geod_area_km2(geom):
    import shapely
    from pyproj import Geod

    if geom is None or geom.is_empty:
        return 0.0
    g = Geod(ellps="WGS84")
    return sum(abs(g.geometry_area_perimeter(p)[0]) for p in shapely.get_parts(geom)) / 1e6


def flat2d(geom):
    import shapely

    return shapely.force_2d(geom)


def aoi_names(aoi, field=None):
    """Labels 'AOI <value>' (numeric id) or the text value, from --aoi-field or the best-looking field."""
    cols = [c for c in aoi.columns if c != "geometry"]
    if field:
        if field not in aoi.columns:
            sys.exit(f"the AOI layer has no field {field!r}. Fields: {cols}")
        col = field
    else:
        usable = [c for c in cols if aoi[c].astype(str).str.strip().nunique() == len(aoi)]
        skip = re.compile(r"^(objectid|fid|oid|shape_|globalid)", re.I)
        tiers = [r"^(aoi|aoi_?(id|no|num|number|name)|area_?(id|no|name)|name|site)$", r"aoi|name", r"(^|_)(id|no|num)$"]
        col = None
        for pat in tiers:
            hit = [c for c in usable if re.search(pat, c, re.I) and not skip.match(c)]
            if hit:
                col = hit[0]
                break
    if col is None:
        return [f"AOI{i + 1}" for i in range(len(aoi))], None
    out = []
    for v in aoi[col]:
        t = str(v).strip()
        out.append(f"AOI {int(float(t))}" if re.fullmatch(r"-?\d+(\.0+)?", t) else t)
    return out, col


def membership(x, y, polys):
    import shapely

    return np.column_stack([shapely.contains_xy(p, x, y) for p in polys]) if len(polys) else np.zeros((len(x), 0), bool)


def point_table(title, x, y, polys, names, extra=None):
    mem = membership(x, y, polys)
    inside_any = mem.any(axis=1)
    print(f"{title}: {len(x):,} points; inside no AOI: {int((~inside_any).sum()):,}; inside more than one AOI: {int((mem.sum(axis=1) > 1).sum()):,}")
    return mem


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    ap.add_argument("--root", default="src/syria/data/raw")
    ap.add_argument("--cda-gdb")
    ap.add_argument("--u-gdb")
    ap.add_argument("--aoi-layer", default="Damascus")
    ap.add_argument("--aoi-field", help="field of the AOI layer holding the AOI number or name (default: guessed)")
    ap.add_argument("--cda-layer", default="Damage_Sites_Damascus_CDA")
    ap.add_argument("--u-layer", default="Damage_Sites_Damascus_2017_Ex_Update")
    ap.add_argument("--noanalysis-layer", default="No_Analysis_Areas_Damascus")
    ap.add_argument("--dp", type=int, default=5)
    ap.add_argument("--boundary", help="administrative boundary file or geodatabase")
    ap.add_argument("--boundary-layer", help="its layer holding the governorates (e.g. syr_admin1)")
    ap.add_argument("--where", nargs="+", metavar="FIELD=VALUE", help="pick the Damascus governorate in that layer")
    ap.add_argument("--neigh-layer", help="its neighbourhoods layer (e.g. syr_neighborhoods)")
    ap.add_argument("--region-aois", nargs="+", metavar="AOI", help="AOIs that go into study box 1 with the governorate (e.g. 1 7 9)")
    ap.add_argument("--separate-aoi", nargs="+", metavar="AOI", help="AOIs that get their own study box 2 (e.g. 2)")
    ap.add_argument("--tiles-csv", default="data/syria/footprints/tiles_z14.csv")
    ap.add_argument("--min-buildings", type=int, default=10)
    ap.add_argument("--write-study-area", metavar="PATH", help="write the two study boxes here (GeoPackage)")
    a = ap.parse_args(argv)
    try:
        import geopandas as gpd  # noqa: F401
        import shapely
    except ImportError as e:
        sys.exit(f"needs geopandas: {e}")

    cda_gdb = Path(a.cda_gdb) if a.cda_gdb else find_gdb(a.root, "_1132_")
    u_gdb = Path(a.u_gdb) if a.u_gdb else find_gdb(a.root, "_1201_")

    # ------------------------------------------------------------------ 1. the AOI layer
    hdr(f"1. The '{a.aoi_layer}' layer of {cda_gdb.parent.name[:40]}...")
    aoi = read(cda_gdb, a.aoi_layer)
    names, namecol = aoi_names(aoi, a.aoi_field)
    if len(set(names)) != len(names):
        names = [f"{n} #{i + 1}" for i, n in enumerate(names)]
    polys = [flat2d(g) for g in aoi.geometry]
    print(f"{len(aoi)} features; name taken from field {namecol!r}; fields: {[c for c in aoi.columns if c != 'geometry']}")
    rows = []
    for i, (n, g) in enumerate(zip(names, polys)):
        w, s_, e, nn = g.bounds
        rows.append({"aoi": n, "area_km2": round(geod_area_km2(g), 1), "W": round(w, 3), "S": round(s_, 3), "E": round(e, 3), "N": round(nn, 3),
                     "centre_lon": round((w + e) / 2, 3), "centre_lat": round((s_ + nn) / 2, 3)})
    print(pd.DataFrame(rows).to_string(index=False))
    other = [c for c in aoi.columns if c not in ("geometry",)]
    print("\nAll attributes:")
    print(aoi[other].to_string(index=False))
    ov = []
    for i in range(len(polys)):
        for j in range(i + 1, len(polys)):
            inter = polys[i].intersection(polys[j])
            if not inter.is_empty and geod_area_km2(inter) > 0.01:
                ov.append(f"{names[i]} x {names[j]}: {geod_area_km2(inter):.2f} km2")
    print("\nOverlaps between AOIs: " + ("; ".join(ov) if ov else "none"))

    # ------------------------------------------------------------------ 2. 1132 points per AOI
    hdr("2. 1132 points per AOI (all classes)")
    cda = read(cda_gdb, a.cda_layer)
    ccls, cdat = epochs(cda.columns)
    if 1 not in ccls or 1 not in cdat:
        sys.exit(f"cannot find class/date fields in {a.cda_layer}; fields: {list(cda.columns)}")
    cx, cy = cda.geometry.x.to_numpy(), cda.geometry.y.to_numpy()
    cmem = point_table(f"{a.cda_layer}", cx, cy, polys, names)
    cc = pd.to_numeric(cda[ccls[1]], errors="coerce")
    cd = to_date(cda[cdat[1]])
    rows = []
    for k, n in enumerate(names):
        sel = cmem[:, k]
        rows.append({"aoi": n, "points": int(sel.sum()), "destroyed_1": int((cc[sel] == 1).sum()), "severe_2": int((cc[sel] == 2).sum()),
                     "moderate_3": int((cc[sel] == 3).sum()), "other": int((~cc[sel].isin([1, 2, 3])).sum()),
                     "dates": str({day(d): int(v) for d, v in cd[sel].value_counts().sort_index().items()}),
                     "class12_dated_in_baseline": int(((cc[sel].isin(SEVERE)) & (cd[sel] <= BASELINE_END)).sum()),
                     "class12_dated_by_end_t2": int(((cc[sel].isin(SEVERE)) & (cd[sel] <= FIRST_SEEN_FROM)).sum())})
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"(baseline ends {BASELINE_END.date()}; t2 ends {FIRST_SEEN_FROM.date()}. A class 1-2 label dated inside the baseline cannot be told from the baseline;"
          f" one dated by the end of t2 would sit in the pre windows.)")
    outside = ~cmem.any(axis=1)
    if outside.any():
        print(f"1132 points outside every AOI: {int(outside.sum()):,}; classes {counts(cc[outside])}; dates {dict((day(d), int(v)) for d, v in cd[outside].value_counts().sort_index().items())}")

    # ------------------------------------------------------------------ 3. 1201
    hdr("3. 1201 points (two epochs)")
    u = read(u_gdb, a.u_layer)
    ucls, udat = epochs(u.columns)
    if not {1, 2} <= set(ucls) or not {1, 2} <= set(udat):
        sys.exit(f"cannot find two epochs in {a.u_layer}; fields: {list(u.columns)}")
    ux, uy = u.geometry.x.to_numpy(), u.geometry.y.to_numpy()
    umem = point_table(a.u_layer, ux, uy, polys, names)
    hull = flat2d(shapely.convex_hull(shapely.multipoints(np.column_stack([ux, uy]))))
    print(f"extent: W {ux.min():.3f} S {uy.min():.3f} E {ux.max():.3f} N {uy.max():.3f}; convex hull {geod_area_km2(hull):.1f} km2")
    u2 = pd.to_numeric(u[ucls[2]], errors="coerce")
    print(f"epoch dates: 1 {dict((day(d), int(v)) for d, v in to_date(u[udat[1]]).value_counts().sort_index().items())}; "
          f"2 {dict((day(d), int(v)) for d, v in to_date(u[udat[2]]).value_counts().sort_index().items())}")
    rows = []
    for k, n in enumerate(names):
        sel = umem[:, k]
        inter = hull.intersection(polys[k])
        rows.append({"aoi": n, "1201_points": int(sel.sum()), "epoch2_class1or2": int(u2[sel].isin(SEVERE).sum()),
                     "hull_inside_aoi_km2": round(geod_area_km2(inter), 1), "share_of_aoi": round(geod_area_km2(inter) / max(geod_area_km2(polys[k]), 1e-9), 3)})
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"1201 points outside every AOI: {int((~umem.any(axis=1)).sum()):,}")

    # ------------------------------------------------------------------ 4. merged labels (Rule 1)
    hdr("4. Rule 1 labels (latest record per building, then classes 1 and 2), merged 1132 + 1201 by location")
    stc = [c for c in u.columns if STATUS_RE.match(c)]  # noqa: F841 (kept for symmetry with the preview)
    c = pd.DataFrame({"c1": cc.to_numpy(), "d1": cd.to_numpy()})
    c["kx"], c["ky"] = keys(cda, a.dp)
    c = c.drop_duplicates(["kx", "ky"])
    uu = pd.DataFrame({"c1u": pd.to_numeric(u[ucls[1]], errors="coerce").to_numpy(), "d1u": to_date(u[udat[1]]).to_numpy(),
                       "c2": u2.to_numpy(), "d2": to_date(u[udat[2]]).to_numpy()})
    uu["kx"], uu["ky"] = keys(u, a.dp)
    uu = uu.drop_duplicates(["kx", "ky"])
    m = c.merge(uu, on=["kx", "ky"], how="outer")
    m["e1c"] = m["c1"].where(m["c1"].notna(), m["c1u"])
    m["e1d"] = pd.to_datetime(m["d1"].where(m["d1"].notna(), m["d1u"]))
    has2 = m["c2"].notna() | m["d2"].notna()
    m["last_c"] = np.where(has2, m["c2"], m["e1c"])
    m["last_d"] = pd.to_datetime(np.where(has2, m["d2"], m["e1d"]))
    m["in1201"] = has2
    m["lon"], m["lat"] = m.kx / 10**a.dp, m.ky / 10**a.dp
    L = m[pd.Series(m["last_c"]).isin(SEVERE).to_numpy()].copy()
    post = m[m["c2"].isin(SEVERE) & ~m["e1c"].isin(SEVERE)].copy()
    print(f"locations {len(m):,}; Rule 1 labels {len(L):,} (classes {counts(L['last_c'].astype(int))}); post-April-2016 set {len(post):,}")
    lmem = membership(L.lon.to_numpy(), L.lat.to_numpy(), polys)
    pmem = membership(post.lon.to_numpy(), post.lat.to_numpy(), polys)
    rows = []
    for k, n in enumerate(names):
        sel = lmem[:, k]
        Lk = L[sel]
        rows.append({"aoi": n, "labels": int(sel.sum()), "destroyed": int((Lk.last_c == 1).sum()), "severe": int((Lk.last_c == 2).sum()),
                     "in_1201": int(Lk.in1201.sum()), "dated_2017": int((Lk.last_d >= pd.Timestamp("2017-01-01")).sum()),
                     "post_apr2016_set": int(pmem[:, k].sum()),
                     "date_le_baseline_end": int((Lk.last_d <= BASELINE_END).sum())})
    tab = pd.DataFrame(rows)
    tot = int(tab.labels.sum())
    print(tab.to_string(index=False))
    print(f"labels inside no AOI: {int((~lmem.any(axis=1)).sum()):,}")
    print("\nIf this AOI is the training AOI (the rest test):")
    rows = []
    for _, r in tab.iterrows():
        rows.append({"train_aoi": r.aoi, "train_labels": int(r.labels), "train_%": round(100 * r.labels / max(tot, 1), 1),
                     "test_labels": int(tot - r.labels), "test_%": round(100 * (tot - r.labels) / max(tot, 1), 1)})
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"(Gaza trained on 2 of 5 governorates: {GAZA_TRAIN_SHARE}% train / {100 - GAZA_TRAIN_SHARE}% test; labels here, not points.)")

    # ------------------------------------------------------------------ 5. no-analysis areas
    hdr("5. No-analysis polygons")
    try:
        na = read(cda_gdb, a.noanalysis_layer)
        nag = shapely.union_all(shapely.make_valid(np.asarray([flat2d(g) for g in na.geometry])))
        print(f"{len(na)} polygons, {geod_area_km2(nag):.1f} km2 in total")
        rows = [{"aoi": n, "no_analysis_km2": round(geod_area_km2(nag.intersection(polys[k])), 1),
                 "share_of_aoi": round(geod_area_km2(nag.intersection(polys[k])) / max(geod_area_km2(polys[k]), 1e-9), 3)} for k, n in enumerate(names)]
        print(pd.DataFrame(rows).to_string(index=False))
    except Exception as exc:  # layer missing or unreadable
        print(f"not read: {exc}")

    # ------------------------------------------------------------------ 6. study area
    if a.boundary:
        hdr("6. Damascus governorate, neighbourhoods and the study boxes")
        import math

        from damascus_s1_survey import load_region, load_tiles

        region = load_region(a.boundary, a.where, a.boundary_layer)
        rb = region.bounds
        print(f"governorate: {geod_area_km2(region):,.0f} km2; bounds W {rb[0]:.3f} S {rb[1]:.3f} E {rb[2]:.3f} N {rb[3]:.3f}")
        if a.neigh_layer:
            nb = read(a.boundary, a.neigh_layer)
            rp = shapely.point_on_surface(np.asarray([flat2d(g) for g in nb.geometry], dtype=object))
            inside = shapely.contains_xy(region, shapely.get_x(rp), shapely.get_y(rp))
            print(f"neighbourhood layer {a.neigh_layer}: {len(nb)} features, {int(inside.sum())} with a representative point inside the governorate")
            print(f"  fields: {[c for c in nb.columns if c != 'geometry']}")
            print(nb[inside].drop(columns="geometry").head(6).to_string(index=False))
        rows = [{"aoi": n, "share_inside_governorate": round(geod_area_km2(region.intersection(polys[k])) / max(geod_area_km2(polys[k]), 1e-9), 3),
                 "labels": int(lmem[:, k].sum())} for k, n in enumerate(names)]
        print("\n" + pd.DataFrame(rows).to_string(index=False))

        def pick(wanted):
            idx = []
            for w_ in wanted:
                lab = f"AOI {int(w_)}" if re.fullmatch(r"\d+", str(w_)) else str(w_)
                if lab not in names:
                    sys.exit(f"no AOI labelled {lab!r}; labels are {names}")
                idx.append(names.index(lab))
            return idx

        def outward(b):
            return (math.floor(b[0] * 100) / 100, math.floor(b[1] * 100) / 100, math.ceil(b[2] * 100) / 100, math.ceil(b[3] * 100) / 100)

        boxes = []
        if a.region_aois:
            ids = pick(a.region_aois)
            geom = shapely.union_all([region] + [polys[k] for k in ids])
            boxes.append((f"box1 governorate + {', '.join(names[k] for k in ids)}", outward(geom.bounds)))
        if a.separate_aoi:
            ids2 = pick(a.separate_aoi)
            geom2 = shapely.union_all([polys[k] for k in ids2])
            boxes.append((f"box2 {', '.join(names[k] for k in ids2)}", outward(geom2.bounds)))
        if boxes:
            lo = COST_FIRST + (N_WINDOWS - 1) * COST_EXTRA[0]
            hi = COST_FIRST + (N_WINDOWS - 1) * COST_EXTRA[1]
            have_tiles = Path(a.tiles_csv).exists()
            rows = []
            for label, b in boxes:
                bx = shapely.box(*b)
                row = {"box": label, "--bbox W S E N": " ".join(f"{v:.2f}" for v in b), "area_km2": round(geod_area_km2(bx))}
                if have_tiles:
                    n14 = len(load_tiles(a.tiles_csv, a.min_buildings, b, 14, None))
                    n13 = len(load_tiles(a.tiles_csv, a.min_buildings, b, 13, None))
                    row.update({"z14_tiles": n14, "z13_tasks": n13, "EECU_h_low": round(n14 * lo / 3600), "EECU_h_high": round(n14 * hi / 3600)})
                rows.append(row)
            print("\nStudy boxes (corners rounded outward to 0.01 degrees; a z14 tile belongs to a box when its centre is inside, as in ee_production plan --bbox):")
            print(pd.DataFrame(rows).to_string(index=False))
            if have_tiles:
                print(f"Planning cost for {N_WINDOWS} windows: first window {COST_FIRST:.0f} EECU-s, each further {COST_EXTRA[0]:.0f}-{COST_EXTRA[1]:.0f}; "
                      f"derived, not measured for Damascus. Contributor tier: 1,000 EECU-h per month. Feature rasters for training and evaluation are extra and not costed.")
            else:
                print(f"{a.tiles_csv} not found: tile counts and costs skipped.")
            if len(boxes) == 2:
                b1, b2 = boxes[0][1], boxes[1][1]
                if not (b1[2] < b2[0] or b2[2] < b1[0] or b1[3] < b2[1] or b2[3] < b1[1]):
                    print("NOTE: the two boxes overlap.")
            for k, n in enumerate(names):
                where_in = [lab for lab, b in boxes if shapely.box(*b).contains(polys[k])]
                print(f"  {n}: inside {', '.join(where_in) if where_in else 'neither box'}")
            if a.write_study_area:
                import geopandas as gpd

                out = Path(a.write_study_area)
                out.parent.mkdir(parents=True, exist_ok=True)
                gpd.GeoDataFrame({"name": [b[0] for b in boxes]}, geometry=[shapely.box(*b[1]) for b in boxes], crs=4326).to_file(out, driver="GPKG")
                print(f"Wrote {out}")
        elif a.write_study_area:
            print("--write-study-area needs --region-aois and/or --separate-aoi")
    elif a.region_aois or a.separate_aoi or a.write_study_area:
        print("\n--region-aois, --separate-aoi and --write-study-area need --boundary")
    print("\nRead-only: nothing in the raw data was written or changed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
