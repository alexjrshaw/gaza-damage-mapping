#!/usr/bin/env python3
"""
Preprocess the Damascus UNOSAT labels into the transfer-city schema (same as preprocess_transfer_unosat.py).

Two label sets, each with ONE assessment date, as the transfer cities have:

  DAM   UNOSAT 1132/1133 (layer Damage_Sites_Damascus_CDA), image date 2016-04-02, damage classes 1 and 2 only, inside
        AOIs 1, 7 and 9 of the 'Damascus' AOI layer. Points outside those AOIs are dropped (this includes AOI 2 and the
        points outside every AOI). Points with another image date are dropped (28 points of AOI 9 carry 2016-06-27;
        the schema holds one assessment date per entry).
  DAM2  UNOSAT 1201 (layer Damage_Sites_Damascus_2017_Ex_Update), epoch 2 (image date 2017-12-03), classes 1 and 2 only.
        All 1201 points lie in AOI 1.

Output schema (as B.24): unosat_id ({city}_{row index}_1), site_id, aoi (the city id), damage, ep (1), date, geometry,
date_first, date_first_severe, date_first_destroyed, damage_max. Files, under test_sites/processed/:

  dam/unosat_labels.geojson                 AOIs 1, 7, 9     (features for training and testing are extracted for these)
  dam/unosat_labels_train_aoi7.geojson      AOI 7             (training points; same unosat_id as in unosat_labels)
  dam/unosat_labels_test_aoi1_9.geojson     AOIs 1 and 9      (Test A points; same unosat_id)
  dam/unosat_aoi.geojson                    union of the convex hulls of the points of each AOI (one hull per AOI, not one
                                            hull over all three, which would cover the city between them)
  dam2/unosat_labels.geojson                1201 epoch 2, class 1 and 2 (Test B)
  dam2/unosat_aoi.geojson                   convex hull of those points

Read-only on the raw data. Run from the repository root:

  python3 src/syria/preprocess_damascus_unosat.py 2>&1 | tee preprocess_damascus_unosat.log
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from preview_damascus_labels import epochs, find_gdb, keys, read, to_date  # noqa: E402

KEEP = [1, 2]  # 1 Destroyed, 2 Severe


def schema(city_id, idx, damage, date, geoms):
    """The transfer-city label table (B.24), indexed by unosat_id."""
    import geopandas as gpd

    recs = []
    for i, dmg, g in zip(idx, damage, geoms):
        dmg = int(dmg)
        recs.append({"unosat_id": f"{city_id}_{i}_1", "site_id": int(i), "aoi": city_id, "damage": dmg, "ep": 1, "date": date,
                     "geometry": g, "date_first": date, "date_first_severe": date,
                     "date_first_destroyed": date if dmg == 1 else None, "damage_max": dmg})
    return gpd.GeoDataFrame(recs, geometry="geometry", crs="EPSG:4326").set_index("unosat_id")


def hull_union(geoms_by_aoi):
    import shapely

    return shapely.union_all([shapely.convex_hull(shapely.multipoints([(p.x, p.y) for p in g])) for g in geoms_by_aoi if len(g)])


def save_aoi(path, city_id, name, date, geom):
    import geopandas as gpd

    gpd.GeoDataFrame([{"aoi": city_id, "city": name, "country": "Syria", "assessment_date": date, "conflict_start": "2016-02-05", "geometry": geom}],
                     geometry="geometry", crs="EPSG:4326").to_file(path, driver="GeoJSON")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    ap.add_argument("--root", default="src/syria/data/raw")
    ap.add_argument("--cda-gdb")
    ap.add_argument("--u-gdb")
    ap.add_argument("--aoi-layer", default="Damascus")
    ap.add_argument("--aoi-field", default="AOI")
    ap.add_argument("--cda-layer", default="Damage_Sites_Damascus_CDA")
    ap.add_argument("--u-layer", default="Damage_Sites_Damascus_2017_Ex_Update")
    ap.add_argument("--train-aoi", default="7")
    ap.add_argument("--test-aois", nargs="+", default=["1", "9"])
    ap.add_argument("--cda-date", default="2016-04-02")
    ap.add_argument("--u-date", default="2017-12-03")
    ap.add_argument("--out-base", default="test_sites/processed")
    a = ap.parse_args(argv)
    import geopandas as gpd  # noqa: F401
    import shapely

    cda_gdb = Path(a.cda_gdb) if a.cda_gdb else find_gdb(a.root, "_1132_")
    u_gdb = Path(a.u_gdb) if a.u_gdb else find_gdb(a.root, "_1201_")
    out = Path(a.out_base)

    # ---------------------------------------------------------------- AOIs
    aoi = read(cda_gdb, a.aoi_layer)
    if a.aoi_field not in aoi.columns:
        sys.exit(f"the AOI layer has no field {a.aoi_field!r}; fields: {[c for c in aoi.columns if c != 'geometry']}")
    polys = {str(int(float(v))): shapely.force_2d(g) for v, g in zip(aoi[a.aoi_field], aoi.geometry)}
    use = [a.train_aoi] + list(a.test_aois)
    miss = [k for k in use if k not in polys]
    if miss:
        sys.exit(f"AOI(s) {miss} not in the layer; AOIs present: {sorted(polys)}")
    print(f"AOIs used: train {a.train_aoi}, test {a.test_aois} (of {sorted(polys)}); the others are dropped")

    # ---------------------------------------------------------------- DAM (1132)
    cda = read(cda_gdb, a.cda_layer)
    ccls, cdat = epochs(cda.columns)
    if 1 not in ccls or 1 not in cdat:
        sys.exit(f"cannot find class/date fields in {a.cda_layer}; fields: {list(cda.columns)}")
    x, y = cda.geometry.x.to_numpy(), cda.geometry.y.to_numpy()
    cls = pd.to_numeric(cda[ccls[1]], errors="coerce").to_numpy()
    dt = to_date(cda[cdat[1]])
    aoi_of = np.full(len(cda), "", dtype=object)
    for k in use:
        aoi_of[shapely.contains_xy(polys[k], x, y)] = k
    print(f"\n=== DAM: {a.cda_layer} ({len(cda):,} points) ===")
    print(f"inside AOIs {use}: {int((aoi_of != '').sum()):,}; dropped (AOI 2, other AOIs or outside every AOI): {int((aoi_of == '').sum()):,}")
    in_aoi = aoi_of != ""
    sev = np.isin(cls, KEEP)
    print(f"  of those, class 1 or 2: {int((in_aoi & sev).sum()):,}")
    right_date = (dt == pd.Timestamp(a.cda_date)).to_numpy()
    odd = in_aoi & sev & ~right_date
    if odd.any():
        print(f"  dropped for another image date: {int(odd.sum()):,} class 1-2 points; dates "
              f"{ {str(d.date()): int(v) for d, v in dt[odd].value_counts().items()} }; by AOI {pd.Series(aoi_of[odd]).value_counts().to_dict()}")
    keep = in_aoi & sev & right_date
    idx = np.flatnonzero(keep)
    geoms = [shapely.force_2d(cda.geometry.iloc[i]) for i in idx]
    dam = schema("DAM", idx, cls[idx], a.cda_date, geoms)
    dam_aoi = aoi_of[idx]
    print(f"  kept: {len(dam):,}; classes {dam.damage.value_counts().sort_index().to_dict()}")
    for k in use:
        m = dam_aoi == k
        print(f"    AOI {k}: {int(m.sum()):,} (destroyed {int((dam.damage.to_numpy()[m] == 1).sum()):,}, severe {int((dam.damage.to_numpy()[m] == 2).sum()):,})")
    kx, ky = np.round(x[idx] * 1e5).astype("int64"), np.round(y[idx] * 1e5).astype("int64")
    dup = int(pd.Series(list(zip(kx, ky))).duplicated().sum())
    print(f"  kept points sharing a location (5 decimals) with an earlier kept point: {dup:,} (not removed)")

    d_out = out / "dam"
    d_out.mkdir(parents=True, exist_ok=True)
    dam.to_file(d_out / "unosat_labels.geojson", driver="GeoJSON")
    dam[dam_aoi == a.train_aoi].to_file(d_out / f"unosat_labels_train_aoi{a.train_aoi}.geojson", driver="GeoJSON")
    test_mask = np.isin(dam_aoi, a.test_aois)
    test_name = "unosat_labels_test_aoi" + "_".join(a.test_aois) + ".geojson"
    dam[test_mask].to_file(d_out / test_name, driver="GeoJSON")
    hulls = [dam.geometry[dam_aoi == k] for k in use]
    save_aoi(d_out / "unosat_aoi.geojson", "DAM", "Damascus", a.cda_date, hull_union([[g for g in h] for h in hulls]))
    n_train, n_test = int((dam_aoi == a.train_aoi).sum()), int(test_mask.sum())
    print(f"  wrote {d_out}/: unosat_labels.geojson ({len(dam):,}), train AOI {a.train_aoi} ({n_train:,}), test AOIs {a.test_aois} ({n_test:,}), unosat_aoi.geojson")
    print(f"  train/test share: {100 * n_train / (n_train + n_test):.1f}% / {100 * n_test / (n_train + n_test):.1f}% (Gaza: 46.4% / 53.6%)")

    # ---------------------------------------------------------------- DAM2 (1201)
    u = read(u_gdb, a.u_layer)
    ucls, udat = epochs(u.columns)
    if 2 not in ucls or 2 not in udat:
        sys.exit(f"cannot find epoch-2 class/date fields in {a.u_layer}; fields: {list(u.columns)}")
    ux, uy = u.geometry.x.to_numpy(), u.geometry.y.to_numpy()
    ucl2 = pd.to_numeric(u[ucls[2]], errors="coerce").to_numpy()
    ud2 = to_date(u[udat[2]])
    print(f"\n=== DAM2: {a.u_layer} ({len(u):,} points), epoch 2 fields {ucls[2]!r}/{udat[2]!r} ===")
    u_aoi = np.full(len(u), "", dtype=object)
    for k in polys:
        u_aoi[shapely.contains_xy(polys[k], ux, uy)] = k
    print(f"  points by AOI: {pd.Series(u_aoi).replace('', 'outside every AOI').value_counts().to_dict()}")
    usev = np.isin(ucl2, KEEP)
    udate_ok = (ud2 == pd.Timestamp(a.u_date)).to_numpy()
    print(f"  class 1 or 2: {int(usev.sum()):,}; with image date {a.u_date}: {int((usev & udate_ok).sum()):,}")
    ukeep = usev & udate_ok
    uidx = np.flatnonzero(ukeep)
    dam2 = schema("DAM2", uidx, ucl2[uidx], a.u_date, [shapely.force_2d(u.geometry.iloc[i]) for i in uidx])
    print(f"  kept: {len(dam2):,}; classes {dam2.damage.value_counts().sort_index().to_dict()}; in AOI 1: {int((u_aoi[uidx] == '1').sum()):,}")
    d2 = out / "dam2"
    d2.mkdir(parents=True, exist_ok=True)
    dam2.to_file(d2 / "unosat_labels.geojson", driver="GeoJSON")
    save_aoi(d2 / "unosat_aoi.geojson", "DAM2", "Damascus (1201)", a.u_date, hull_union([list(dam2.geometry)]))
    print(f"  wrote {d2}/: unosat_labels.geojson, unosat_aoi.geojson")
    print("\nRead-only on the raw data.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
