#!/usr/bin/env python3
"""
Preprocess the Aleppo (UNOSAT 1118), Raqqa (UNOSAT 1192) and Deir ez-Zor (UNOSAT 1190, not used) labels into the transfer-city schema, the same schema and rules as
preprocess_damascus_unosat.py. Read-only on the raw data. Run from the repository root:

  python3 src/syria/preprocess_city_unosat.py 2>&1 | tee preprocess_city_unosat.log

One label set per city, one assessment date each (the final epoch), as for DAM and DAM2:
  * class 1 (Destroyed) and 2 (Severe) in the final epoch, with the final image date (other dates are dropped);
  * points already Destroyed/Severe in an earlier epoch are dropped. This is the Damascus rule applied to the label dates:
    DAM left out AOI 2 because its points were dated inside the baseline year, and a point that was already damaged
    before the baseline ends cannot be new damage in a later window.
  * the labels are then split in space: neither city has designated AOIs, so the labels are cut by longitude into a train
    strip and a test strip. --train-share is the Damascus share (AOI 7: 3,724 of 16,776 labels = 22.2%), --train-side the side
    that trains (east, as MOS_RETRAINED_EAST_ONLY).

Files, under test_sites/processed/{alp_city,raq_city,dez_city}/:
  unosat_labels.geojson          all kept labels
  unosat_labels_train.geojson    train strip (same unosat_id as in unosat_labels)
  unosat_labels_test.geojson     test strip  (same unosat_id)
  unosat_aoi.geojson             convex hull of all kept labels (the area the label tiles are exported for)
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
from preprocess_damascus_unosat import hull_union, save_aoi, schema  # noqa: E402
from preview_damascus_labels import epochs, find_gdb, read, to_date  # noqa: E402

KEEP = [1, 2]  # 1 Destroyed, 2 Severe
CITIES = {
    "ALP": dict(id="ALP_CITY", name="Aleppo", token="_1118_", layer="Damage_Sites_Aleppo_SDA", date="2016-09-18", out="alp_city"),
    "DEZ": dict(id="DEZ_CITY", name="Deir ez-Zor", token="_1190_", layer="Damage_Sites_Deir_ez_Zor", date="2017-11-09", out="dez_city"),
    "RAQ": dict(id="RAQ_CITY", name="Raqqa", token="_1192_", layer="Damage_Sites_Raqqa_CDA_Ex_wroads", date="2017-10-21", out="raq_city"),
}


def run(code, c, a):
    import shapely

    g = read(find_gdb(a.root, c["token"]), c["layer"])
    cls, dat = epochs(g.columns)
    final = max(cls)
    x, y = g.geometry.x.to_numpy(), g.geometry.y.to_numpy()
    print(f"\n=== {code} {c['name']}: {c['layer']} ({len(g):,} points), final epoch {final}: {cls[final]!r}/{dat[final]!r} ===")
    fc = pd.to_numeric(g[cls[final]], errors="coerce")
    fd = to_date(g[dat[final]])
    sev = fc.isin(KEEP).to_numpy()
    right_date = (fd == pd.Timestamp(c["date"])).to_numpy()
    earlier = np.zeros(len(g), dtype=bool)
    for k in sorted(cls):
        if k < final:
            earlier |= pd.to_numeric(g[cls[k]], errors="coerce").isin(KEEP).to_numpy()
    print(f"  class 1 or 2 in the final epoch: {int(sev.sum()):,}")
    odd = sev & ~right_date
    if odd.any():
        print(f"  dropped for another image date than {c['date']}: {int(odd.sum()):,}")
    print(f"  dropped, already Destroyed/Severe in an earlier epoch: {int((sev & right_date & earlier).sum()):,}")
    keep = sev & right_date & ~earlier
    idx = np.flatnonzero(keep)
    geoms = [shapely.force_2d(g.geometry.iloc[i]) for i in idx]
    lab = schema(c["id"], idx, fc.to_numpy()[idx], c["date"], geoms)
    print(f"  kept: {len(lab):,}; classes {lab.damage.value_counts().sort_index().to_dict()}")

    lon = x[idx]
    if a.train_side == "east":
        cut = float(np.quantile(lon, 1.0 - a.train_share))
        train = lon >= cut
    else:
        cut = float(np.quantile(lon, a.train_share))
        train = lon <= cut
    n_tr, n_te = int(train.sum()), int((~train).sum())
    print(f"  split by longitude at {cut:.5f}: train = {a.train_side} of the cut")
    print(f"  train {n_tr:,} / test {n_te:,}  ({100 * n_tr / (n_tr + n_te):.1f}% / {100 * n_te / (n_tr + n_te):.1f}%; Damascus 22.2% / 77.8%)")
    hood = [k for k in g.columns if re.match(r"^(Neigh|Neighborhood)$", k, re.I)]
    if hood:
        h = g[hood[0]].astype("string").fillna("(null)").to_numpy()[idx]
        print("  train strip, largest neighbourhoods: " + str(pd.Series(h[train]).value_counts().head(6).to_dict()))
        print("  test strip, largest neighbourhoods:  " + str(pd.Series(h[~train]).value_counts().head(6).to_dict()))

    out = Path(a.out_base) / c["out"]
    out.mkdir(parents=True, exist_ok=True)
    lab.to_file(out / "unosat_labels.geojson", driver="GeoJSON")
    lab[train].to_file(out / "unosat_labels_train.geojson", driver="GeoJSON")
    lab[~train].to_file(out / "unosat_labels_test.geojson", driver="GeoJSON")
    save_aoi(out / "unosat_aoi.geojson", c["id"], c["name"], c["date"], hull_union([list(lab.geometry)]))
    print(f"  wrote {out}/: unosat_labels.geojson ({len(lab):,}), unosat_labels_train.geojson ({n_tr:,}), unosat_labels_test.geojson ({n_te:,}), unosat_aoi.geojson")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    ap.add_argument("--root", default="src/syria/data/raw")
    ap.add_argument("--cities", nargs="+", default=["ALP", "RAQ"], choices=sorted(CITIES))
    ap.add_argument("--train-share", type=float, default=0.222, help="share of the labels used for training (Damascus: 3,724 of 16,776)")
    ap.add_argument("--train-side", choices=["east", "west"], default="east")
    ap.add_argument("--out-base", default="test_sites/processed")
    a = ap.parse_args(argv)
    try:
        import geopandas  # noqa: F401
    except ImportError as e:
        sys.exit(f"needs geopandas: {e}")
    for code in a.cities:
        run(code, CITIES[code], a)
    print("\nRead-only on the raw data.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
