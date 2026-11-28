#!/usr/bin/env python3
"""
Read-only preview of the Aleppo (UNOSAT 1118) and Deir ez-Zor (UNOSAT 1190) labels, before the box, windows and
train/test split are fixed. Nothing is written or changed. Same reading helpers as preview_damascus_labels.py.

  python3 src/syria/preview_unosat_city_labels.py 2>&1 | tee preview_unosat_city_labels.log

For each city it prints, for classes 1 (Destroyed) and 2 (Severe) in the final epoch:
  * how many were already Destroyed/Severe in each earlier epoch, and how many were not in any earlier epoch ("new");
  * where they are: a 4 x 4 grid of counts over the label extent, and counts by neighbourhood (if the layer has the field);
  * how many label points fall inside the proposed study box and how many z12 tiles the box covers.
"""
import argparse
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from preview_damascus_labels import epochs, find_gdb, read, to_date  # noqa: E402

KEEP = [1, 2]  # 1 Destroyed, 2 Severe
pd.set_option("display.width", 200)

CITIES = {
    "ALP": dict(name="Aleppo", token="_1118_", layer="Damage_Sites_Aleppo_SDA", box=(37.02, 36.12, 37.36, 36.30)),
    "DEZ": dict(name="Deir ez-Zor", token="_1190_", layer="Damage_Sites_Deir_ez_Zor", box=(40.00, 35.25, 40.27, 35.41)),
}


def hdr(t):
    print(f"\n=== {t} ===")


def z12_tiles(w, s, e, n):
    def tx(lon):
        return int(math.floor((lon + 180.0) / 360.0 * 4096))

    def ty(lat):
        r = math.radians(lat)
        return int(math.floor((1.0 - math.asinh(math.tan(r)) / math.pi) / 2.0 * 4096))

    return (tx(e) - tx(w) + 1) * (ty(s) - ty(n) + 1)


def grid(x, y, ext, nb=4):
    w, s, e, n = ext
    H, xe, ye = np.histogram2d(x, y, bins=nb, range=[[w, e], [s, n]])
    cols = [f"{xe[i]:.3f}-{xe[i + 1]:.3f}E" for i in range(nb)]
    rows = [f"{ye[i]:.3f}-{ye[i + 1]:.3f}N" for i in range(nb)][::-1]
    return pd.DataFrame(H.T[::-1].astype(int), index=rows, columns=cols)


def preview(code, c, root):
    g = read(find_gdb(root, c["token"]), c["layer"])
    cls, dat = epochs(g.columns)
    final = max(cls)
    C = {k: pd.to_numeric(g[cls[k]], errors="coerce") for k in cls}
    D = {k: to_date(g[dat[k]]) for k in dat if k in cls}
    x, y = g.geometry.x.to_numpy(), g.geometry.y.to_numpy()

    hdr(f"{code} {c['name']}: {c['layer']} ({len(g):,} points), final epoch {final}")
    ds = C[final].isin(KEEP)
    fdates = sorted({str(d.date()) for d in D[final][ds].dropna()})
    print(f"final-epoch Destroyed + Severe: {int(ds.sum()):,}   image date(s) of those points: {fdates}")
    earlier = pd.Series(False, index=g.index)
    for k in sorted(cls):
        if k >= final:
            continue
        was = C[k].isin(KEEP)
        earlier |= was
        d = D[k].dropna()
        lab = str(d.min().date()) if len(d) else "no date"
        print(f"  already Destroyed/Severe at epoch {k} ({lab}): {int((ds & was).sum()):,}")
    new = ds & ~earlier
    print(f"  Destroyed/Severe in an earlier epoch (any): {int((ds & earlier).sum()):,}")
    print(f"  NEW (not Destroyed/Severe in any earlier epoch): {int(new.sum()):,}")

    ext = (x[ds.to_numpy()].min(), y[ds.to_numpy()].min(), x[ds.to_numpy()].max(), y[ds.to_numpy()].max())
    print(f"\nextent of the final-epoch Destroyed/Severe points: W {ext[0]:.4f}  S {ext[1]:.4f}  E {ext[2]:.4f}  N {ext[3]:.4f}")
    print("\nall final-epoch Destroyed/Severe, 4 x 4 grid (rows north to south):")
    print(grid(x[ds.to_numpy()], y[ds.to_numpy()], ext).to_string())
    print("\nNEW Destroyed/Severe, same grid:")
    print(grid(x[new.to_numpy()], y[new.to_numpy()], ext).to_string())

    hood = [k for k in g.columns if re.match(r"^(Neigh|Neighborhood)$", k, re.I)]
    if hood:
        t = pd.DataFrame({"hood": g[hood[0]].astype("string").fillna("(null)"), "final D/S": ds, "new D/S": new}).groupby("hood").sum().astype(int)
        t = t[t["final D/S"] > 0].sort_values("new D/S", ascending=False)
        print(f"\nby {hood[0]} (final D/S, new D/S):")
        print(t.head(25).to_string())
    else:
        print("\n(no neighbourhood field in this layer)")

    w, s, e, n = c["box"]
    inb = (x >= w) & (x <= e) & (y >= s) & (y <= n)
    print(f"\nproposed study box W {w} S {s} E {e} N {n}: {z12_tiles(w, s, e, n)} z12 tiles")
    print(f"  label points inside: {int(inb.sum()):,} of {len(g):,};  final D/S inside: {int((ds & inb).sum()):,} of {int(ds.sum()):,};"
          f"  new D/S inside: {int((new & inb).sum()):,} of {int(new.sum()):,}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    ap.add_argument("--root", default="src/syria/data/raw")
    ap.add_argument("--cities", nargs="+", default=["ALP", "DEZ"], choices=sorted(CITIES))
    a = ap.parse_args(argv)
    try:
        import geopandas  # noqa: F401
    except ImportError as e:
        sys.exit(f"needs geopandas: {e}")
    for code in a.cities:
        preview(code, CITIES[code], a.root)
    print("\nRead-only: nothing was written or changed.")


if __name__ == "__main__":
    main()
