#!/usr/bin/env python3
"""
Read-only: which layers and fields does the Syrian administrative boundaries geodatabase have, and which features are Aleppo and
Deir ez-Zor? Prints every layer with its fields, then, for each city, the features whose text fields match its name (all layers).
Nothing is written or changed.

  python3 src/syria/inspect_admin_city.py 2>&1 | tee inspect_admin_city.log
"""
import argparse
import re
import sys

import pandas as pd

PATTERNS = {
    "Aleppo": r"aleppo|halab|حلب",
    "Deir ez-Zor": r"deir.?ez.?zo|dayr.?az.?zawr|deir.?ezzo|دير الزور",
}
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_colwidth", 40)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    ap.add_argument("--gdb", default="src/syria/data/raw/syr_admin_boundaries.gdb/syr_admin_boundaries.gdb")
    ap.add_argument("--max-rows", type=int, default=8)
    a = ap.parse_args(argv)
    import geopandas as gpd
    import pyogrio
    import shapely

    layers = [r[0] for r in pyogrio.list_layers(a.gdb)]
    data = {}
    print(f"=== {a.gdb}: {len(layers)} layers ===")
    for lyr in layers:
        g = gpd.read_file(a.gdb, layer=lyr)
        data[lyr] = g
        gt = sorted({t for t in g.geometry.geom_type.dropna().unique()}) if "geometry" in g else []
        print(f"\n{lyr}: {len(g):,} features, geometry {gt}")
        print("  fields: " + ", ".join(c for c in g.columns if c != "geometry"))

    for city, pat in PATTERNS.items():
        print(f"\n\n##### {city} (pattern {pat!r}) #####")
        for lyr, g in data.items():
            txt = [c for c in g.columns if c != "geometry" and g[c].dtype == object]
            if not txt or len(g) == 0:
                continue
            m = pd.Series(False, index=g.index)
            for c in txt:
                m |= g[c].astype("string").str.contains(pat, case=False, regex=True, na=False)
            if not m.any():
                continue
            sub = g[m]
            keep = [c for c in sub.columns if c != "geometry" and re.search(r"name|pcode|adm|neigh|type|class", c, re.I)][:8]
            print(f"\n{lyr}: {len(sub):,} matching feature(s)")
            print(sub[keep].head(a.max_rows).to_string())
            if len(sub) and sub.geometry.notna().any():
                s = sub.geometry
                if s.geom_type.isin(["Polygon", "MultiPolygon"]).all():
                    area = s.to_crs(6933).area.sum() / 1e6
                    c = shapely.union_all(s.geometry.values).centroid
                    b = s.total_bounds
                    print(f"  polygons: total area {area:,.1f} km2; centroid of the union lon {c.x:.4f} lat {c.y:.4f}; bounds W {b[0]:.4f} S {b[1]:.4f} E {b[2]:.4f} N {b[3]:.4f}")
                elif len(sub) <= a.max_rows:
                    print("  points: " + str([(round(p.x, 4), round(p.y, 4)) for p in s if p is not None and p.geom_type == 'Point']))
    print("\nRead-only: nothing was written or changed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
