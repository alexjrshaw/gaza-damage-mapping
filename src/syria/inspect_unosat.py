#!/usr/bin/env python3
"""
Read-only look at the raw UNOSAT data (shapefiles, geodatabases, GeoPackages). Nothing is written or changed.

  python3 src/syria/inspect_unosat.py --list                    # just the layers: file, layer, feature count (fast)
  python3 src/syria/inspect_unosat.py --only 1201               # full report for layers whose path contains '1201'
  python3 src/syria/inspect_unosat.py 2>&1 | tee inspect_unosat.log   # full report for everything under the root

For each layer with point-style damage fields it prints: fields; the damage class counts and the image dates of every
epoch (DmgCls / DmgCls_2 / ... with SensDt / SensDt_2 / ..., or the geodatabase names Main_Damage_Site_Class / SensorDate);
the other small categorical columns; neighbourhood and settlement names (flagging Jobar, Irbin, Kafr Batna, Douma, ...);
the extent and how many points lie in the Damascus box; and, for every point, when it was FIRST recorded Destroyed or
Severe compared with the end of the baseline year. Finally it compares the layers that overlap in the Damascus box
(same points saved twice? same buildings in two products?).

The date of a point's first Destroyed/Severe record is an upper bound for when the damage happened: the damage could be
older, back to the previous analysis, or before the first analysis.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CLASS_RE = re.compile(r"^(DmgCls|Main_Damage_Site_Class|Main_Damag|DaSitCl)(?:_?(\d+))?$", re.I)
DATE_RE = re.compile(r"^(SensDt|SensorDate|SensDate)(?:_?(\d+))?$", re.I)
SITE_RE = re.compile(r"^site_?id$", re.I)
NAME_COLS = re.compile(r"neighbou?rhood|settlement|city|name", re.I)
KEYWORDS = ["jobar", "jober", "irbin", "arbin", "erbin", "kafr", "batna", "douma", "duma", "harasta", "zamalka", "ein tarma", "ain tarma",
            "hajar", "hajjar", "yarmouk", "nashabiyah", "nashabyiah", "mleiha", "jisreen", "saqba", "hammuriyah"]
SEVERE_RE = re.compile(r"destroy|severe", re.I)
SKIP_DIRS = {"_zips"}
pd.set_option("display.width", 220)
pd.set_option("display.max_rows", 200)


def counts(series, sort_index=False):
    """value_counts as a plain dict of ints, missing values shown as (null)."""
    vc = series.value_counts(dropna=False)
    if sort_index:
        vc = vc.sort_index()
    return {("(null)" if pd.isna(k) else (k.date() if isinstance(k, pd.Timestamp) else k)): int(v) for k, v in vc.items()}


def hdr(t, ch="="):
    print(f"\n{ch * 3} {t} {ch * 3}")


def discover(root):
    items = []
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).parts
        if any(x in SKIP_DIRS for x in rel):
            continue
        if any(part.lower().endswith(".gdb") for part in rel[:-1]):
            continue  # inside a geodatabase folder
        if p.is_dir() and p.suffix.lower() == ".gdb":
            items.append(p)
        elif p.is_file() and p.suffix.lower() in (".shp", ".gpkg", ".geojson"):
            items.append(p)
    return items


def list_layers(path):
    """[(layer name, geometry type)] with pyogrio if installed, otherwise fiona."""
    try:
        import pyogrio
    except ImportError:
        import fiona
        out = []
        for n in fiona.listlayers(str(path)):
            with fiona.open(str(path), layer=None if path.suffix.lower() == ".shp" else n) as src:
                out.append((str(n), src.schema.get("geometry")))
        return out
    return [(str(n), g) for n, g in pyogrio.list_layers(path)]


def feature_count(path, layer):
    try:
        import pyogrio
        return pyogrio.read_info(path, layer=None if path.suffix.lower() == ".shp" else layer)["features"]
    except ImportError:
        import fiona
        with fiona.open(str(path), layer=None if path.suffix.lower() == ".shp" else layer) as src:
            return len(src)


def read_layer(path, layer):
    import geopandas as gpd
    if path.suffix.lower() == ".shp":
        return gpd.read_file(path)
    return gpd.read_file(path, layer=layer)


def epoch_fields(cols):
    cls, dat = {}, {}
    for c in cols:
        m = CLASS_RE.match(c)
        if m:
            cls[int(m.group(2) or 1)] = c
        m = DATE_RE.match(c)
        if m:
            dat[int(m.group(2) or 1)] = c
    return cls, dat


def to_date(s):
    """Parse to timezone-naive datetime64[ns] (geodatabase dates can be timezone-aware, shapefile dates are text)."""
    d = pd.to_datetime(s, errors="coerce", utc=True)
    return d.dt.tz_localize(None).astype("datetime64[ns]")


def first_severe_table(df, cls, dat):
    """For every row: date of the first epoch whose class is Destroyed/Severe, and the date of the epoch before it."""
    ks = sorted(set(cls) & set(dat))
    first_date = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    prev_date = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    first_k = pd.Series(0, index=df.index)
    last_seen = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    for k in ks:
        c = df[cls[k]].astype("string")
        d = to_date(df[dat[k]])
        sev = c.str.contains(SEVERE_RE, na=False)
        new = sev & first_date.isna()
        first_date = first_date.where(~new, d)
        prev_date = prev_date.where(~new, last_seen)
        first_k = first_k.where(~new, k)
        seen = c.notna() | d.notna()
        last_seen = last_seen.where(~seen, d)
    return pd.DataFrame({"first_severe": first_date, "prev_epoch": prev_date, "k": first_k})


def analyse(label, gdf, box, baseline_end):
    out = {}
    print(f"features: {len(gdf):,}   geometry: {counts(gdf.geom_type)}   CRS: {gdf.crs.to_string() if gdf.crs else 'none'}")
    if len(gdf) == 0:
        return out
    gdf = gdf.copy()
    if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(4326)
    empty = int(gdf.geometry.isna().sum() + gdf.geometry.is_empty.sum())
    if empty:
        print(f"  null or empty geometries: {empty:,}")
    cols = [c for c in gdf.columns if c != "geometry"]
    print("fields: " + ", ".join(f"{c} ({gdf[c].dtype})" for c in cols))
    cls, dat = epoch_fields(cols)
    if len(gdf) and not gdf.geometry.isna().all():
        b = gdf.total_bounds
        print(f"extent (lon/lat): W {b[0]:.4f}  S {b[1]:.4f}  E {b[2]:.4f}  N {b[3]:.4f}")
        pts = gdf.geometry.representative_point()
        inbox = (pts.x >= box[0]) & (pts.x <= box[2]) & (pts.y >= box[1]) & (pts.y <= box[3])
        print(f"inside the Damascus box {box}: {int(inbox.sum()):,} of {len(gdf):,}")
        out["n_in_box"] = int(inbox.sum())
        out["coords"] = set(zip(np.round(pts.x[inbox], 5), np.round(pts.y[inbox], 5)))
        out["coords4"] = set(zip(np.round(pts.x[inbox], 4), np.round(pts.y[inbox], 4)))
    site = [c for c in cols if SITE_RE.match(c)]
    if site:
        s = gdf[site[0]]
        print(f"{site[0]}: {s.nunique():,} distinct of {len(s):,} rows" + ("   <-- duplicates" if s.nunique() < len(s) else ""))
        out["sites"] = set(s[inbox].dropna().astype(str)) if "n_in_box" in out else set()
    if cls:
        for k in sorted(cls):
            print(f"\n  epoch {k}: class field {cls[k]!r}" + (f", date field {dat[k]!r}" if k in dat else ", NO date field found"))
            print("    class counts: " + str(counts(gdf[cls[k]])))
            if k in dat:
                d = to_date(gdf[dat[k]])
                bad = int(d.isna().sum() - gdf[dat[k]].isna().sum())
                print(f"    dates: min {d.min()}  max {d.max()}   null {int(d.isna().sum()):,}" + (f"   unparseable {bad:,}" if bad > 0 else ""))
                vc = counts(d.dt.date.dropna(), sort_index=True)
                print(f"    distinct dates: {len(vc)}   " + (str(vc) if len(vc) <= 14 else "per year: " + str(counts(d.dt.year.dropna().astype(int), sort_index=True))))
                if len(vc) <= 12:
                    ct = pd.crosstab(gdf[cls[k]].fillna("(null)"), d.dt.date.astype("string").fillna("(no date)"))
                    print("    class by date:\n" + "\n".join("      " + ln for ln in ct.to_string().splitlines()))
        ks = sorted(set(cls) & set(dat))
        if ks:
            t = first_severe_table(gdf, cls, dat)
            sev = t.first_severe.notna()
            n = int(sev.sum())
            print(f"\n  first recorded Destroyed/Severe: {n:,} points have at least one (baseline year ends {baseline_end.date()})")
            if n:
                print("    by year of that record: " + str(counts(t.first_severe[sev].dt.year, sort_index=True)))
                before = sev & (t.first_severe <= baseline_end)
                after_certain = sev & (t.first_severe > baseline_end) & t.prev_epoch.notna() & (t.prev_epoch > baseline_end)
                unsure = sev & (t.first_severe > baseline_end) & ~after_certain
                print(f"    already Destroyed/Severe in a record dated on or before the baseline end: {int(before.sum()):,} ({100 * before.sum() / n:.1f}%)")
                print(f"    first seen after it, but the previous analysis was before it or there was none (could be older): {int(unsure.sum()):,} ({100 * unsure.sum() / n:.1f}%)")
                print(f"    first seen after it, with an earlier analysis also after it (damage came later): {int(after_certain.sum()):,} ({100 * after_certain.sum() / n:.1f}%)")
                out["first_severe_n"] = n
    skip = set(cls.values()) | set(dat.values()) | set(site)
    for c in cols:
        if c in skip:
            continue
        if gdf[c].dtype.kind in "iuf":
            nu = gdf[c].nunique(dropna=True)
            if 0 < nu <= 12 and not re.search(r"objectid|^fid$|shape_|_id$|^id$", c, re.I):
                print(f"\n  {c}: {counts(gdf[c], sort_index=True)}")
            continue
        if gdf[c].dtype.kind not in "OUS" and str(gdf[c].dtype) not in ("string", "object", "str"):
            continue
        nu = gdf[c].nunique(dropna=True)
        if NAME_COLS.search(c) and nu > 30:
            vc = gdf[c].value_counts().head(40)
            print(f"\n  {c}: {nu:,} distinct; top 40: {counts(gdf[c].dropna()) and {k: int(v) for k, v in vc.items()}}")
        elif 0 < nu <= 30:
            print(f"\n  {c}: {counts(gdf[c])}")
        elif nu > 30 and not NAME_COLS.search(c):
            print(f"\n  {c}: {nu:,} distinct values (not listed)")
        if NAME_COLS.search(c):
            low = gdf[c].astype("string").str.lower()
            hits = {k: int(low.str.contains(k, na=False, regex=False).sum()) for k in KEYWORDS}
            hits = {k: v for k, v in hits.items() if v}
            if hits:
                print(f"    place names found in {c}: {hits}")
    return out


def compare(results):
    inbox = [(k, v) for k, v in results.items() if v.get("n_in_box", 0) >= 50]
    if len(inbox) < 2:
        print("\n(fewer than two layers with 50 or more points in the Damascus box: nothing to compare)")
        return
    hdr("Layers overlapping in the Damascus box: shared points")
    print("(points are rounded to 5 decimals, about 1 m, and to 4 decimals, about 11 m; SiteID is the id column when both have one)")
    rows = []
    for i in range(len(inbox)):
        for j in range(i + 1, len(inbox)):
            (ka, a), (kb, b) = inbox[i], inbox[j]
            r = dict(layer_a=ka, n_a=a["n_in_box"], layer_b=kb, n_b=b["n_in_box"],
                     same_pt_1m=len(a["coords"] & b["coords"]), same_pt_11m=len(a["coords4"] & b["coords4"]))
            if a.get("sites") and b.get("sites"):
                r["same_siteid"] = len(a["sites"] & b["sites"])
            rows.append(r)
    print(pd.DataFrame(rows).to_string(index=False))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    ap.add_argument("--root", default="src/syria/data/raw", help="folder holding the unpacked UNOSAT data")
    ap.add_argument("--only", default="", help="only layers whose path contains this text")
    ap.add_argument("--list", action="store_true", help="list layers and feature counts only")
    ap.add_argument("--box", nargs=4, type=float, default=[36.15, 33.30, 36.60, 33.70], metavar=("W", "S", "E", "N"),
                    help="Damascus box used only for counting (default 36.15 33.30 36.60 33.70)")
    ap.add_argument("--baseline-end", default="2015-10-05")
    a = ap.parse_args(argv)
    root = Path(a.root)
    if not root.is_dir():
        sys.exit(f"{root} not found (use --root)")
    try:
        import geopandas  # noqa: F401
    except ImportError as e:
        sys.exit(f"needs geopandas: {e}")
    try:
        import pyogrio  # noqa: F401
    except ImportError:
        try:
            import fiona  # noqa: F401
        except ImportError:
            sys.exit("needs pyogrio or fiona to read the files (neither is installed)")
    baseline_end = pd.Timestamp(a.baseline_end)
    items = discover(root)
    others = sorted(p.relative_to(root) for p in root.rglob("*") if p.is_file() and p.suffix.lower() in (".xlsx", ".xls", ".mxd", ".pdf", ".txt", ".csv", ".md", ".docx"))
    hdr(f"{root}: {len(items)} spatial datasets")
    if others:
        print("non-spatial files: " + ", ".join(str(o) for o in others[:40]) + (" ..." if len(others) > 40 else ""))
    todo = []
    for p in items:
        try:
            layers = list_layers(p)
        except Exception as e:
            print(f"\n{p.relative_to(root)}: cannot list layers ({type(e).__name__}: {e})")
            continue
        for name, geom in layers:
            lab = f"{p.relative_to(root)}::{name}"
            if a.only and a.only not in lab:
                continue
            todo.append((p, name, lab, geom))
    if a.list:
        for p, name, lab, geom in todo:
            try:
                n = feature_count(p, name)
            except Exception as e:
                n = f"? ({type(e).__name__})"
            print(f"{lab:100s} {str(geom):14s} {n}")
        return 0
    results = {}
    for p, name, lab, geom in todo:
        hdr(lab, "-")
        try:
            gdf = read_layer(p, name)
        except Exception as e:
            print(f"cannot read: {type(e).__name__}: {e}")
            continue
        results[lab] = analyse(lab, gdf, a.box, baseline_end)
    compare(results)
    print("\nRead-only: nothing was written or changed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
