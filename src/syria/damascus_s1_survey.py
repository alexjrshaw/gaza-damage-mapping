#!/usr/bin/env python3
"""
Damascus: is there enough Sentinel-1A coverage for the baseline and for the 2-month windows?

It answers three questions, using image footprints only (a metadata query, no Earth Engine
compute), for the z13 tiles that hold the z14 tiles with >= 10 buildings inside the box:

  A. When does Sentinel-1A (IW, VV+VH) first cover the box, and how densely, month by month,
     for each relative orbit?
  B. Which is the EARLIEST one-year baseline that has enough images? A year counts for a tile
     when some orbit has >= 10 images that cover >= 95% of the tile (the Gaza rule used by
     orbit_survey.py). Candidate years start on the first full-coverage image and then every
     12 days (one repeat cycle).
  C. For the baseline you name (default 6 Oct 2014 - 5 Oct 2015), how many images does each valid
     orbit have in the baseline and in each Damascus 2-month window t1..t14?

Same image filter as the pipeline (src/data/sentinel1/collection.py: S1A, IW, VV+VH) and the
same tile rule as ee_production.py (a z14 tile belongs to the box when its centre is inside).
An image counts when its own footprint covers >= 95% of the tile, as in orbit_survey.py; two
frames of the same orbit on the same date count once.

Study area: the box (default), or an administrative boundary with --boundary FILE [--where FIELD=VALUE],
exactly as ee_production.py and orbit_survey.py take it (tiles whose centre is in the box, if one is given,
AND that touch the boundary). --points FILE [--points-layer L] reports how many UNOSAT label points fall
inside the boundary and inside the surveyed tiles; --dry-run stops after that, before any Earth Engine call.

Run from the repository root (needs Earth Engine, like orbit_survey.py):

  python3 src/syria/damascus_s1_survey.py
  python3 src/syria/damascus_s1_survey.py --boundary PATH/damascus.shp --dry-run --points PATH/x.gdb --points-layer LAYER
  python3 src/syria/damascus_s1_survey.py --boundary PATH/damascus.shp [--where adm1_name=Damascus]

Writes data/syria/damascus_s1_survey/ (damascus_s1_survey_boundary/ with --boundary): survey.txt (everything printed), acquisitions.csv,
monthly_by_orbit.csv, baseline_candidates.csv, windows_by_orbit.csv, windows_summary.csv.
"""
import argparse
import math
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

DAMASCUS_BBOX = (36.15, 33.30, 36.60, 33.70)  # west, south, east, north
BASELINE = ("2014-10-06", "2015-10-05")
# The Damascus window grid (end dates inclusive). t3 holds the 2 Apr 2016 imagery, t13 the 3 Dec 2017 imagery.
WINDOWS = [
    ("t1", "2015-10-06", "2015-12-05"),
    ("t2", "2015-12-06", "2016-02-05"),
    ("t3", "2016-02-06", "2016-04-05"),
    ("t4", "2016-04-06", "2016-06-05"),
    ("t5", "2016-06-06", "2016-08-05"),
    ("t6", "2016-08-06", "2016-10-05"),
    ("t7", "2016-10-06", "2016-12-05"),
    ("t8", "2016-12-06", "2017-02-05"),
    ("t9", "2017-02-06", "2017-04-05"),
    ("t10", "2017-04-06", "2017-06-05"),
    ("t11", "2017-06-06", "2017-08-05"),
    ("t12", "2017-08-06", "2017-10-05"),
    ("t13", "2017-10-06", "2017-12-05"),
    ("t14", "2025-10-06", "2025-12-05"),
]
FULL_COVER = 0.95  # share of the tile one image footprint must cover
MIN_WINDOW_IMAGES = 2  # as orbit_survey.py: fewer images than this per orbit is too thin for the features
BOX_SHARE = 0.95  # an orbit is "box-wide" when it is valid on at least this share of the tiles
# Query ranges for footprints (inclusive). The gap 2018-2025 is not needed.
FETCH_RANGES = [("2014-03-01", "2017-12-31"), ("2025-09-01", "2025-12-31")]


def quadkey_bounds(qk):
    z, x, y = len(qk), 0, 0
    for i, ch in enumerate(qk):
        bit = z - 1 - i
        d = int(ch)
        x |= (d & 1) << bit
        y |= ((d >> 1) & 1) << bit
    n = 2**z
    lat = lambda yy: math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * yy / n))))
    return x / n * 360 - 180, lat(y + 1), (x + 1) / n * 360 - 180, lat(y)


def month_chunks(start, end):
    """Split [start, end] (inclusive ISO dates) into (a, b) pieces of <= 31 days, b exclusive."""
    a, b = date.fromisoformat(start), date.fromisoformat(end)
    out = []
    while a <= b:
        z = min(a + timedelta(days=30), b)
        out.append((a.isoformat(), (z + timedelta(days=1)).isoformat()))
        a = z + timedelta(days=1)
    return out


def fetch_acquisitions(ee, region, a, b):
    """[{date, orbit, pass, geom}] for every S1A IW VV+VH image in [a, b) touching the region."""
    from src.data.sentinel1.collection import get_s1_collection

    col = get_s1_collection(region, a, b)
    fc = col.map(
        lambda im: ee.Feature(
            im.geometry(),
            {
                "orbit": im.get("relativeOrbitNumber_start"),
                "pass": im.get("orbitProperties_pass"),
                "t": im.get("system:time_start"),
            },
        )
    )
    for attempt in range(3):
        try:
            feats = fc.getInfo()["features"]
            break
        except Exception as exc:  # transient Earth Engine errors
            if attempt == 2:
                raise
            print(f"    retry after error: {exc}")
            time.sleep(5 * (attempt + 1))
    rows = []
    for f in feats:
        p = f["properties"]
        rows.append(
            {
                "date": pd.to_datetime(int(p["t"]), unit="ms").normalize(),
                "orbit": int(p["orbit"]),
                "pass": str(p.get("pass", "")),
                "geom": f["geometry"],
            }
        )
    return rows


def load_region(path, where=None, layer=None):
    """One shapely geometry (EPSG:4326) from a boundary file (a layer of it, if given); same filters as ee_production.load_region."""
    import geopandas as gpd
    import shapely

    gdf = gpd.read_file(path, layer=layer) if layer else gpd.read_file(path)
    for cond in where or []:
        field, _, value = cond.partition("=")
        field = field.strip()
        if field not in gdf.columns:
            sys.exit(f"{path} has no field '{field}'. Fields: {', '.join(c for c in gdf.columns if c != 'geometry')}")
        wanted = {v.strip().lower() for v in value.split(",")}
        hit = gdf[field].astype(str).str.strip().str.lower().isin(wanted)
        if not hit.any():
            vals = sorted(gdf[field].dropna().astype(str).unique())
            sys.exit(f"No feature with {field} = {value}. Values in that field: {', '.join(vals[:40])}{' ...' if len(vals) > 40 else ''}")
        gdf = gdf[hit]
    gdf = gdf[gdf.geometry.notna()]
    if gdf.empty:
        sys.exit(f"No geometry left in {path} after the filters.")
    if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(4326)
    return shapely.union_all(shapely.make_valid(np.asarray(gdf.geometry.values)))


def load_tiles(tiles_csv, min_buildings, bbox, zoom, region=None):
    """z{zoom} tiles holding z14 tiles with enough buildings; a z14 tile belongs to the area when its centre is
    inside the box (if any) AND it touches the boundary (if any), as ee_production.tiles_in_region."""
    import shapely

    df = pd.read_csv(tiles_csv, dtype={"quadkey": str, "parent_z12": str})
    df = df[df.n_buildings >= min_buildings]
    if df.empty:
        return []
    b = np.array([quadkey_bounds(q) for q in df.quadkey], dtype=float).reshape(-1, 4)
    keep = np.ones(len(b), dtype=bool)
    if bbox is not None:
        cx, cy = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
        w, s_, e, n = bbox
        keep &= (w <= cx) & (cx <= e) & (s_ <= cy) & (cy <= n)
    if region is not None and keep.any():
        boxes = shapely.box(b[:, 0], b[:, 1], b[:, 2], b[:, 3])
        shapely.prepare(region)
        keep &= shapely.intersects(region, boxes)
    return sorted(df.quadkey[keep].str[:zoom].unique())


def lonlat_quadkey(lon, lat, z):
    n = 2**z
    x = int((lon + 180) / 360 * n)
    y = int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)
    out = ""
    for i in range(z, 0, -1):
        d, mask = 0, 1 << (i - 1)
        if x & mask:
            d += 1
        if y & mask:
            d += 2
        out += str(d)
    return out


def area_km2(geom):
    """Geodesic area of a (multi)polygon in km2."""
    import shapely
    from pyproj import Geod

    g = Geod(ellps="WGS84")
    return sum(abs(g.geometry_area_perimeter(part)[0]) for part in shapely.get_parts(geom)) / 1e6


def report_points(path, layer, region, tiles, zoom, emit):
    """How many label points lie inside the boundary and inside the surveyed tiles."""
    import geopandas as gpd
    import shapely

    gdf = gpd.read_file(path, layer=layer) if layer else gpd.read_file(path)
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty]
    if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(4326)
    pts = shapely.centroid(np.asarray(gdf.geometry.values))
    x, y = shapely.get_x(pts), shapely.get_y(pts)
    tset = set(tiles)
    in_tiles = np.array([lonlat_quadkey(a, b, zoom) in tset for a, b in zip(x, y)])
    emit(f"\nLabel points in {Path(path).name}{':' + layer if layer else ''}: {len(gdf):,}")
    if region is not None:
        shapely.prepare(region)
        inside = shapely.contains_xy(region, x, y)
        emit(f"  inside the boundary:      {inside.sum():,} ({inside.mean():.1%})")
    emit(f"  inside the surveyed tiles: {in_tiles.sum():,} ({in_tiles.mean():.1%})")
    emit(f"  longitude range {x.min():.3f}..{x.max():.3f}, latitude range {y.min():.3f}..{y.max():.3f}")


def build_hits(acqs, tiles):
    """One row per (tile, orbit, date): the largest share of the tile any single image covers."""
    import shapely
    from shapely.geometry import shape

    polys = np.array([shapely.box(*quadkey_bounds(t)) for t in tiles], dtype=object)
    areas = shapely.area(polys)
    tree = shapely.STRtree(polys)
    rows = []
    for a in acqs:
        poly = shape(a["geom"])
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty:
            continue
        hit = tree.query(poly, predicate="intersects")
        if len(hit) == 0:
            continue
        frac = shapely.area(shapely.intersection(polys[hit], poly)) / areas[hit]
        for i, f in zip(hit, frac):
            if f > 0:
                rows.append((tiles[i], a["orbit"], a["pass"], a["date"], float(f)))
    hits = pd.DataFrame(rows, columns=["tile", "orbit", "pass", "date", "frac"])
    if hits.empty:
        return hits
    return (
        hits.groupby(["tile", "orbit", "date"], as_index=False)
        .agg(frac=("frac", "max"), pass_=("pass", "first"))
        .rename(columns={"pass_": "pass"})
    )


def counts(full, lo, hi):
    """Images per (tile, orbit) with date in [lo, hi] (inclusive)."""
    sub = full[(full.date >= pd.Timestamp(lo)) & (full.date <= pd.Timestamp(hi))]
    return sub.groupby(["tile", "orbit"]).size().rename("n").reset_index()


def baseline_row(full, tiles, lo, hi, min_images):
    c = counts(full, lo, hi)
    ok = c[c.n >= min_images]
    share_tiles = ok.tile.nunique() / len(tiles)
    orbit_share = ok.groupby("orbit").tile.nunique() / len(tiles)
    wide = sorted(orbit_share[orbit_share >= BOX_SHARE].index.tolist())
    med = c[c.orbit.isin(wide)].groupby("orbit").n.median() if wide else pd.Series(dtype=float)
    return {
        "start": lo,
        "end": hi,
        "tiles_with_valid_orbit": round(share_tiles, 3),
        "box_wide_orbits": ",".join(map(str, wide)),
        "median_images_box_wide": ",".join(f"{int(med[o])}" for o in wide),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    p.add_argument("--tiles-csv", default="data/syria/footprints/tiles_z14.csv")
    p.add_argument("--min-buildings", type=int, default=10)
    p.add_argument("--bbox", nargs=4, type=float, metavar=("W", "S", "E", "N"),
                   help="study box (default: the Damascus box, unless --boundary is given)")
    p.add_argument("--boundary", help="administrative boundary file (shapefile, GeoPackage, GeoJSON) as study area")
    p.add_argument("--boundary-layer", help="layer of the boundary file (e.g. syr_admin1 in a geodatabase)")
    p.add_argument("--where", nargs="+", metavar="FIELD=VALUE", help="pick features of the boundary file")
    p.add_argument("--points", help="label points file/geodatabase: report how many fall inside the area")
    p.add_argument("--points-layer", help="layer of --points (for a geodatabase)")
    p.add_argument("--dry-run", action="store_true", help="stop after the tile and point reports (no Earth Engine)")
    p.add_argument("--zoom", type=int, default=13, choices=[12, 13, 14])
    p.add_argument("--baseline", nargs=2, metavar=("START", "END"), default=list(BASELINE))
    p.add_argument("--min-baseline", type=int, default=10, help="images per orbit over a tile in the baseline year (Gaza rule: 10)")
    p.add_argument("--step-days", type=int, default=12, help="spacing of the candidate baseline start dates")
    p.add_argument("--out-dir", default=None)
    args = p.parse_args(argv)

    out_lines = []

    def emit(s=""):
        print(s)
        out_lines.append(s)

    if args.out_dir is None:
        args.out_dir = "data/syria/damascus_s1_survey" + ("_boundary" if args.boundary else "")
    bbox = tuple(args.bbox) if args.bbox else (None if args.boundary else DAMASCUS_BBOX)
    region = load_region(args.boundary, args.where, args.boundary_layer) if args.boundary else None
    tiles = load_tiles(args.tiles_csv, args.min_buildings, bbox, args.zoom, region)
    if not tiles:
        sys.exit("No tile with enough buildings inside that area.")
    if region is not None:
        emit(f"Boundary {args.boundary}{'  where ' + ', '.join(args.where) if args.where else ''}: "
             f"area {area_km2(region):,.0f} km2, bounds W {region.bounds[0]:.3f} S {region.bounds[1]:.3f} "
             f"E {region.bounds[2]:.3f} N {region.bounds[3]:.3f}")
    if bbox is not None:
        emit(f"Box {bbox}")
    emit(f"{len(tiles)} z{args.zoom} tiles hold z14 tiles with >= {args.min_buildings} buildings in the area.")
    if args.points:
        report_points(args.points, args.points_layer, region, tiles, args.zoom, emit)
    if args.dry_run:
        return 0

    import ee

    from src.utils.gee import init_gee

    init_gee()
    if region is not None:
        w, s_, e, n = region.bounds
        if bbox is not None:
            w, s_, e, n = max(w, bbox[0]), max(s_, bbox[1]), min(e, bbox[2]), min(n, bbox[3])
    else:
        w, s_, e, n = bbox
    pad = 0.1  # image footprints are large; a margin keeps every image that touches a tile at the edge
    ee_region = ee.Geometry.Rectangle([w - pad, s_ - pad, e + pad, n + pad], proj="EPSG:4326", geodesic=False)
    acqs = []
    for r0, r1 in FETCH_RANGES:
        for a, b in month_chunks(r0, r1):
            got = fetch_acquisitions(ee, ee_region, a, b)
            print(f"  {a} .. {b}: {len(got)} images")
            acqs += got
    return analyse(acqs, tiles, args, emit, out_lines)


def analyse(acqs, tiles, args, emit, out_lines):
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    N = len(tiles)
    if not acqs:
        emit("No Sentinel-1A IW VV+VH image touches the box in the queried ranges.")
        (out / "survey.txt").write_text("\n".join(out_lines) + "\n")
        return 1
    hits = build_hits(acqs, tiles)
    full = hits[hits.frac >= FULL_COVER].copy()
    acq_df = pd.DataFrame([{k: v for k, v in a.items() if k != "geom"} for a in acqs])
    acq_df.to_csv(out / "acquisitions.csv", index=False)

    # ---------------------------------------------------------------- A. when and how densely
    emit("\n=== A. First coverage and monthly density ===")
    first_any = acq_df.date.min()
    emit(f"First S1A IW VV+VH image touching the box: {first_any.date()}")
    if full.empty:
        emit("No image covers >= 95% of any tile.")
        (out / "survey.txt").write_text("\n".join(out_lines) + "\n")
        return 1
    first_full = full.date.min()
    emit(f"First image covering >= 95% of a tile: {first_full.date()}")
    for o, g in full.groupby("orbit"):
        emit(
            f"  orbit {o:>3} ({g['pass'].iloc[0][:4].lower()}): first full-coverage image {g.date.min().date()}, "
            f"valid-tile share over the whole record {g.tile.nunique() / N:.0%}"
        )
    full["month"] = full.date.dt.to_period("M").astype(str)
    monthly = (full.groupby(["orbit", "month"]).size() / N).rename("mean_images_per_tile").reset_index()
    monthly.to_csv(out / "monthly_by_orbit.csv", index=False)
    pv = monthly.pivot(index="month", columns="orbit", values="mean_images_per_tile").fillna(0.0)
    pv = pv[(pv.index >= "2014-09") & (pv.index <= "2016-03")]
    emit("\nMean images per tile per month (every tile counts, so a value below ~2.5 means partial coverage or gaps):")
    emit(pv.round(1).to_string())

    # ---------------------------------------------------------------- B. earliest valid baseline year
    emit(f"\n=== B. Earliest one-year baseline (>= {args.min_baseline} images per orbit, >= 95% of the tile) ===")
    rows = []
    start = first_full.normalize()
    last_start = pd.Timestamp("2016-03-31")
    cand = []
    while start <= last_start:
        cand.append(start)
        start += pd.Timedelta(days=args.step_days)
    b_lo, b_hi = args.baseline
    for lo in cand:
        hi = lo + pd.Timedelta(days=364)
        rows.append(baseline_row(full, tiles, lo.date().isoformat(), hi.date().isoformat(), args.min_baseline))
    rows.append(baseline_row(full, tiles, b_lo, b_hi, args.min_baseline))
    rows[-1]["start"] = rows[-1]["start"] + " (stated)"
    cdf = pd.DataFrame(rows)
    cdf.to_csv(out / "baseline_candidates.csv", index=False)
    emit(cdf.to_string(index=False))
    passing = [r for r in rows[:-1] if r["tiles_with_valid_orbit"] >= BOX_SHARE]
    if passing:
        emit(
            f"\nEarliest candidate year with a valid orbit on >= {BOX_SHARE:.0%} of the tiles: "
            f"{passing[0]['start']} .. {passing[0]['end']} (box-wide orbits: {passing[0]['box_wide_orbits'] or 'none'})"
        )
    else:
        emit(f"\nNo candidate year starting before {last_start.date()} reaches {BOX_SHARE:.0%} of the tiles.")

    # ---------------------------------------------------------------- C. baseline and windows
    emit(f"\n=== C. Stated baseline {b_lo} .. {b_hi} and the Damascus windows ===")
    base_c = counts(full, b_lo, b_hi)
    base_valid = base_c[base_c.n >= args.min_baseline][["tile", "orbit"]]
    emit(
        f"Tiles with a valid baseline orbit: {base_valid.tile.nunique()} of {N} "
        f"({base_valid.tile.nunique() / N:.0%}); valid orbit-tile pairs: {len(base_valid)}"
    )
    for o, g in base_c.groupby("orbit"):
        emit(
            f"  orbit {o:>3}: baseline images per tile min {g.n.min()}, median {int(g.n.median())}, max {g.n.max()}; "
            f"valid (>= {args.min_baseline}) on {(g.n >= args.min_baseline).sum()} of {N} tiles"
        )
    if base_valid.empty:
        emit("No valid baseline orbit: windows not assessed.")
        (out / "survey.txt").write_text("\n".join(out_lines) + "\n")
        return 1
    srows, orows = [], []
    for name, lo, hi in WINDOWS:
        c = counts(full, lo, hi)
        m = base_valid.merge(c, on=["tile", "orbit"], how="left")
        m["n"] = m.n.fillna(0).astype(int)
        by_tile_ok = m.assign(ok=m.n >= MIN_WINDOW_IMAGES).groupby("tile").ok.all()
        by_tile_any = m.groupby("tile").n.sum() > 0
        srows.append(
            {
                "window": name,
                "start": lo,
                "end": hi,
                "pairs": len(m),
                "share_0": round((m.n == 0).mean(), 3),
                "share_1": round((m.n == 1).mean(), 3),
                "share_ge2": round((m.n >= 2).mean(), 3),
                "median": float(m.n.median()),
                "min": int(m.n.min()),
                "tiles_all_orbits_ok": round(by_tile_ok.mean(), 3),
                "tiles_no_image": round((~by_tile_any).mean(), 3),
            }
        )
        for o, g in m.groupby("orbit"):
            orows.append({"window": name, "orbit": o, "tiles": len(g), "median": float(g.n.median()), "min": int(g.n.min()), "max": int(g.n.max())})
    sdf = pd.DataFrame(srows)
    odf = pd.DataFrame(orows)
    sdf.to_csv(out / "windows_summary.csv", index=False)
    odf.to_csv(out / "windows_by_orbit.csv", index=False)
    emit(
        f"\nImages per (tile, valid orbit) in each window. 'ok' means every valid orbit of the tile has >= {MIN_WINDOW_IMAGES} images:"
    )
    emit(sdf.to_string(index=False))
    emit("\nMedian images per window by orbit (columns are windows):")
    emit(odf.pivot(index="orbit", columns="window", values="median")[[w[0] for w in WINDOWS]].to_string())
    bad = sdf[(sdf.tiles_all_orbits_ok < 1.0) | (sdf.tiles_no_image > 0)]
    if len(bad):
        emit("\nWindows with thin or missing coverage: " + ", ".join(bad.window.tolist()))
    else:
        emit(f"\nEvery window has >= {MIN_WINDOW_IMAGES} images on every valid orbit of every tile.")
    emit(f"\nWrote {out}/ (survey.txt and five CSV files)")
    (out / "survey.txt").write_text("\n".join(out_lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
