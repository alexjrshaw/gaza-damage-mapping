#!/usr/bin/env python3
"""
Read-only preview of the Damascus labels: UNOSAT 1132 (Damascus CDA layer, 2016) merged with 1201 (two epochs) by location.
Nothing is written or changed.

  python3 src/syria/preview_damascus_labels.py 2>&1 | tee preview_damascus_labels.log

It answers, with counts:
  * how closely locations must be rounded for the two products to match (4, 5 and 6 decimals);
  * whether the epoch-1 class in 1201 agrees with the 1132 class for the same building;
  * how classes moved between the two 1201 epochs, and what the status field DamSt_2 means;
  * how many labels Dietrich's rule gives (keep the LATEST record per location, THEN keep classes 1 and 2)
    and how many the Gaza 'first severe' rule gives, with the dates each would carry;
  * which buildings the two rules disagree on;
  * how many buildings have documented damage after the 2016 analysis (not Severe then, Severe in 2017).

Class codes are read as UNOSAT numbers: 1 Destroyed, 2 Severe, 3 Moderate (1 and 2 are the damaged labels used in training).
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CLASS_RE = re.compile(r"^(DmgCls|Main_Damage_Site_Class|Main_Damag|DaSitCl)(?:_?(\d+))?$", re.I)
DATE_RE = re.compile(r"^(SensDt|SensorDate|SensDate)(?:_?(\d+))?$", re.I)
STATUS_RE = re.compile(r"^(DamSt|Damage_Status)_?2$", re.I)
SEVERE = [1, 2]
pd.set_option("display.width", 200)


def hdr(t):
    print(f"\n=== {t} ===")


def find_gdb(root, token):
    hits = sorted(p for p in Path(root).rglob("*.gdb") if p.is_dir() and token in str(p))
    if len(hits) != 1:
        sys.exit(f"expected exactly one .gdb with '{token}' in its path under {root}, found {len(hits)}: {[str(h) for h in hits]}\n"
                 f"(give it with --cda-gdb / --u-gdb)")
    return hits[0]


def read(gdb, layer):
    import geopandas as gpd
    g = gpd.read_file(gdb, layer=layer)
    if g.crs is not None and g.crs.to_epsg() != 4326:
        g = g.to_crs(4326)
    return g


def to_date(s):
    d = pd.to_datetime(s, errors="coerce", utc=True)
    return d.dt.tz_localize(None).astype("datetime64[ns]")


def epochs(cols):
    cls, dat = {}, {}
    for c in cols:
        m = CLASS_RE.match(c)
        if m:
            cls[int(m.group(2) or 1)] = c
        m = DATE_RE.match(c)
        if m:
            dat[int(m.group(2) or 1)] = c
    return cls, dat


def keys(g, dp):
    s = 10 ** dp
    return np.round(g.geometry.x.to_numpy() * s).astype("int64"), np.round(g.geometry.y.to_numpy() * s).astype("int64")


def day(x):
    return "none" if pd.isna(x) else str(pd.Timestamp(x).date())


def counts(series):
    return {("(null)" if pd.isna(k) else k): int(v) for k, v in series.value_counts(dropna=False).sort_index().items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    ap.add_argument("--root", default="src/syria/data/raw")
    ap.add_argument("--cda-gdb", help="the 1132 geodatabase (default: the one with _1132_ in its path)")
    ap.add_argument("--u-gdb", help="the 1201 geodatabase (default: the one with _1201_ in its path)")
    ap.add_argument("--cda-layer", default="Damage_Sites_Damascus_CDA")
    ap.add_argument("--u-layer", default="Damage_Sites_Damascus_2017_Ex_Update")
    ap.add_argument("--box", nargs=4, type=float, default=[36.15, 33.30, 36.60, 33.70], metavar=("W", "S", "E", "N"),
                    help="the 1132 layer also holds Zabadani and Madaya; only points in this box are used (default 36.15 33.30 36.60 33.70)")
    ap.add_argument("--dp", type=int, default=5, help="decimals used to match locations (5 is about 1 m)")
    a = ap.parse_args(argv)
    try:
        import geopandas  # noqa: F401
    except ImportError as e:
        sys.exit(f"needs geopandas: {e}")

    cda_gdb = Path(a.cda_gdb) if a.cda_gdb else find_gdb(a.root, "_1132_")
    u_gdb = Path(a.u_gdb) if a.u_gdb else find_gdb(a.root, "_1201_")
    hdr("Inputs")
    cda = read(cda_gdb, a.cda_layer)
    u = read(u_gdb, a.u_layer)
    print(f"1132 {a.cda_layer}: {len(cda):,} points   1201 {a.u_layer}: {len(u):,} points")
    ccls, cdat = epochs(cda.columns)
    ucls, udat = epochs(u.columns)
    if 1 not in ccls or 1 not in cdat:
        sys.exit(f"cannot find class/date fields in the 1132 layer; fields: {list(cda.columns)}")
    if not {1, 2} <= set(ucls) or not {1, 2} <= set(udat):
        sys.exit(f"cannot find two class/date epochs in the 1201 layer; fields: {list(u.columns)}")
    stc = [c for c in u.columns if STATUS_RE.match(c)]
    x, y = cda.geometry.x, cda.geometry.y
    inbox = (x >= a.box[0]) & (x <= a.box[2]) & (y >= a.box[1]) & (y <= a.box[3])
    print(f"1132 points inside the box {a.box}: {int(inbox.sum()):,} (the other {int((~inbox).sum()):,} are Zabadani, Madaya and similar and are left out)")
    cda = cda[inbox].reset_index(drop=True)
    print(f"1132 fields used: class {ccls[1]!r}, date {cdat[1]!r}   1201 fields: epoch 1 {ucls[1]!r}/{udat[1]!r}, epoch 2 {ucls[2]!r}/{udat[2]!r}, status {stc[0] if stc else None!r}")

    hdr(f"Matching 1201 to 1132 by rounded location")
    rows = []
    for dp in (4, 5, 6):
        kc = set(zip(*keys(cda, dp)))
        ku = list(zip(*keys(u, dp)))
        rows.append(dict(decimals=dp, approx_metres={4: 11, 5: 1.1, 6: 0.1}[dp], u1201_points=len(ku), found_in_1132=sum(k in kc for k in ku),
                         distinct_places_1132=len(kc), distinct_places_1201=len(set(ku))))
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"(using {a.dp} decimals below; if two points of one layer fall in one rounded cell only the first is kept)")

    # ---- per-location table
    c = pd.DataFrame({"c1": pd.to_numeric(cda[ccls[1]], errors="coerce"), "d1": to_date(cda[cdat[1]]), "hood": cda.get("Neighborhood")})
    c["kx"], c["ky"] = keys(cda, a.dp)
    dup_c = int(c.duplicated(["kx", "ky"]).sum())
    c = c.drop_duplicates(["kx", "ky"])
    uu = pd.DataFrame({"c1u": pd.to_numeric(u[ucls[1]], errors="coerce"), "d1u": to_date(u[udat[1]]),
                       "c2": pd.to_numeric(u[ucls[2]], errors="coerce"), "d2": to_date(u[udat[2]]),
                       "st2": pd.to_numeric(u[stc[0]], errors="coerce") if stc else np.nan,
                       "hoodu": u[[k for k in u.columns if re.match(r"^(Neigh|Neighborhood)$", k, re.I)][0]] if any(re.match(r"^(Neigh|Neighborhood)$", k, re.I) for k in u.columns) else None})
    uu["kx"], uu["ky"] = keys(u, a.dp)
    dup_u = int(uu.duplicated(["kx", "ky"]).sum())
    uu = uu.drop_duplicates(["kx", "ky"])
    print(f"points sharing a rounded location with an earlier point of the same layer: 1132 {dup_c:,}, 1201 {dup_u:,}")
    m = c.merge(uu, on=["kx", "ky"], how="outer", indicator=True)
    m["where"] = m["_merge"].map({"left_only": "1132 only", "right_only": "1201 only", "both": "both"})
    print("locations: " + str(counts(m["where"])) + f"   total {len(m):,}")
    m["hood"] = m["hood"].where(m["hood"].notna(), m["hoodu"])
    m["e1c"] = m["c1"].where(m["c1"].notna(), m["c1u"])  # epoch 1 class: 1132 first, else 1201's own epoch 1
    m["e1d"] = m["d1"].where(m["d1"].notna(), m["d1u"])
    m["e2c"], m["e2d"] = m["c2"], m["d2"]

    hdr("Epoch 1 in 1201 against the 1132 class for the same building")
    both = m[(m["where"] == "both") & m["c1"].notna() & m["c1u"].notna()]
    print(f"locations with an epoch-1 class in both: {len(both):,}; same class: {int((both.c1 == both.c1u).sum()):,} ({100 * (both.c1 == both.c1u).mean():.1f}%)" if len(both) else "none")
    if len(both):
        print(pd.crosstab(both.c1.rename("1132 class"), both.c1u.rename("1201 epoch-1 class")).to_string())
        print(f"same date: {int((both.d1 == both.d1u).sum()):,} of {len(both):,}")

    hdr("Epoch 1 -> epoch 2 in 1201")
    t = m[m["e2c"].notna()].copy()
    t["e1_label"] = t["e1c"].astype("string").fillna("(none)")
    print(pd.crosstab(t["e1_label"].rename("epoch 1 class (1132 or 1201)"), t["e2c"].astype("Int64").astype("string").rename("epoch 2 class")).to_string())
    if stc:
        def move(r):
            if pd.isna(r.e1c):
                return "new (no epoch-1 record)"
            if r.e2c == r.e1c:
                return "same class"
            return "class number lower (more severe)" if r.e2c < r.e1c else "class number higher (less severe or other code)"
        t["move"] = t.apply(move, axis=1)
        print("\nDamSt_2 (status field) by what the class actually did:")
        print(pd.crosstab(t["move"], t["st2"].astype("Int64").astype("string").rename("DamSt_2")).to_string())

    # ---- the two rules
    def sev(v):
        return v.isin(SEVERE)
    has2 = m["e2c"].notna() | m["e2d"].notna()
    m["last_c"] = np.where(has2, m["e2c"], m["e1c"])
    m["last_d"] = pd.to_datetime(np.where(has2, m["e2d"], m["e1d"]))
    m["last_ep"] = np.where(has2, 2, 1)
    m["last_sev"] = sev(pd.Series(m["last_c"], index=m.index))
    s1, s2 = sev(m["e1c"]), sev(m["e2c"])
    m["first_sev"] = s1 | s2
    m["first_d"] = pd.to_datetime(np.where(s1, m["e1d"], np.where(s2, m["e2d"], pd.NaT)))

    hdr("Rule 1: keep the latest record per location, then keep classes 1 and 2 (Dietrich)")
    L = m[m["last_sev"]]
    print(f"locations kept: {len(L):,} of {len(m):,}")
    print("class: " + str(counts(L["last_c"].astype(int))))
    print("date each label would carry: " + str({day(k): int(v) for k, v in L["last_d"].value_counts().sort_index().items()}))
    print("by where the building appears: " + str(counts(L["where"])))
    print("record used: epoch 1 (" + str(int((L.last_ep == 1).sum())) + "), epoch 2 (" + str(int((L.last_ep == 2).sum())) + ")")

    hdr("Rule 2: earliest record with class 1 or 2 (Gaza 'first severe')")
    F = m[m["first_sev"]]
    print(f"locations kept: {len(F):,}")
    print("date each label would carry: " + str({day(k): int(v) for k, v in F["first_d"].value_counts().sort_index().items()}))

    hdr("Where the two rules disagree")
    drop = m[m["first_sev"] & ~m["last_sev"]]
    add = m[~m["first_sev"] & m["last_sev"]]
    print(f"Severe at first, not at the latest record (Rule 1 drops them): {len(drop):,}   latest class: {counts(drop['last_c'])}")
    print(f"Severe only at the latest record: {len(add):,}   (Rule 2 has no earlier severe record for them)")
    same_loc = int((m["first_sev"] & m["last_sev"]).sum())
    changed_date = int(((m["first_sev"] & m["last_sev"]) & (m["first_d"] != m["last_d"])).sum())
    print(f"Severe under both rules: {same_loc:,}; of those, the date differs between the rules for {changed_date:,}")

    hdr("Documented damage after the 2016 analysis")
    post = m[m["e2c"].isin(SEVERE) & ~m["e1c"].isin(SEVERE)]
    print(f"Severe at epoch 2 and not Severe at epoch 1 (or no epoch-1 record): {len(post):,}")
    print("  with no epoch-1 record: " + str(int(post["e1c"].isna().sum())) + ";  with an epoch-1 class that was not 1 or 2: " + str(int(post["e1c"].notna().sum())))
    print("  epoch-1 date for those that have one: " + str({day(k): int(v) for k, v in post["e1d"].value_counts().sort_index().items()}))

    hdr("Neighbourhoods of the Rule 1 labels (top 15)")
    print(counts(L["hood"].fillna("(null)")) if L["hood"].nunique() < 16 else dict(list(L["hood"].fillna("(null)").value_counts().head(15).items())))
    print("\nRead-only: nothing was written or changed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
