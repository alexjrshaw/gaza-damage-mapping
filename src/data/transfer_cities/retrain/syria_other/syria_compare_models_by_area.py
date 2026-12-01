"""
Compare the Aleppo (or Raqqa) zero-shot and retrained building-level results, neighbourhood by neighbourhood.
(syria_compare_models_by_area.py is damascus_compare_models_by_area.py with the city taken from --city.)

Reads the damage_by_area CSVs that src/syria/damage_by_area.py already wrote (nothing is recomputed):
    zero-shot, t=0.5            <box>/damage_by_area_t050.csv
    zero-shot, t=0.67           <box>/damage_by_area_t067.csv
    retrained, its own t        <box>_RETRAINED/damage_by_area_t055.csv (Aleppo, 0.555) or t056.csv (Raqqa, 0.565)

Prints
    1. the governorate row for each case;
    2. a Spearman rank correlation between the cases, over all neighbourhoods, for the number damaged and the share damaged;
    3. how many of each case's top 10 neighbourhoods (by number damaged, and by share among neighbourhoods with at least
       --min-buildings buildings) the cases have in common;
    4. the first rows of the combined table (all of it is written to a CSV).
Rank correlation near 0 means the two models do not agree on which areas are worst; near 1 means they do. It says nothing
about whether either model is right.

Usage (repository root):
    python3 src/data/transfer_cities/retrain/syria_other/syria_compare_models_by_area.py --city ALP
"""
import argparse
from pathlib import Path

import pandas as pd

from syria_cities import CITIES, city_from_argv, threshold_tag

CODE = city_from_argv()
BOX = CITIES[CODE]["box"]
RT = CITIES[CODE]["retrained_threshold"]
BASE = Path("data/transfer_cities/pixel_postprocessing")
CASES = {
    "zs50": ("Zero-shot t=0.5", BASE / BOX / "damage_by_area_t050.csv"),
    "zs67": ("Zero-shot t=0.67", BASE / BOX / "damage_by_area_t067.csv"),
    "rt41": (f"Retrained t={RT}", BASE / f"{BOX}_RETRAINED" / f"damage_by_area_{threshold_tag(RT)}.csv"),
}
OUT_FP = BASE / f"{BOX}_model_comparison_by_neighbourhood.csv"
GOVERNORATE = "Governorate"


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    ap.add_argument("--city", choices=sorted(CITIES), required=True)
    ap.add_argument("--min-buildings", type=int, default=300, help="smallest neighbourhood used for the top-10 by share (default 300)")
    ap.add_argument("--top", type=int, default=10)
    a = ap.parse_args()

    tables = {k: pd.read_csv(fp, index_col="area") for k, (_, fp) in CASES.items()}

    print("1. GOVERNORATE")
    print(f"  {'case':<18}{'buildings':>10}{'damaged':>10}{'share %':>9}")
    for k, (label, _) in CASES.items():
        g = tables[k].loc[GOVERNORATE]
        print(f"  {label:<18}{int(g.n_buildings):>10,}{int(g.n_damaged):>10,}{g.pct_damaged:>9.2f}")

    neigh = {k: t.drop(index=GOVERNORATE) for k, t in tables.items()}
    comb = pd.DataFrame({"n_buildings": neigh["zs67"]["n_buildings"]})
    for k, t in neigh.items():
        t = t.reindex(comb.index)  # the files are sorted differently, so line the neighbourhoods up by name first
        if t["n_buildings"].isna().any() or not (t["n_buildings"] == comb["n_buildings"]).all():
            raise SystemExit(f"{k}: building counts per neighbourhood differ from the zero-shot t=0.67 file, so these are not the same buildings")
        comb[f"{k}_damaged"] = t["n_damaged"]
        comb[f"{k}_pct"] = t["pct_damaged"]
    comb = comb.sort_values("zs67_damaged", ascending=False)
    OUT_FP.parent.mkdir(parents=True, exist_ok=True)
    comb.to_csv(OUT_FP)

    keys = list(CASES)
    print(f"\n2. RANK CORRELATION (Spearman, {len(comb)} neighbourhoods)")
    for name, suffix in (("number damaged", "_damaged"), ("share damaged", "_pct")):
        corr = comb[[k + suffix for k in keys]].corr(method="spearman")
        corr.index = corr.columns = [CASES[k][0] for k in keys]
        print(f"\n  {name}")
        print(corr.round(2).to_string())

    big = comb[comb["n_buildings"] >= a.min_buildings]
    print(f"\n3. TOP {a.top} IN COMMON")
    pairs = [("zs67", "rt41"), ("zs50", "rt41"), ("zs50", "zs67")]
    for label, frame, suffix in ((f"by number damaged (all {len(comb)} neighbourhoods)", comb, "_damaged"),
                                 (f"by share damaged (neighbourhoods with at least {a.min_buildings} buildings: {len(big)})", big, "_pct")):
        print(f"\n  {label}")
        for x, y in pairs:
            tx = set(frame[x + suffix].nlargest(a.top).index)
            ty = set(frame[y + suffix].nlargest(a.top).index)
            both = sorted(tx & ty)
            print(f"  {CASES[x][0]} vs {CASES[y][0]}: {len(both)} of {a.top}  {both}")

    print("\n4. COMBINED TABLE (first 15 rows, sorted by zero-shot t=0.67 number damaged)")
    print(comb.head(15).to_string(col_space=13))
    print(f"\nWrote {OUT_FP} ({len(comb)} neighbourhoods)")


if __name__ == "__main__":
    main()
