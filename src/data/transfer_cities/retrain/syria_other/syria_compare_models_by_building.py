"""
Compare the Aleppo (or Raqqa) zero-shot and retrained results building by building: how many of the same buildings do both flag?
(syria_compare_models_by_building.py is damascus_compare_models_by_building.py with the city taken from --city.)

Reads the buildings_damage_tNNN.parquet files already written by syria_classify_building_damage.py (nothing is recomputed):
    zero-shot, t=0.5            <box>/buildings_damage_t050.parquet
    zero-shot, t=0.67           <box>/buildings_damage_t067.parquet
    retrained, its own t        <box>_RETRAINED/buildings_damage_t055.parquet (Aleppo, 0.555) or t056 (Raqqa, 0.565)

For each pair of cases, for all buildings and for each governorate:
    both / only the first / only the second / neither (counts)
    agreement          share of buildings on which the two cases give the same answer
    chance overlap     how many buildings would be flagged by both if the two models were unrelated
                       (flagged by A x flagged by B / all buildings)
    lift               both / chance overlap. 1.0 = the overlap is what chance gives; above 1 = the models flag the same buildings
    Jaccard            both / (both + only A + only B)
    Cohen's kappa      agreement beyond chance (0 = chance, 1 = identical)
and one more number: the Spearman rank correlation of the two models' building scores (max_post).
Overlap only measures whether the models agree. It says nothing about whether either is right.

Usage (repository root):
    python3 src/data/transfer_cities/retrain/syria_other/syria_compare_models_by_building.py --city ALP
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
    "zs50": ("Zero-shot t=0.5", BASE / BOX / "buildings_damage_t050.parquet"),
    "zs67": ("Zero-shot t=0.67", BASE / BOX / "buildings_damage_t067.parquet"),
    "rt41": (f"Retrained t={RT}", BASE / f"{BOX}_RETRAINED" / f"buildings_damage_{threshold_tag(RT)}.parquet"),
}
PAIRS = [("zs67", "rt41"), ("zs50", "rt41"), ("zs50", "zs67")]
OUT_FP = BASE / f"{BOX}_model_comparison_by_building.csv"


def compare(a, b):
    """a, b: 0/1 Series on the same index."""
    n = len(a)
    n11 = int(((a == 1) & (b == 1)).sum())
    n10 = int(((a == 1) & (b == 0)).sum())
    n01 = int(((a == 0) & (b == 1)).sum())
    n00 = n - n11 - n10 - n01
    pa, pb = (n11 + n10) / n, (n11 + n01) / n
    agree = (n11 + n00) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    chance = (n11 + n10) * (n11 + n01) / n
    return {
        "buildings": n, "both": n11, "only_first": n10, "only_second": n01, "neither": n00,
        "agreement_pct": agree * 100,
        "chance_both": chance,
        "lift": n11 / chance if chance else float("nan"),
        "jaccard": n11 / (n11 + n10 + n01) if (n11 + n10 + n01) else float("nan"),
        "kappa": (agree - pe) / (1 - pe) if pe < 1 else float("nan"),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    ap.add_argument("--city", choices=sorted(CITIES), required=True)
    ap.parse_args()
    d = {k: pd.read_parquet(fp, columns=["adm1_name", "max_post", "damaged"]) for k, (_, fp) in CASES.items()}
    ref = d["zs67"].index
    for k, t in d.items():
        if not t.index.equals(ref):
            raise SystemExit(f"{k}: the buildings (index) differ from the zero-shot t=0.67 file, so these are not the same buildings")
    gov = d["zs67"]["adm1_name"]
    scope = {"All buildings": pd.Series(True, index=ref)}
    for g in sorted(gov.dropna().unique()):
        scope[g] = gov == g

    rows = []
    for x, y in PAIRS:
        lx, ly = CASES[x][0], CASES[y][0]
        print(f"\n=== {lx}  vs  {ly} ===")
        print(f"  {'':<16}{'buildings':>10}{'both':>9}{'only 1st':>10}{'only 2nd':>10}{'neither':>10}"
              f"{'agree %':>9}{'chance':>9}{'lift':>6}{'Jaccard':>9}{'kappa':>7}")
        for name, mask in scope.items():
            r = compare(d[x]["damaged"][mask], d[y]["damaged"][mask])
            rows.append({"first": lx, "second": ly, "scope": name, **r})
            print(f"  {name:<16}{r['buildings']:>10,}{r['both']:>9,}{r['only_first']:>10,}{r['only_second']:>10,}{r['neither']:>10,}"
                  f"{r['agreement_pct']:>9.1f}{r['chance_both']:>9,.0f}{r['lift']:>6.2f}{r['jaccard']:>9.3f}{r['kappa']:>7.3f}")
        rho = d[x]["max_post"].corr(d[y]["max_post"], method="spearman")
        print(f"  Spearman rank correlation of the building scores (max_post), all buildings: {rho:.3f}")

    OUT_FP.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT_FP, index=False)
    print(f"\nWrote {OUT_FP}")


if __name__ == "__main__":
    main()
