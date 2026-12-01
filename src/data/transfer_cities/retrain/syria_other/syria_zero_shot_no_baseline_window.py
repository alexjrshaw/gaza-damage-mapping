"""
DIAGNOSTIC (not the standard Gaza/Mosul method): the Aleppo / Raqqa west-strip tests with the baseline window left out of the
negatives. Runs on the zero-shot (Gaza) model by default, or on the east-strip retrained model with --model retrained.
(syria_zero_shot_no_baseline_window.py is damascus_zero_shot_no_baseline_window.py with the city taken from --city.)

In the standard evaluation, window w01 is the T0 baseline compared with itself. It cannot show any change, so every label in w01
is a trivially easy negative, and it makes up one third of all the negatives. This script repeats the evaluation with w01 removed,
so the negatives are only the two real pre-conflict windows (t1 = w02 and t2 = w03) and the positives are the damage window as
before. Nothing else changes: same scores (3x3 max of the probability at each UNOSAT point), same labels, same thresholds.

For each test it prints the True AUC with and without w01, a table at 0.05 steps, the lowest threshold with precision >= 90%
(the Gaza/Mosul rule), and the threshold with the best balanced accuracy. A random guess scores precision 0.333 and AUC 0.5 here.

Test = the west-strip labels (zero-shot: <city>_TEST, retrained: <city>_RETRAINED_TEST), scored at t6 for Aleppo and t13 for Raqqa.

Writes nothing. Usage (from the repository root):
    python3 src/data/transfer_cities/retrain/syria/syria_zero_shot_no_baseline_window.py 2>&1 | tee sweep_no_baseline_window_syria.log
    python3 src/data/transfer_cities/retrain/syria/syria_zero_shot_no_baseline_window.py --model retrained 2>&1 | tee sweep_no_baseline_window_syria_retrained.log
    (add --city ALP or --city RAQ for one city)
"""
import argparse

import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from syria_optimal_threshold import (  # also puts the repository on sys.path
    SWEEP_STEP,
    TARGET_PRECISION,
    TRANSFER_CITIES,
    TRANSFER_PROB_BASE,
    find_optimal_threshold,
    load_scores,
    sample_merged_raster,
)
from syria_cities import add_city_arg, tests
from syria_zero_shot_sweep import metrics

TABLE_THRESHOLDS = [round(t, 2) for t in np.arange(0.05, 0.96, 0.05)] + [0.67]


def load_scores_without_baseline_window(city_id):
    """Same as load_scores in syria_optimal_threshold.py, but window w01 (the baseline against itself) is skipped."""
    cfg = TRANSFER_CITIES[city_id]
    prob_base = TRANSFER_PROB_BASE / city_id
    gdf = gpd.read_file(cfg["unosat_labels"])
    all_periods = [cfg["pre_period"]] + list(cfg["post_periods"])
    cols, ends = {}, {}
    for i, period in enumerate(all_periods):
        if i == 0:
            continue
        window_str = f"w{i + 1:02d}_{period[0]}_{period[1]}"
        tiles = sorted((prob_base / window_str).glob("qk_*.tif")) if (prob_base / window_str).exists() else []
        if not tiles:
            continue
        cols[window_str], ends[window_str] = sample_merged_raster(tiles, gdf), period[1]
    df = pd.DataFrame(cols)
    neg = [w for w in cols if ends[w] <= cfg["conflict_start"]]
    pos = [w for w in cols if ends[w] > cfg["conflict_start"]]
    print(f"  windows used: negatives {neg}; positives {pos}")
    s = np.concatenate([df[pos].values.flatten(), df[neg].values.flatten()])
    y = np.concatenate([np.ones(df[pos].values.size), np.zeros(df[neg].values.size)])
    ok = ~np.isnan(s)
    return s[ok], y[ok].astype(bool)


def main():
    ap = add_city_arg(argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0]), many=True)
    ap.add_argument("--model", choices=["zero-shot", "retrained"], default="zero-shot")
    a = ap.parse_args()
    name = "ZERO-SHOT (Gaza model)" if a.model == "zero-shot" else "RETRAINED (east strip)"
    for label, city in [x for code in a.city for x in tests(code, a.model)]:
        print(f"\n{'=' * 70}\n{name}, baseline window w01 left out - {label}\n{'=' * 70}")
        s_all, y_all = load_scores(city)
        s, y = load_scores_without_baseline_window(city)
        print(f"  samples {len(s):,} (label 1: {int(y.sum()):,}, label 0: {int((~y).sum()):,}; precision of a random guess {y.mean():.3f})")
        print(f"  True AUC with w01 (standard): {roc_auc_score(y_all, s_all):.4f}    without w01: {roc_auc_score(y, s):.4f}")

        print("\n  Table at 0.05 steps:")
        print(f"    {'t':>5}  {'prec':>6}  {'rec':>6}  {'F1':>6}  {'bal.acc':>7}")
        for t in sorted(TABLE_THRESHOLDS):
            m = metrics(y, s, t * 255)
            print(f"    {t:>5.2f}  {m['precision']:>6.3f}  {m['recall']:>6.3f}  {m['f1']:>6.3f}  {m['balanced_accuracy']:>7.3f}{'   <- Gaza 0.67' if t == 0.67 else ''}")

        opt = find_optimal_threshold(y, s)
        if opt is None:
            print(f"\n  The {TARGET_PRECISION * 100:.0f}% precision target is not reached at any threshold ({SWEEP_STEP} steps).")
        else:
            m = metrics(y, s, opt)
            print(f"\n  Lowest threshold with precision >= {TARGET_PRECISION * 100:.0f}% (Gaza/Mosul rule): {opt / 255:.4f}   "
                  f"precision {m['precision']:.3f}, recall {m['recall']:.4f}, balanced accuracy {m['balanced_accuracy']:.4f}")
        best = max((dict(t=k / 255, **metrics(y, s, k)) for k in range(1, 256)), key=lambda r: r["balanced_accuracy"])
        print(f"  Best balanced accuracy: {best['balanced_accuracy']:.3f} at t = {best['t']:.3f} (precision {best['precision']:.3f}, recall {best['recall']:.3f}, F1 {best['f1']:.3f})")
    print("\nDiagnostic only: this is not the standard method, and nothing was written.")


if __name__ == "__main__":
    main()
