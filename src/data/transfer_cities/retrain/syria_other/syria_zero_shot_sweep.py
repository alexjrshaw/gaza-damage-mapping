"""
Threshold sweep for the ZERO-SHOT (Gaza) model on the Aleppo / Raqqa west-strip test, following the Gaza and Mosul sweeps
(syria_zero_shot_sweep.py is damascus_zero_shot_sweep.py with the city taken from --city).

Gaza (threshold_sweep.py) and Mosul (mosul_optimal_threshold.py) pick the calibrated threshold the same way: sweep the threshold
at 0.005 steps and take the LOWEST threshold at which precision reaches 90%. This script does exactly that (it imports
find_optimal_threshold and the scores from syria_optimal_threshold.py, so the result is identical to that script's), and adds
two things that script does not print:
  * a table at 0.05 steps (0.05 ... 0.95, plus Gaza's 0.67) of precision, recall, F1 and balanced accuracy, so the whole
    precision-recall trade-off is visible, not just the 90% point;
  * the full 0.005-step sweep saved to a CSV per test, as Gaza and Mosul save theirs
    (data/transfer_cities/runs/<test>/threshold_sweep_results.csv, columns threshold, precision, recall, f1, balanced_accuracy).

Scores and labels are the same as in evaluate_pixel_transfer.py: the 3x3 max of the probability at each UNOSAT point, one value per
window, label 0 for the windows that end on or before conflict_start and label 1 for the damage window, NaN left out.

Test = <city>_TEST (the west-strip labels, scored at t6 for Aleppo and t13 for Raqqa).

Usage (from the repository root):
    python3 src/data/transfer_cities/retrain/syria/syria_zero_shot_sweep.py 2>&1 | tee sweep_zero_shot_syria.log
    python3 src/data/transfer_cities/retrain/syria/syria_zero_shot_sweep.py --city ALP --table-step 0.1      # one city, a coarser table
"""
import argparse

import numpy as np
import pandas as pd

from syria_optimal_threshold import (  # also puts the repository on sys.path
    DATA_PATH,
    GAZA_THRESHOLD,
    SWEEP_STEP,
    TARGET_PRECISION,
    find_optimal_threshold,
    load_scores,
)

from syria_cities import add_city_arg, tests


def metrics(y, s, t_scaled):
    """Precision, recall, F1 and balanced accuracy for 'score >= t_scaled' (0-255 scale); zero division gives 0, as in sklearn."""
    pred = s >= t_scaled
    tp, fp = int((pred & y).sum()), int((pred & ~y).sum())
    p_all, n_all = int(y.sum()), int((~y).sum())
    tn = n_all - fp
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / p_all if p_all else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(precision=prec, recall=rec, f1=f1, balanced_accuracy=(rec + (tn / n_all if n_all else 0.0)) / 2)


def main():
    ap = add_city_arg(argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0]), many=True)
    ap.add_argument("--table-step", type=float, default=0.05, help="step of the displayed table (default 0.05)")
    a = ap.parse_args()
    ts = [round(t, 3) for t in np.arange(a.table_step, 1.0, a.table_step)]
    if 0.67 not in ts:
        ts = sorted(ts + [0.67])
    for label, city in [x for code in a.city for x in tests(code, "zero-shot")]:
        s, y = load_scores(city)
        y = y.astype(bool)
        print(f"\n{'=' * 70}\nZERO-SHOT (Gaza model) - {label}\n{'=' * 70}")
        print(f"  samples {len(s):,} (label 1: {int(y.sum()):,}, label 0: {int((~y).sum()):,}; precision of a random guess {y.mean():.3f})")

        print(f"\n  Table at {a.table_step} steps:")
        print(f"    {'t':>5}  {'prec':>6}  {'rec':>6}  {'F1':>6}  {'bal.acc':>7}")
        for t in ts:
            m = metrics(y, s, t * 255)
            note = "   <- Gaza's 0.67" if t == 0.67 else ""
            print(f"    {t:>5.2f}  {m['precision']:>6.3f}  {m['recall']:>6.3f}  {m['f1']:>6.3f}  {m['balanced_accuracy']:>7.3f}{note}")

        opt = find_optimal_threshold(y, s)
        if opt is None:
            print(f"\n  The {TARGET_PRECISION * 100:.0f}% precision target is not reached at any threshold ({SWEEP_STEP} steps).")
        else:
            m = metrics(y, s, opt)
            print(f"\n  Lowest threshold with precision >= {TARGET_PRECISION * 100:.0f}% (the Gaza/Mosul rule, {SWEEP_STEP} steps): {opt / 255:.4f}")
            print(f"    precision {m['precision']:.4f}, recall {m['recall']:.4f}, F1 {m['f1']:.4f}, balanced accuracy {m['balanced_accuracy']:.4f}")

        rows = [dict(threshold=round(t, 3), **metrics(y, s, t * 255)) for t in np.arange(0.0, 1.005, SWEEP_STEP)]
        out = DATA_PATH / "transfer_cities" / "runs" / city
        out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out / "threshold_sweep_results.csv", index=False)
        print(f"  Full {SWEEP_STEP}-step sweep saved to {out / 'threshold_sweep_results.csv'}")
    print("\nRead-only apart from the threshold_sweep_results.csv files.")


if __name__ == "__main__":
    main()
