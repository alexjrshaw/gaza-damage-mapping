"""
DIAGNOSTIC (not the standard Gaza/Mosul method): the Aleppo and Raqqa cases compared with the baseline window left out of the
negatives (syria_no_baseline_window_comparison.py is damascus_no_baseline_window_comparison.py with the Syria-wide cases).

    zero-shot (Gaza model)    ALP  ALP_CITY_TEST            west-strip labels, scored at t6
    retrained (east strip)    ALP  ALP_CITY_RETRAINED_TEST
    zero-shot (Gaza model)    RAQ  RAQ_CITY_TEST            west-strip labels, scored at t13
    retrained (east strip)    RAQ  RAQ_CITY_RETRAINED_TEST

Window w01 is the T0 baseline compared with itself: it can never show damage, so its labels are trivially easy negatives that lift
every score. Here the negatives are only the real pre-conflict windows (w02 and w03); positives are the damage window, as in the
standard evaluation. Scores, labels and thresholds are otherwise the same. A random guess scores AUC 0.5, balanced accuracy 0.5 and
precision 0.333.

Prints, for the cases side by side:
  1. a summary (True AUC with and without w01, best balanced accuracy and its threshold, balanced accuracy at 0.5 and 0.67,
     the Gaza/Mosul 90%-precision threshold and its recall);
  2. precision, recall, F1 and balanced accuracy at 0.5, 0.67 and each case's best-balanced-accuracy threshold;
  3. balanced accuracy at every 0.05 step, one column per case.
Writes nothing. A case whose rasters are missing is skipped.

Usage (from the repository root):
    python3 src/data/transfer_cities/retrain/syria/syria_no_baseline_window_comparison.py 2>&1 | tee comparison_no_baseline_window_syria.log
"""
import numpy as np
from sklearn.metrics import roc_auc_score

from syria_cities import CITIES, tests
from syria_optimal_threshold import SWEEP_STEP, TARGET_PRECISION, find_optimal_threshold, load_scores  # puts the repository on sys.path
from syria_zero_shot_no_baseline_window import load_scores_without_baseline_window
from syria_zero_shot_sweep import metrics

CASES = [(m.capitalize(), code, tests(code, m)[0][1]) for code in sorted(CITIES) for m in ("zero-shot", "retrained")]
STEPS = [round(t, 2) for t in np.arange(0.05, 0.96, 0.05)] + [0.67]


def main():
    res = {}
    for model, code, city in CASES:
        name = f"{model} {code}"
        try:
            s_all, y_all = load_scores(city)
            s, y = load_scores_without_baseline_window(city)
        except Exception as e:
            print(f"\n{name}: skipped ({e!r})")
            continue
        y = y.astype(bool)
        best = max((dict(threshold=k / 255, pixel=k, **metrics(y, s, k)) for k in range(1, 256)), key=lambda r: r["balanced_accuracy"])
        opt = find_optimal_threshold(y, s)
        res[name] = dict(
            y=y, s=s, best=best,
            auc_std=roc_auc_score(y_all, s_all), auc_nb=roc_auc_score(y, s),
            opt=opt, opt_recall=metrics(y, s, opt)["recall"] if opt is not None else None,
        )
    if not res:
        return

    print(f"\n{'=' * 98}\n1. SUMMARY (baseline window w01 left out unless stated; random guess: AUC 0.5, balanced accuracy 0.5)\n{'=' * 98}")
    print(f"  {'case':<14}{'AUC std':>8}{'AUC no w01':>11}{'best bal.acc':>14}{'at t':>7}{'BA@0.5':>8}{'BA@0.67':>9}{'90% rule t':>12}{'its recall':>11}")
    for n, r in res.items():
        ba = lambda t: metrics(r["y"], r["s"], t * 255)["balanced_accuracy"]
        o = f"{r['opt'] / 255:.3f}" if r["opt"] is not None else "none"
        orc = f"{r['opt_recall']:.4f}" if r["opt_recall"] is not None else "-"
        print(f"  {n:<14}{r['auc_std']:>8.3f}{r['auc_nb']:>11.3f}{r['best']['balanced_accuracy']:>14.3f}{r['best']['threshold']:>7.2f}{ba(0.5):>8.3f}{ba(0.67):>9.3f}{o:>12}{orc:>11}")

    print(f"\n{'=' * 98}\n2. PRECISION / RECALL / F1 / BALANCED ACCURACY AT 0.5, 0.67 AND EACH CASE'S BEST THRESHOLD (w01 left out)\n{'=' * 98}")
    print(f"  {'case':<14}{'threshold':<16}{'prec':>7}{'rec':>7}{'F1':>7}{'bal.acc':>9}")
    for n, r in res.items():
        for label, t in [("0.50", 0.5), ("0.67", 0.67), (f"{r['best']['threshold']:.3f} (best)", r["best"]["pixel"] / 255)]:
            m = metrics(r["y"], r["s"], t * 255)
            print(f"  {n:<14}{label:<16}{m['precision']:>7.3f}{m['recall']:>7.3f}{m['f1']:>7.3f}{m['balanced_accuracy']:>9.3f}")

    print(f"\n{'=' * 98}\n3. BALANCED ACCURACY BY THRESHOLD (w01 left out)\n{'=' * 98}")
    print(f"  {'t':>5}" + "".join(f"{n:>16}" for n in res))
    for t in sorted(STEPS):
        print(f"  {t:>5.2f}" + "".join(f"{metrics(r['y'], r['s'], t * 255)['balanced_accuracy']:>16.3f}" for r in res.values()) + ("   <- Gaza 0.67" if t == 0.67 else ""))
    print(f"\n90% precision rule: lowest threshold with precision >= {TARGET_PRECISION * 100:.0f}% at {SWEEP_STEP} steps (Gaza/Mosul). Diagnostic only; nothing was written.")


if __name__ == "__main__":
    main()
