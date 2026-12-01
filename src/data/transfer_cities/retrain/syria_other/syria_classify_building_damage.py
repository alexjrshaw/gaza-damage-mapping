"""
Apply Equation 3 from Dietrich et al. (2025a) to produce binary building damage classifications for an Aleppo or Raqqa study box.

This is src/postprocessing/classify_building_damage.py (Gaza), unchanged apart from the city settings, exactly as
damascus_classify_building_damage.py is; the city is taken from --city:
    - input/output are the <box> (or <box>_RETRAINED) pixel_postprocessing files
    - T_pre = windows starting before the conflict start (2016-02-05, the same for all three cities): w01-w03; T_post = the later
      windows: w04-w15
    - admin units are governorates (adm1_name)
    - thresholds: 0.5 and 0.67 by default, each int(t x 255) as in Gaza (127 and 170); one output file per threshold.
      The retrained model gets its own threshold, as in Damascus (--thresholds 0.555 for Aleppo, 0.565 for Raqqa)

Equation 3:
    y_j = 1  if max(T_post) >= t AND max(T_pre) < t,  else 0

Usage:
    python3 src/data/transfer_cities/retrain/syria_other/syria_classify_building_damage.py --city ALP --model zero-shot
    python3 src/data/transfer_cities/retrain/syria_other/syria_classify_building_damage.py --city ALP --model retrained --thresholds 0.555
"""

import argparse
import sys

import pandas as pd

sys.path.insert(0, "/scratch/s1214882/gaza-damage-mapping")

from src.constants import DATA_PATH
from src.data.transfer_cities.constants_transfer import TRANSFER_CITIES
from syria_cities import CITIES, city_from_argv

# Settings
CODE = city_from_argv()
CITY = CITIES[CODE]["box"]
CONFLICT_START = TRANSFER_CITIES[CITY]["conflict_start"]  # "2016-02-05"
THRESHOLDS = [0.5, 0.67]  # as Damascus: zero-shot at the two thresholds asked for (Gaza's calibrated value is 0.670)
OUTPUT_DIR = DATA_PATH / "transfer_cities" / "pixel_postprocessing" / CITY
INPUT_FP = OUTPUT_DIR / "buildings_preds.parquet"
OUTPUT_FP = OUTPUT_DIR / "buildings_damage.parquet"


# Equation 3 application
def apply_equation3(threshold: int) -> pd.DataFrame:
    """
    Apply Dietrich et al. Equation 3 to produce binary building damage.

    Args:
        threshold: Damage threshold on 0-255 scale. Default 127 (= 0.5).

    Returns:
        DataFrame with binary damage classification per building.
    """
    print(f"Loading {INPUT_FP}...")
    df = pd.read_parquet(INPUT_FP)

    # Identify date columns
    date_cols = [c for c in df.columns if isinstance(c, str) and len(c) == 10 and c[4] == "-"]
    pre_cols = [c for c in date_cols if c < CONFLICT_START]
    post_cols = [c for c in date_cols if c >= CONFLICT_START]

    print(f"Pre-war windows ({len(pre_cols)}):  {pre_cols[0]} to {pre_cols[-1]}")
    print(f"Post-war windows ({len(post_cols)}): {post_cols[0]} to {post_cols[-1]}")
    print(f"Threshold: {threshold} (= {threshold/255:.2f} probability)")

    # Equation 3
    max_post = df[post_cols].max(axis=1)
    max_pre = df[pre_cols].max(axis=1)
    damaged = ((max_post >= threshold) & (max_pre < threshold)).astype(int)

    # Build output
    meta_cols = ["area_m2", "lon", "lat", "adm1_name"]
    result = df[meta_cols].copy()
    result["max_pre"] = max_pre
    result["max_post"] = max_post
    result["damaged"] = damaged

    # Summary
    print(f"\nTotal buildings: {len(result):,}")
    print(f"Damaged (Eq. 3): {damaged.sum():,} ({damaged.mean()*100:.1f}%)")
    print(f"Undamaged:       {(1-damaged).sum():,} ({(1-damaged).mean()*100:.1f}%)")

    print("\n Per-governorate damage summary")
    summary = (
        result.groupby("adm1_name")
        .agg(
            n_buildings=("damaged", "count"),
            n_damaged=("damaged", "sum"),
            pct_damaged=("damaged", lambda x: x.mean() * 100),
            mean_max_post=("max_post", "mean"),
        )
        .round(2)
    )
    print(summary.to_string())

    # Save (one file per threshold)
    fp_out = OUTPUT_FP.with_name(f"buildings_damage_t{round(threshold / 255 * 100):03d}.parquet")
    result.to_parquet(fp_out)
    print(f"\nSaved to {fp_out}")

    return result


# Entry point
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    ap.add_argument("--city", choices=sorted(CITIES), required=True)
    ap.add_argument("--model", choices=["zero-shot", "retrained"], required=True)
    ap.add_argument("--thresholds", type=float, nargs="+", default=THRESHOLDS)
    args = ap.parse_args()
    if args.model == "retrained":
        OUTPUT_DIR = OUTPUT_DIR.with_name(f"{CITY}_RETRAINED")
        INPUT_FP = OUTPUT_DIR / "buildings_preds.parquet"
        OUTPUT_FP = OUTPUT_DIR / "buildings_damage.parquet"
    for t in args.thresholds:
        apply_equation3(int(t * 255))
