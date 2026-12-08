"""
Add the damage-model results to a copy of the schools spreadsheet (school_RAG_list.xlsx), one row per school, original columns A-N untouched.

Reads the <box_dir>_schools_rag.csv files that syria_schools_rag.py wrote for Damascus, Aleppo and Raqqa and writes the results into new columns
(O onwards) of a copy of the spreadsheet, matching each school by its row number in the sheet (and checking the name matches). Schools outside the
three study areas are left blank. The original file is not changed.

New columns:
    DAMAGE_AREA                    DAM, ALP or RAQ: the study area the school falls in
    FOOTPRINT_WITHIN_25M           1 if a building footprint lies within 25 m of the school point, else 0
    FOOTPRINT_DIST_M               distance to that footprint, metres
    POINT_INSIDE_FOOTPRINT         1 if the school point lies inside that footprint (distance 0), 0 if it lies outside it (but within 25 m), blank if no footprint
    FLAG_ZEROSHOT_0.5, FLAG_ZEROSHOT_0.67, FLAG_RETRAINED
                                   1 = the school's footprint is flagged damaged by that model, 0 = not flagged; blank = no footprint
    RETRAINED_THRESHOLD            the threshold of the local retrained model for that city (Damascus 0.41, Aleppo 0.555, Raqqa 0.565)
    BLDG_100M / BLDG_250M          buildings within 100 m / 250 m of the school
    FLAGGED_SHARE_100M_ZS0.67, _RETRAINED, FLAGGED_SHARE_250M_ZS0.67, _RETRAINED
                                   share of those buildings flagged damaged by the zero-shot model at 0.67 and by the retrained model
A flag means damaged at any time from the conflict start (2016-02-05) to the end of 2025 (Equation 3 over windows w04-w15); it does not say when.
A "Damage columns" sheet in the workbook repeats this.

Usage (repository root, alex environment):
    python3 src/data/transfer_cities/retrain/syria_other/syria_schools_add_damage.py
Output:
    data/transfer_cities/pixel_postprocessing/school_RAG_list_with_damage.xlsx
"""
import sys

import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Font

sys.path.insert(0, "/scratch/s1214882/gaza-damage-mapping")

from src.constants import DATA_PATH

PP = DATA_PATH / "transfer_cities" / "pixel_postprocessing"
SRC = DATA_PATH / "syria" / "validation" / "schools" / "school_RAG_list.xlsx"
OUT = PP / "school_RAG_list_with_damage.xlsx"
CITIES = (("DAM", "DAM_BOX", "dam_box", "0.41", "rt_t041"), ("ALP", "ALP_BOX", "alp_box", "0.555", "rt_t055"), ("RAQ", "RAQ_BOX", "raq_box", "0.565", "rt_t056"))
NEW = ["DAMAGE_AREA", "FOOTPRINT_WITHIN_25M", "FOOTPRINT_DIST_M", "POINT_INSIDE_FOOTPRINT", "FLAG_ZEROSHOT_0.5", "FLAG_ZEROSHOT_0.67", "FLAG_RETRAINED", "RETRAINED_THRESHOLD",
       "BLDG_100M", "FLAGGED_SHARE_100M_ZS0.67", "FLAGGED_SHARE_100M_RETRAINED", "BLDG_250M", "FLAGGED_SHARE_250M_ZS0.67", "FLAGGED_SHARE_250M_RETRAINED"]


def val(x):
    return None if pd.isna(x) else (int(x) if float(x).is_integer() else float(x))


def main():
    wb = load_workbook(SRC)
    ws = wb.worksheets[0]
    first = ws.max_column + 1  # the first new column (O)
    for i, h in enumerate(NEW):
        c = ws.cell(1, first + i, h)
        c.font = Font(bold=True)
        ws.column_dimensions[c.column_letter].width = 16

    filled = {}
    for code, box, box_dir, thr, rt in CITIES:
        d = pd.read_csv(PP / box / f"{box_dir}_schools_rag.csv")
        for _, s in d.iterrows():
            r = int(s["row"])
            if str(ws.cell(r, 1).value).strip() != str(s["NAME_AR"]).strip():
                sys.exit(f"{code}: row {r} of the spreadsheet is {ws.cell(r, 1).value!r}, not {s['NAME_AR']!r}: stopping, nothing written")
            if ws.cell(r, first).value is not None:
                sys.exit(f"row {r} falls in two study areas ({ws.cell(r, first).value} and {code}): stopping, nothing written")
            has = int(s["footprint_within_25m"]) == 1
            vals = [code, int(s["footprint_within_25m"]), val(round(s["dist_m"], 1)) if has else None, int(s["dist_m"] == 0) if has else None,
                    val(s["damaged_zs_t050"]) if has else None, val(s["damaged_zs_t067"]) if has else None, val(s[f"damaged_{rt}"]) if has else None, thr,
                    val(s["n_bld_100m"]), val(s["zs_t067_share_100m"]), val(s[f"{rt}_share_100m"]),
                    val(s["n_bld_250m"]), val(s["zs_t067_share_250m"]), val(s[f"{rt}_share_250m"])]
            for i, v in enumerate(vals):
                ws.cell(r, first + i, v)
            filled[code] = filled.get(code, 0) + 1
    ws.auto_filter.ref = ws.dimensions

    notes = wb.create_sheet("Damage columns")
    for line in (
        "Columns O onwards were added from the Sentinel-1 damage model (Gaza zero-shot model and the local retrained model). A, B ... N are the original columns.",
        "Only schools inside the Damascus, Aleppo and Raqqa study areas have values; all other schools are blank.",
        "A flag of 1 means the building footprint nearest the school (within 25 m) is flagged damaged at any time from the conflict start (2016-02-05) to the end of 2025 (window 2025-10-06 to 2025-12-05). It does not say when.",
        "Blank flags mean no footprint within 25 m (FOOTPRINT_WITHIN_25M = 0). 0 means a footprint exists and is not flagged.",
        "POINT_INSIDE_FOOTPRINT = 1 means the school's coordinates fall inside the footprint (an exact match); 0 means the nearest footprint is within 25 m but the point lies outside it.",
        "Zero-shot 0.5 is the model's default threshold and flags far too many buildings; 0.67 is the threshold calibrated on Gaza. Retrained uses the city's own threshold (Damascus 0.41, Aleppo 0.555, Raqqa 0.565).",
        "FLAGGED_SHARE columns give the share of buildings within 100 m or 250 m of the school that are flagged, which does not depend on matching the point to one footprint.",
        "Damage flags are model estimates with false positives. Accuracy against UNOSAT is moderate for Aleppo, good for Raqqa and weak for Damascus. There is no ground truth for 2025.",
        "RAG records operational status, not a damage grade: AMBER = structural damage present, RED = non-operational (cause not given), UNKNOWN = no data.",
    ):
        notes.append([line])
    notes.column_dimensions["A"].width = 160
    wb.save(OUT)
    print(f"Wrote {OUT}")
    for code, n in filled.items():
        print(f"  {code}: {n} schools filled")
    print(f"  total {sum(filled.values())} of {ws.max_row - 1} schools; the rest are outside the three study areas")


if __name__ == "__main__":
    main()
