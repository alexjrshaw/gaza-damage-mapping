"""
List the schools of the RAG list that have a building footprint (within 25 m), city by city, with the damage flag of that footprint under each model.

Reads the <box_dir>_schools_rag.csv files that syria_schools_rag.py wrote. Nothing is recomputed. Writes one Excel workbook with a sheet per
city; each row is a school with a footprint, 1 = its footprint is flagged damaged by that model, 0 = not flagged. Sorted by group
(GREEN, AMBER, RED, UNKNOWN), then flagged schools first. "row" is the school's row number in school_RAG_list.xlsx.

Usage (repository root, alex environment):
    python3 src/data/transfer_cities/retrain/syria_other/syria_schools_rag_lists.py
Output:
    data/transfer_cities/pixel_postprocessing/syria_schools_flagged_by_model.xlsx
"""
import sys

import pandas as pd

sys.path.insert(0, "/scratch/s1214882/gaza-damage-mapping")

from src.constants import DATA_PATH

PP = DATA_PATH / "transfer_cities" / "pixel_postprocessing"
CITIES = (("Damascus", "DAM_BOX", "dam_box", "0.41"), ("Aleppo", "ALP_BOX", "alp_box", "0.555"), ("Raqqa", "RAQ_BOX", "raq_box", "0.565"))
ORDER = {"GREEN": 0, "AMBER": 1, "RED": 2, "UNKNOWN": 3}
INFO = ["row", "RAG", "NAME_AR", "DISTRICT", "SUB_DIST", "LOCATION", "CLASS", "RAG_DESC", "dist_m"]


def main():
    out = PP / "syria_schools_flagged_by_model.xlsx"
    with pd.ExcelWriter(out, engine="openpyxl") as xl:
        for city, box, box_dir, thr in CITIES:
            d = pd.read_csv(PP / box / f"{box_dir}_schools_rag.csv")
            d = d[d["footprint_within_25m"] == 1].copy()
            names = {"damaged_zs_t050": "zero-shot 0.5", "damaged_zs_t067": "zero-shot 0.67"}
            rt = [c for c in d.columns if c.startswith("damaged_rt_")][0]
            names[rt] = f"retrained {thr}"
            d = d.rename(columns=names)
            flags = list(names.values())
            for f in flags:
                d[f] = d[f].astype(int)
            d["dist_m"] = d["dist_m"].round(1)
            d["_g"] = d["RAG"].map(ORDER)
            d["_n"] = d[flags].sum(axis=1)
            d = d.sort_values(["_g", "_n", "NAME_AR"], ascending=[True, False, True])
            d[INFO + flags].to_excel(xl, sheet_name=city, index=False)
            ws = xl.sheets[city]
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for col, w in zip("ABCDEFGHI", (7, 10, 28, 16, 16, 18, 12, 60, 8)):
                ws.column_dimensions[col].width = w
            print(f"\n{city}: {len(d)} schools with a footprint; flagged by group (zero-shot 0.5 / zero-shot 0.67 / retrained {thr})")
            print(d.groupby("RAG")[flags].sum().reindex([g for g in ORDER if g in set(d["RAG"])]).to_string())
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
