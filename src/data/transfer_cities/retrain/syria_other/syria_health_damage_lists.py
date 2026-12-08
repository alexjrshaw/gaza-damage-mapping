"""
List the health facilities city by city with the damage flag of the nearest footprint under each model. Same layout as syria_schools_rag_lists.py.

Reads the <box_dir>_health_damage.csv files that syria_health_damage.py wrote. Nothing is recomputed. Writes one Excel workbook with a sheet per
city; each row is a health facility inside the study area (including those with no footprint within 25 m, whose flags are blank). 1 = the facility's
footprint is flagged damaged by that model, 0 = not flagged. Sorted by amenity (hospital, clinic, doctors, others), then flagged facilities first.
"shp_record" is the facility's record number in Health_filtered.shp. There is no independent damage data for these facilities: the flags are estimates.

Usage (repository root, alex environment):
    python3 src/data/transfer_cities/retrain/syria_other/syria_health_damage_lists.py
Output:
    data/transfer_cities/pixel_postprocessing/syria_health_flagged_by_model.xlsx
"""
import sys

import pandas as pd

sys.path.insert(0, "/scratch/s1214882/gaza-damage-mapping")

from src.constants import DATA_PATH

PP = DATA_PATH / "transfer_cities" / "pixel_postprocessing"
CITIES = (("Damascus", "DAM_BOX", "dam_box", "0.41"), ("Aleppo", "ALP_BOX", "alp_box", "0.555"), ("Raqqa", "RAQ_BOX", "raq_box", "0.565"))
ORDER = {"hospital": 0, "clinic": 1, "doctors": 2}
INFO = ["shp_record", "amenity", "name", "name_en", "healthcare", "osm_id", "footprint_within_25m", "point_inside_footprint", "dist_m"]


def main():
    out = PP / "syria_health_flagged_by_model.xlsx"
    with pd.ExcelWriter(out, engine="openpyxl") as xl:
        for city, box, box_dir, thr in CITIES:
            d = pd.read_csv(PP / box / f"{box_dir}_health_damage.csv")
            names = {"damaged_zs_t050": "zero-shot 0.5", "damaged_zs_t067": "zero-shot 0.67"}
            rt = [c for c in d.columns if c.startswith("damaged_rt_")][0]
            names[rt] = f"retrained {thr}"
            d = d.rename(columns=names)
            flags = list(names.values())
            for f in flags + ["point_inside_footprint"]:
                d[f] = d[f].astype("Int64")
            d["dist_m"] = d["dist_m"].round(1)
            info = [c for c in INFO if c in d.columns]
            d["_g"] = d["amenity"].map(ORDER).fillna(3)
            d["_n"] = d[flags].fillna(0).sum(axis=1)
            d = d.sort_values(["_g", "_n", "name"], ascending=[True, False, True])
            d[info + flags].to_excel(xl, sheet_name=city, index=False)
            ws = xl.sheets[city]
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for col, w in zip("ABCDEFGHI", (10, 12, 34, 34, 14, 14, 12, 12, 8)):
                ws.column_dimensions[col].width = w
            m = d[d["footprint_within_25m"] == 1]
            print(f"\n{city}: {len(d)} facilities, {len(m)} with a footprint; flagged by amenity (zero-shot 0.5 / zero-shot 0.67 / retrained {thr})")
            print(m.groupby("amenity")[flags].sum().to_string())
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
