"""
Write one GeoPackage per city with the building polygons and their damage flags, for mapping in ArcGIS Pro. Works for Damascus, Aleppo
and Raqqa (--city DAM, ALP, RAQ). Nothing is recomputed: it joins the buildings file to the buildings_damage_tNNN.parquet files that
the classify step already wrote.

Layer "buildings" (EPSG:4326), one row per building of at least 50 m2 inside the study box:
    building_id, adm1_name, area_m2
    damaged_zs_t050, damaged_zs_t067   0/1 flag, zero-shot (Gaza) model at t = 0.5 and 0.67
    damaged_rt_tNNN                    0/1 flag, retrained model at its own threshold (Damascus 0.41, Aleppo 0.555, Raqqa 0.565)
    max_post_zs, max_post_rt           the highest score (0-255) in the post windows (w04-w15) of each model
The flags are Equation 3 over w04-w15, so a flagged building is damaged at any time up to the end of 2025 (window w15, 2025-10-06 to
2025-12-05); they do not say when. 

Usage (repository root, alex environment):
    python3 src/data/transfer_cities/retrain/syria_other/make_damage_geopackage.py --city DAM
    python3 src/data/transfer_cities/retrain/syria_other/make_damage_geopackage.py --city ALP
    python3 src/data/transfer_cities/retrain/syria_other/make_damage_geopackage.py --city RAQ
Output: data/transfer_cities/pixel_postprocessing/<DAM_BOX|ALP_BOX|RAQ_BOX>/<dam_box|alp_box|raq_box>_damage.gpkg
"""
import argparse
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd
import shapely

sys.path.insert(0, "/scratch/s1214882/gaza-damage-mapping")

from src.constants import DATA_PATH
from syria_cities import CITIES, threshold_tag

PP = DATA_PATH / "transfer_cities" / "pixel_postprocessing"
CITY_SETTINGS = {  # box key, box folder, buildings file, retrained threshold
    "DAM": ("DAM_BOX", "dam_box", "damascus_buildings.parquet", 0.41),
    **{c: (v["box"], v["box_dir"], f"{v['box_dir']}_buildings.parquet", v["retrained_threshold"]) for c, v in CITIES.items()},
}


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    ap.add_argument("--city", choices=sorted(CITY_SETTINGS), required=True)
    a = ap.parse_args()
    box, box_dir, bfile, rt = CITY_SETTINGS[a.city]

    b = pd.read_parquet(DATA_PATH / "transfer_cities" / box_dir / bfile).set_index("building_id")
    gdf = gpd.GeoDataFrame(
        b[["adm1_name", "area_m2"]].copy(), geometry=shapely.from_wkb(b["geometry_wkb"].apply(bytes).to_numpy()), crs=4326
    )
    gdf = gdf[gdf["area_m2"] >= 50]  # as Gaza's load_buildings()
    print(f"{a.city}: {len(gdf):,} buildings of at least 50 m2")

    cases = [("zs_t050", box, 0.5), ("zs_t067", box, 0.67), (f"rt_{threshold_tag(rt)}", f"{box}_RETRAINED", rt)]
    for name, folder, t in cases:
        fp = PP / folder / f"buildings_damage_{threshold_tag(t)}.parquet"
        d = pd.read_parquet(fp, columns=["damaged", "max_post"])
        missing = gdf.index.difference(d.index)
        if len(missing):
            sys.exit(f"{fp}: {len(missing):,} buildings of the buildings file are not in it, so these are not the same buildings")
        gdf[f"damaged_{name}"] = d["damaged"].reindex(gdf.index).astype(int)
        if name.startswith("zs") and "max_post_zs" not in gdf:
            gdf["max_post_zs"] = d["max_post"].reindex(gdf.index)
        if name.startswith("rt"):
            gdf["max_post_rt"] = d["max_post"].reindex(gdf.index)
        n = int(gdf[f"damaged_{name}"].sum())
        print(f"  damaged_{name}: {n:,} of {len(gdf):,} ({n / len(gdf) * 100:.1f}%)")

    out = PP / box / f"{box_dir}_damage.gpkg"
    out.unlink(missing_ok=True)
    gdf.reset_index().to_file(out, layer="buildings", driver="GPKG")
    print(f"\nWrote {out} ({out.stat().st_size / 1e6:.0f} MB), layer 'buildings'")
    print("Copy it to your PC, then use arcgis_show_damage.py in the ArcGIS Pro Python window.")


if __name__ == "__main__":
    main()
