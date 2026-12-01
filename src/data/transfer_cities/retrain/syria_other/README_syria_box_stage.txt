ALEPPO AND RAQQA (SYRIA-WIDE RUN) - BOX STAGE
==============================================
Dense inference over each city's study box, building-level damage (Equation 3), neighbourhood tables, model comparison. Same steps as Damascus.
Boxes: ALP_BOX (whole-city square, 788 km2, 20 z12 tiles) and RAQ_BOX (Damascus-area square, 476 km2, 14 tiles). Windows w01-w15 (T0, t1-t14); w15 is
late 2025. Orbits: ALP [116, 14, 21], RAQ [116, 123]. Zero-shot model = Gaza's; retrained model = the east-strip model from the accuracy stage.

SETUP (once)
  1. Put all of these in src/data/transfer_cities/retrain/syria_other/ (next to the accuracy-stage scripts), REPLACING syria_cities.py with the new one
     (it has the box settings added; the accuracy-stage scripts keep working):
         syria_cities.py  syria_box_run.py  syria_prepare_buildings.py  syria_pixel_postprocessing.py
         syria_classify_building_damage.py  syria_compare_models_by_area.py  syria_compare_models_by_building.py
  2. Retrained models must exist: data/transfer_cities/runs/ALP_CITY_retrained/model.pkl and .../RAQ_CITY_retrained/model.pkl (accuracy stage, step 5).

A. BUILDING FOOTPRINTS (Overture, with polygons) - login node, from the repository root
     python -m src.syria.footprint_tiles download --bbox 37.02,36.08,37.35,36.35 --extra-columns geometry --out data/syria/footprints/overture_buildings_geom_alp_box.parquet
     python -m src.syria.footprint_tiles download --bbox 38.88,35.85,39.13,36.06 --extra-columns geometry --out data/syria/footprints/overture_buildings_geom_raq_box.parquet
     python3 src/data/transfer_cities/retrain/syria_other/syria_prepare_buildings.py --city ALP
     python3 src/data/transfer_cities/retrain/syria_other/syria_prepare_buildings.py --city RAQ
   -> data/transfer_cities/alp_box/alp_box_buildings.parquet and raq_box/raq_box_buildings.parquet. Check the building counts it prints.

B. BOX EXPORTS AND THE STAGED RUNNER (can run while A is done; ALP first, then RAQ)
     screen -dmS exp_alp bash -c 'python3 -u src/data/transfer_cities/pixel_inference/export_feature_rasters_transfer.py --city ALP_BOX 2>&1 | tee export_alp_box.log'
     screen -dmS exp_raq bash -c 'python3 -u src/data/transfer_cities/pixel_inference/export_feature_rasters_transfer.py --city RAQ_BOX 2>&1 | tee export_raq_box.log'
   Each submits every task up front (the grid upload comes first and takes a while); Earth Engine runs them window by window.
   Then one runner per city, each in its own screen:
     screen -dmS box_alp bash -c 'python3 -u src/data/transfer_cities/retrain/syria_other/syria_box_run.py --city ALP 2>&1 | tee box_run_alp.log'
     screen -dmS box_raq bash -c 'python3 -u src/data/transfer_cities/retrain/syria_other/syria_box_run.py --city RAQ 2>&1 | tee box_run_raq.log'
   Look at progress without touching anything:   python3 src/data/transfer_cities/retrain/syria_other/syria_box_run.py --city ALP --status
   Each runner downloads finished tiles (and deletes them from Drive), classifies a window with BOTH models once all its tasks have finished, deletes that
   window's feature rasters, and stops when all 15 windows are done. It can be stopped and restarted. A task stuck RUNNING for far longer than the others:
   cancel it (earthengine task cancel ID) and rerun the export with --windows wNN (it only resubmits missing tiles).
   Output: data/transfer_cities/probability_rasters/ALP_BOX and ALP_BOX_RETRAINED (same for RAQ_BOX).

C. POSTPROCESSING AND BUILDING DAMAGE (once all 15 windows of a city are done)
     python3 src/data/transfer_cities/retrain/syria_other/syria_pixel_postprocessing.py --city ALP --model zero-shot
     python3 src/data/transfer_cities/retrain/syria_other/syria_pixel_postprocessing.py --city ALP --model retrained
     python3 src/data/transfer_cities/retrain/syria_other/syria_classify_building_damage.py --city ALP --model zero-shot
     python3 src/data/transfer_cities/retrain/syria_other/syria_classify_building_damage.py --city ALP --model retrained --thresholds 0.555
   Raqqa: the same with --city RAQ, and --thresholds 0.565 for the retrained model.
   Zero-shot is counted at 0.5 and 0.67 (as Damascus); the retrained model at its own 90%-precision threshold (ALP 0.555, RAQ 0.565).
   The Aleppo box is about 1.65 x the Damascus box, so the postprocessing needs more memory; run it on a compute node if the login node kills it.
   Output: data/transfer_cities/pixel_postprocessing/<ALP_BOX|ALP_BOX_RETRAINED>/buildings_damage_t050 / t067 / t055.parquet (RAQ: t056).

D. NEIGHBOURHOOD TABLES (damage_by_area.py, as Damascus; Aleppo shown, t050 / t067 for ALP_BOX and t055 for ALP_BOX_RETRAINED)
     PP=data/transfer_cities/pixel_postprocessing
     GDB=src/syria/data/raw/syr_admin_boundaries.gdb/syr_admin_boundaries.gdb
     python3 src/syria/damage_by_area.py --classified $PP/ALP_BOX/buildings_damage_t050.parquet --areas $GDB --admin1-layer syr_admin1 --admin1-where admin1Name_en=Aleppo --neigh-layer syr_neighborhoods --neigh-name-field neighborhoodname_en --out $PP/ALP_BOX/damage_by_area_t050.csv
     (repeat for ALP_BOX t067 and ALP_BOX_RETRAINED t055)
   Raqqa: --admin1-where admin1Name_en=Ar-Raqqa and the RAQ_BOX folders (retrained t056). If a governorate name is not found, the script prints the valid
   values; use the right one.

E. COMPARE THE MODELS
     python3 src/data/transfer_cities/retrain/syria_other/syria_compare_models_by_area.py --city ALP
     python3 src/data/transfer_cities/retrain/syria_other/syria_compare_models_by_building.py --city ALP
     (and --city RAQ)

Notes
 - Only syntax-checked so far, not run on real data. Run one step at a time and send the output of any step that fails.
 - Window w15 (2025-10-06 to 2025-12-05) is the late-2025 assessment; the damage count is cumulative to the end of 2025 (post windows w04-w15).
 - There is no UNOSAT data for 2025, so the late-2025 result has no accuracy test of its own; accuracy rests on the t6 (Aleppo) and t13 (Raqqa) tests.
