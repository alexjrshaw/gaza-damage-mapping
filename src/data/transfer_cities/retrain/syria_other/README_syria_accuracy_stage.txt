ALEPPO AND RAQQA (SYRIA-WIDE RUN) - ACCURACY STAGE
===================================================
Same steps, in the same order, as README_damascus_next_steps.txt. Keys: ALP_CITY, ALP_CITY_TEST, ALP_CITY_RETRAINED_TEST (and the RAQ_ equivalents).
The dissertation's "ALP" and "RAQ" entries are not touched: their rasters, probabilities and results sit under their own keys.

SETUP (once)
  Save these files in src/data/transfer_cities/retrain/syria/ (all in the same folder; they import each other):
      syria_cities.py   build_syria_training_table.py   main_local_syria_retrain.py   syria_retrain_pixel_inference.py
      syria_optimal_threshold.py   syria_zero_shot_sweep.py   syria_zero_shot_no_baseline_window.py   syria_no_baseline_window_comparison.py
  Paste constants_syria_retrained_addendum.py at the END of src/data/transfer_cities/constants_transfer.py.
  Needs: the ALP_CITY and RAQ_CITY feature rasters fully downloaded (data/transfer_cities/feature_rasters/ALP_CITY and /RAQ_CITY).

Run from /scratch/s1214882/gaza-damage-mapping, once per city (ALP shown; repeat with RAQ / RAQ_CITY):

 ZERO-SHOT (Gaza model, no retraining)
  1. python3 src/data/transfer_cities/pixel_inference/pixel_inference_transfer.py --city ALP_CITY
  2. ln -s ALP_CITY data/transfer_cities/probability_rasters/ALP_CITY_TEST     # the test uses the ALP_CITY rasters, west-strip labels only
  3. python3 src/data/transfer_cities/pixel_inference/evaluate_pixel_transfer.py --city ALP_CITY_TEST

 RETRAINED (east strip)
  4. python3 src/data/transfer_cities/retrain/syria/build_syria_training_table.py --city ALP
  5. python3 src/data/transfer_cities/retrain/syria/main_local_syria_retrain.py --city ALP
  6. python3 src/data/transfer_cities/retrain/syria/syria_retrain_pixel_inference.py --city ALP
  7. python3 src/data/transfer_cities/pixel_inference/evaluate_pixel_transfer.py --city ALP_CITY_RETRAINED_TEST

 THRESHOLDS (both models, both cities)
  8. python3 src/data/transfer_cities/retrain/syria/syria_optimal_threshold.py 2>&1 | tee syria_optimal_threshold.log

 BASELINE-WINDOW CHECK (diagnostic, as Damascus)
  9. python3 src/data/transfer_cities/retrain/syria/syria_zero_shot_sweep.py 2>&1 | tee sweep_zero_shot_syria.log
 10. python3 src/data/transfer_cities/retrain/syria/syria_zero_shot_no_baseline_window.py 2>&1 | tee sweep_no_baseline_window_syria.log
 11. python3 src/data/transfer_cities/retrain/syria/syria_zero_shot_no_baseline_window.py --model retrained 2>&1 | tee sweep_no_baseline_window_syria_retrained.log
 12. python3 src/data/transfer_cities/retrain/syria/syria_no_baseline_window_comparison.py 2>&1 | tee comparison_no_baseline_window_syria.log
  (steps 8-12 take --city ALP or --city RAQ for one city; the default is both, so run them once both cities have finished steps 1-7)

Notes
 - Step 1 reads the orbits from the ALP_CITY entry ([116, 14, 21]; RAQ_CITY [116, 123]); step 6 reads the same list.
 - Train = east strip (22.2% of the labels), test = west strip (77.8%), the Damascus ratio. Label 0: windows T0, t1, t2; label 1: t6 (Aleppo) or t13 (Raqqa).
 - These scripts have only been syntax-checked. Run each step on the real files and send the output of any step that fails.
