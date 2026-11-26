DAMASCUS - NEXT STEPS AFTER THE FEATURE RASTERS ARE DOWNLOADED
==============================================================
Save in src/data/transfer_cities/retrain/ (next to the Mosul retrain scripts):
    build_damascus_training_table.py
    main_local_damascus_retrain.py
    damascus_retrain_pixel_inference.py
    damascus_optimal_threshold.py
Paste constants_damascus_addendum.py at the END of src/data/transfer_cities/constants_transfer.py
(after the DAM / DAM_TRAIN_AOI7 / DAM_TEST_AOI1_9 / DAM2 block).

Run from /scratch/s1214882/gaza-damage-mapping, with the DAM and DAM2 feature rasters downloaded
(data/transfer_cities/feature_rasters/DAM and /DAM2), in this order:

 ZERO-SHOT (Gaza model, no retraining)
  1. python3 src/data/transfer_cities/pixel_inference/pixel_inference_transfer.py --city DAM
  2. python3 src/data/transfer_cities/pixel_inference/pixel_inference_transfer.py --city DAM2
  3. ln -s DAM data/transfer_cities/probability_rasters/DAM_TEST_AOI1_9      # Test A uses the DAM rasters, AOIs 1 and 9 labels only
  4. python3 src/data/transfer_cities/pixel_inference/evaluate_pixel_transfer.py --city DAM_TEST_AOI1_9
  5. python3 src/data/transfer_cities/pixel_inference/evaluate_pixel_transfer.py --city DAM2

 RETRAINED (AOI 7)
  6. python3 src/data/transfer_cities/retrain/build_damascus_training_table.py
  7. python3 src/data/transfer_cities/retrain/main_local_damascus_retrain.py
  8. python3 src/data/transfer_cities/retrain/damascus_retrain_pixel_inference.py --target dam
  9. python3 src/data/transfer_cities/retrain/damascus_retrain_pixel_inference.py --target dam2
 10. python3 src/data/transfer_cities/pixel_inference/evaluate_pixel_transfer.py --city DAM_RETRAINED_TEST_AOI1_9
 11. python3 src/data/transfer_cities/pixel_inference/evaluate_pixel_transfer.py --city DAM2_RETRAINED

 THRESHOLDS (all four cases)
 12. python3 src/data/transfer_cities/retrain/damascus_optimal_threshold.py

Notes
 - pixel_inference_transfer.py reads the city's orbits from TRANSFER_CITIES (DAM_ORBITS = [14, 21, 87]).
 - Step 3 is the same trick as the Mosul note (symlink the probability folder to the name of the label entry).
 - build_damascus_training_table.py replaces the earlier extraction step whose script is no longer in src/
   (it read the 28 bands from the DAM feature rasters at each point). Use the original extractor instead if you have it.
 - These scripts have not yet been run on real data (they were only checked on a small synthetic example before the decision
   not to test on made-up data). Run each step on the real files and send the output of any step that fails.