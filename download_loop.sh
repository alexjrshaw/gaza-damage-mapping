#!/usr/bin/env bash
# Endless download-and-delete loop for the Damascus feature rasters (DAM and DAM2). Run it inside the alex environment:
#   screen -dmS dl bash download_loop.sh        (from a shell where (alex) is active; screen inherits the environment)
# Stop it with:  screen -S dl -X quit
cd "$(dirname "$0")" || exit 1
if ! python3 -c "import omegaconf" 2>/dev/null; then
  echo "omegaconf is missing: this shell does not have the alex environment active. Stopping." | tee -a download_loop.log
  exit 1
fi
while true; do
  for c in DAM DAM2; do
    echo "=== $(date '+%F %T') $c ===" | tee -a download_loop.log
    python3 src/data/transfer_cities/pixel_inference/download_feature_rasters_transfer.py --city "$c" 2>&1 | tee -a download_loop.log
  done
  sleep 60
done
