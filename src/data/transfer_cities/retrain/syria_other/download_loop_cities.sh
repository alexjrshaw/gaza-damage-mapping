#!/usr/bin/env bash
# Endless download-and-delete loop for the feature rasters of the cities given as arguments. The same loop as download_loop.sh
# (Damascus), with the city keys taken from the command line. Run it inside the alex environment, from the repository root:
#   screen -dmS dl_syria bash download_loop_cities.sh ALP_CITY RAQ_CITY
# Stop it with:  screen -S dl_syria -X quit
cd "$(dirname "$0")" || exit 1
if [ "$#" -eq 0 ]; then
  echo "usage: bash download_loop_cities.sh CITY_KEY [CITY_KEY ...]   e.g. ALP_CITY RAQ_CITY" | tee -a download_loop_cities.log
  exit 1
fi
if ! python3 -c "import omegaconf" 2>/dev/null; then
  echo "omegaconf is missing: this shell does not have the alex environment active. Stopping." | tee -a download_loop_cities.log
  exit 1
fi
while true; do
  for c in "$@"; do
    echo "=== $(date '+%F %T') $c ===" | tee -a download_loop_cities.log
    python3 src/data/transfer_cities/pixel_inference/download_feature_rasters_transfer.py --city "$c" 2>&1 | tee -a download_loop_cities.log
  done
  sleep 60
done
