"""
Staged local run for an Aleppo or Raqqa study box (ALP_BOX, RAQ_BOX), Gaza style: Earth Engine exports 28-band feature rasters, the
model runs locally on them, probability rasters are kept and the feature rasters are deleted. This is damascus_box_run.py with the
city taken from --city; nothing else changes. It is needed because the box's feature rasters (tens of GB for 15 windows x 2-3 orbits x
14-20 tiles) do not fit on scratch together.

The EXPORT is started separately (it submits every task up front; Earth Engine runs them in submission order, window by window):
    screen -dmS exp_alp bash -c 'python3 -u src/data/transfer_cities/pixel_inference/export_feature_rasters_transfer.py --city ALP_BOX 2>&1 | tee export_alp_box.log'

THIS SCRIPT then loops (every --interval seconds), without changing any existing script:
  1. runs download_feature_rasters_transfer.py --city ALP_BOX (downloads finished tiles and deletes them from Drive);
  2. reads the Earth Engine task list for ALP_BOX, per window;
  3. when a window has no running or queued task and every completed tile is on disk, classifies it with each model
     (classify_window from syria_retrain_pixel_inference.py, which is Gaza's local_pixel_inference.py function: all of the city's orbits,
     orbit-averaged by nanmean, Uint8 0-255) and writes
         data/transfer_cities/probability_rasters/ALP_BOX/<window>/qk_*.tif            zero-shot (Gaza model)
         data/transfer_cities/probability_rasters/ALP_BOX_RETRAINED/<window>/qk_*.tif  retrained (east strip)
  4. deletes that window's feature rasters once every probability tile has been written;
  5. stops when every window is done.
A window is never processed while any of its tasks is still queued or running, so orbit averaging never sees a half-arrived tile.
Failed tasks: an Earth Engine error of "no bands" (an orbit with no image in that window; expected, harmless) is accepted. Any other
error (for example Drive full) stops that window and is printed; fix the cause, rerun the export (it only resubmits missing tiles)
and this script carries on. Progress is kept in data/transfer_cities/runs/ALP_BOX/box_run_state.json, so it can be stopped and restarted.

Usage (from the repository root, in the alex environment, preferably in a screen; --city RAQ for Raqqa):
    python3 src/data/transfer_cities/retrain/syria_other/syria_box_run.py --city ALP --status    # look only: nothing downloaded or processed
    python3 src/data/transfer_cities/retrain/syria_other/syria_box_run.py --city ALP             # the loop
    python3 src/data/transfer_cities/retrain/syria_other/syria_box_run.py --city ALP --models zero-shot --keep-features
    python3 src/data/transfer_cities/retrain/syria_other/syria_box_run.py --city RAQ --stale w01:COMPLETED=31   # window re-exported after a hang
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, "/scratch/s1214882/gaza-damage-mapping")

from src.constants import DATA_PATH
from src.data.transfer_cities.constants_transfer import TRANSFER_CITIES
import syria_retrain_pixel_inference as rt
from syria_cities import CITIES, add_city_arg, city_from_argv

CODE = city_from_argv()
rt.set_city(CODE)  # the city's orbits and its retrained model, used by classify_window and load_model below
classify_window, load_model, RETRAINED_MODEL_FP = rt.classify_window, rt.load_model, rt.MODEL_FP
CITY = CITIES[CODE]["box"]
FEAT = DATA_PATH / "transfer_cities" / "feature_rasters" / CITY
PROB_BASE = DATA_PATH / "transfer_cities" / "probability_rasters"
PROB = {"zero-shot": PROB_BASE / CITY, "retrained": PROB_BASE / f"{CITY}_RETRAINED"}
MODEL_FPS = {"zero-shot": DATA_PATH / "runs/rf_s1_2months_50trees_1x1_all7reducers/model.pkl", "retrained": RETRAINED_MODEL_FP}
STATE_FP = DATA_PATH / "transfer_cities" / "runs" / CITY / "box_run_state.json"
DOWNLOAD = "src/data/transfer_cities/pixel_inference/download_feature_rasters_transfer.py"
STATES = {"COMPLETED", "FAILED", "RUNNING", "READY", "CANCELLED", "CANCEL_REQUESTED"}
DESC = re.compile(rf"^{CITY}_(w\d\d)_")


def window_names():
    cfg = TRANSFER_CITIES[CITY]
    periods = [cfg["pre_period"]] + list(cfg["post_periods"])
    return [f"w{i + 1:02d}_{p[0]}_{p[1]}" for i, p in enumerate(periods)]


def ee_status():
    """Per window: Counter of task states, and the ids of the failed tasks."""
    out = subprocess.run(["earthengine", "task", "list"], capture_output=True, text=True, check=True).stdout
    per, failed = defaultdict(Counter), defaultdict(list)
    for line in out.splitlines():
        f = line.split()
        for i in range(2, len(f)):
            if f[i] in STATES:
                m = DESC.match(f[i - 1])
                if m:
                    per[m.group(1)][f[i]] += 1
                    if f[i] == "FAILED":
                        failed[m.group(1)].append(f[0])
                break
    return per, failed


_reasons = {}


def failure_reason(task_id):
    if task_id not in _reasons:
        out = subprocess.run(["earthengine", "task", "info", task_id], capture_output=True, text=True).stdout
        _reasons[task_id] = next((l.split("Error:", 1)[1].strip() for l in out.splitlines() if "Error:" in l), "unknown error")
    return _reasons[task_id]


def local_tiles(window):
    return sorted((FEAT / window).glob("orbit*/qk_*.tif"))


def load_state():
    return json.loads(STATE_FP.read_text()) if STATE_FP.exists() else {}


def save_state(state):
    STATE_FP.parent.mkdir(parents=True, exist_ok=True)
    STATE_FP.write_text(json.dumps(state, indent=1))


def process_window(window, classifiers, keep):
    for name, clf in classifiers.items():
        print(f"    classifying {window} with the {name} model")
        classify_window(window, clf, FEAT, PROB[name])
    tile_ids = {p.stem for p in local_tiles(window)}
    for name in classifiers:
        n_out = len(list((PROB[name] / window).glob("qk_*.tif")))
        if n_out < len(tile_ids):
            raise RuntimeError(f"{window}: {name} wrote {n_out} probability tiles for {len(tile_ids)} feature tiles; features kept")
    if not keep:
        shutil.rmtree(FEAT / window)
        print(f"    deleted the feature rasters of {window}")


def main():
    ap = add_city_arg(argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0]))
    ap.add_argument("--models", nargs="+", choices=list(MODEL_FPS), default=list(MODEL_FPS))
    ap.add_argument("--keep-features", action="store_true", help="do not delete the feature rasters after inference")
    ap.add_argument("--status", action="store_true", help="print the state of every window once and stop; downloads and processes nothing")
    ap.add_argument("--interval", type=int, default=120, help="seconds between passes")
    ap.add_argument("--stale", nargs="*", default=[], metavar="wNN:STATE=N",
                    help="for a window whose tiles were re-exported: ignore N old tasks in STATE, e.g. w01:COMPLETED=31 or w02:FAILED=11 "
                         "(Earth Engine keeps the old tasks in its list, so they are counted twice)")
    a = ap.parse_args()
    windows, classifiers = window_names(), {}
    stale = {}
    for item in a.stale:
        w, rest = item.split(":")
        st, n = rest.split("=")
        stale[(w, st.upper())] = int(n)
    for m in a.models:
        if not MODEL_FPS[m].exists():
            sys.exit(f"Model file not found for {m}: {MODEL_FPS[m]}")

    while True:
        if not a.status:
            subprocess.run([sys.executable, DOWNLOAD, "--city", CITY])
        per, failed = ee_status()
        state = load_state()
        print(f"\n=== {time.strftime('%F %T')}  windows done: {sum(v in ('done', 'empty') for v in state.values())}/{len(windows)} ===")
        for w in windows:
            wid, c = w[:3], Counter(per.get(w[:3], Counter()))
            for (sw, st), k in stale.items():
                if sw == wid:
                    c[st] = max(0, c[st] - k)
            n, active, ok, bad = sum(c.values()), c["RUNNING"] + c["READY"] + c["CANCEL_REQUESTED"], c["COMPLETED"], c["FAILED"]
            local = len(local_tiles(w))
            line = f"  {w}  tasks {n:>3} (completed {ok}, running {c['RUNNING']}, queued {c['READY']}, failed {bad})  on disk {local:>3}"
            if state.get(w) in ("done", "empty"):
                print(f"{line}  -> {state[w]}")
                continue
            if n == 0:
                print(f"{line}  -> waiting: no tasks submitted yet")
            elif active:
                print(f"{line}  -> exporting")
            elif local < ok:
                print(f"{line}  -> waiting for downloads")
            else:
                reasons = {failure_reason(t) for t in failed[wid][:bad]}
                other = sorted(r for r in reasons if "no bands" not in r.lower())
                if other:
                    print(f"{line}  -> BLOCKED by failed tasks: {other[:2]}. Fix the cause and rerun the export for this window.")
                elif a.status:
                    print(f"{line}  -> ready to process")
                elif local == 0:
                    state[w] = "empty"
                    save_state(state)
                    print(f"{line}  -> no feature tiles at all (all tasks failed with 'no bands')")
                else:
                    print(f"{line}  -> complete: processing")
                    for name in a.models:
                        if name not in classifiers:
                            classifiers[name] = load_model(MODEL_FPS[name])
                    process_window(w, {m: classifiers[m] for m in a.models}, a.keep_features)
                    state[w] = "done"
                    save_state(state)
        if a.status:
            return
        if all(state.get(w) in ("done", "empty") for w in windows):
            print("\nAll windows processed.")
            return
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
