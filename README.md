# Real-time Conveyor Belt Counter

Counts objects on a moving belt, measures each object's speed, and reports the belt speed (including "STOPPED"), from a single fixed, off-angle CCTV-style camera.

Built for the Guardex AI Computer Vision assignment (Task 1). Classical computer vision only: OpenCV, NumPy and SciPy. No neural network and no GPU, so it is meant to run on an edge box.

![Live overlay](docs/overlay_running.jpg)

## What it reports

| Output | How it is shown |
|---|---|
| Objects that passed the counting line | `TOTAL COUNT` on screen, `events.csv` |
| Speed of each object | Label on each tracked object, `events.csv` |
| Belt speed | `BELT SPEED` on screen, `belt_speed.csv` (every frame) |
| Belt state | `STATUS: RUNNING` or `STATUS: STOPPED` |

## Overlay colour guide

| Colour | Meaning |
|---|---|
| Cyan | Tracked, not yet counted |
| Green | Counted (each ID is counted once) |
| Orange | Coasting: detection missed for a moment, tracker keeps predicting |

## Demo

- **Real belt footage (assignment video):** `output_mine/annotated.mp4` <<FILL: replace with your own recording>>
- **Synthetic test scene (for testing only):** `output_synthetic_demo/annotated.mp4`

## Setup

Tested with Python 3.13 on Windows (Git Bash, VS Code).

```bash
python -m venv .venv
source .venv/Scripts/activate        # Windows Git Bash
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run on the synthetic test scene

```bash
python run.py --video samples/synthetic_demo.mp4 --calib samples/synthetic_demo_calib.json --out output_synthetic_demo --show
python tools/evaluate.py --gt samples/synthetic_demo_gt.json --out output_synthetic_demo
```

## Run on your own belt

1. Record 1.5 to 3 minutes at 720p or lower, from a fixed, slightly off-angle position. See `RECORDING_GUIDE.md`.
2. Measure a known belt section (width and length in cm) with a ruler.
3. Calibrate by clicking the 4 corners of that section, in this order: top-left, top-right, bottom-right, bottom-left. Then type the width and length.

```bash
python tools/calibrate.py --video my_belt.mp4 --out my_calib.json
```

4. Run:

```bash
python run.py --video my_belt.mp4 --calib my_calib.json --out output_mine --show
```

Press `q` to quit the window. Do not use Ctrl+C.

### Output files (in the `--out` folder)

- `annotated.mp4`: video with the overlay
- `events.csv`: one row per counted object (count number, track ID, time, speed)
- `belt_speed.csv`: belt speed and state for every frame
- `summary.json`: total count, per-frame latency, and the settings used

## How it works

| Step | What it does | Why |
|---|---|---|
| Perspective correction | The 4 clicked corners become a flat top-down rectangle in real units (homography) | The camera is off-angle. Without this, speed depends on where the object sits in the picture |
| Belt speed | Lucas-Kanade optical flow on belt texture, with object pixels masked out, then the median of the flow vectors | The median ignores objects and outliers |
| Object detection | Colour distance from the current frame's median belt colour (Lab), brightness-normalised, with an adaptive threshold and morphological opening | The belt is the majority colour. Using the current frame's median handles lighting changes. Opening removes small scuffs and ribs |
| Touching objects | Seam detection plus watershed. Fallback: split a blob that is a whole multiple of a normal object size | Objects with no gap would otherwise count as one |
| Tracking | Hungarian matching. Predictions use the measured belt motion. A track keeps coasting when detection is lost | A merged blob or a one-frame flicker does not lose or duplicate an object |
| Counting | Count when a confirmed track's centre crosses the line, once per ID | A belt that stops and restarts, or jitters, cannot count the same object twice |
| Object speed | Least-squares slope of position over the last 0.6 s | Smooth, not frame-to-frame noise |
| Stop detection | Belt speed below 0.8 cm/s for 5 frames = STOPPED, with hysteresis for restart | A stop is clear on screen and does not flicker |

## Results

### Synthetic test scene (ground truth known)

The scene has 10 counted objects, uneven gaps, 2 touching pairs, a belt that slows from 15 to 5 cm/s, a 3-second stop, a light dip to 65%, noise, blur and an off-angle camera.

| Metric | Result |
|---|---|
| Count | 10 / 10 (also 10 / 10 on 8 other random seeds) |
| Belt speed error | mean 0.55 cm/s, 95th percentile 1.2 cm/s |
| Object speed error (at counting line) | mean 0.37 cm/s |
| Stop detection | 70 of 76 stopped frames flagged (the 6 misses are the 5-frame confirmation delay) |
| Latency | ~15 ms per frame on a laptop CPU, no GPU |

### Real belt footage

| Metric | Value |
|---|---|
| Hand count (ground truth) | <<FILL>> |
| System count | <<FILL from summary.json>> |
| Count error | <<FILL>> |
| Belt speed (running, measured vs belt marks) | <<FILL>> |
| Object speed error | <<FILL>> |
| Latency, mean / p95 | <<FILL from summary.json>> |

Note on the overlay screenshot: the on-screen FPS in that recording was 7.5 to 10. Latency on the real footage is reported from `summary.json`, not from the overlay.

## Known limits

- **Colour contrast is required.** An object that is the same colour as the belt (for example a black box on a black belt) will be missed. The fix would be a small detector such as YOLO-nano or NanoDet, fine-tuned on your own frames. This is not implemented.
- **Belt speed needs texture.** Ribs, seams, scuffs or marks on the belt are needed. On a plain belt the code falls back to the median speed of tracked objects, which only works while objects are on the belt.
- **Touching objects.** Splitting works when there is a visible seam or the objects are the same size. Two identical objects with no visible seam can still merge. The tracker keeps both IDs alive, so the count is usually right, but this is not guaranteed.
- **Small objects.** Features thinner than about 1.5 cm are ignored on purpose. Very small objects need `open_cm` lowered.
- **Shadows, glare, hands.** Not handled specially. A hand in the frame can be counted as an object.
- **Settings are scene-specific.** `thr` and `line_frac` were set on the synthetic scene. Real footage needs them checked.
- **Units.** Speeds are computed in cm from the calibration. Check the unit shown on the overlay matches the one in `events.csv` and `belt_speed.csv`.

## Tuning

Use `--config my_config.json` (see `src/conveyor/config.py`). The main parameters are `thr` (lower = more sensitive), `open_cm`, `min_area_cm2`, `line_frac`, `stop_cm_s` and `max_missed`. Start by changing only `thr`:

```bash
python run.py --video my_belt.mp4 --calib my_calib.json --thr 12 --out output_mine --show
```

## Project layout

```
run.py                   main program (video or camera in, outputs out)
src/conveyor/            geometry, belt speed, detector, tracker, pipeline, overlay, config
tools/calibrate.py       click 4 corners and type width and length
tools/make_synthetic.py  synthetic test scene with ground truth
tools/evaluate.py        compare results with ground truth
tests/                   pytest tests
docs/                    screenshots used in this README
.vscode/                 launch configurations and tasks
```

## Limitations of this submission

This was built and tested on a synthetic scene. Real-footage results are in the table above and are filled in from my own recording.
