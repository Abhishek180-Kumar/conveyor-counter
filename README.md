# Real-time Conveyor Belt Counter (Guardex AI – Task 1)

From one fixed, off-angle CCTV-style camera this program reports, live:

1. **How many objects have passed** a virtual counting line
2. **The speed of each object** (cm/s)
3. **The speed of the belt** (cm/s), including "STOPPED"

Plain classical computer vision (OpenCV + NumPy + SciPy). **No neural network, no GPU.**
Runs ~60 FPS on a laptop CPU at 640x360, so it fits an edge box.

> `samples/synthetic_demo.mp4` and `output_synthetic_demo/` are a **synthetic test scene** with a
> known answer. They prove the code works; they are **not** the assignment video.
> Record your own real belt and run the same code on it (see `RECORDING_GUIDE.md`).

## Quick start (VS Code)

1. Open this folder in VS Code. Install the *Python* extension.
2. `Terminal > Run Task… > Setup: create venv + install`
3. `Terminal > Run Task… > Run demo + evaluate` (or press F5 and pick *1. Run on synthetic demo*)

Or in a terminal:

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run.py --video samples/synthetic_demo.mp4 --calib samples/synthetic_demo_calib.json --out output_synthetic_demo --show
python tools/evaluate.py --gt samples/synthetic_demo_gt.json --out output_synthetic_demo
```

## Using it on YOUR belt

```bash
python tools/calibrate.py --video my_belt.mp4 --out my_calib.json   # click 4 corners, type cm
python run.py --video my_belt.mp4 --calib my_calib.json --out output_mine --show
```

Outputs in the `--out` folder: `annotated.mp4` (submit this as the demo), `events.csv`
(one row per counted object: time + speed), `belt_speed.csv` (belt speed every frame),
`summary.json` (count, per-frame latency, settings used).

## How it works

| Step | What it does | Why |
|---|---|---|
| Perspective correction | 4 clicked corners -> flat top-down rectangle in cm (homography) | The camera is off-angle; without this, speeds depend on where the object is in the picture |
| Belt speed | Optical flow (Lucas–Kanade) on belt texture, objects masked out, median of points | The median ignores objects and outliers; works on a belt, independent of what is on it |
| Object detection | Distance from the **current frame's median belt colour** (Lab), brightness-normalised, adaptive threshold, morphological opening | Belt is the majority colour. Using the current frame handles light changes. Opening removes ribs/scuffs |
| Touching objects | Seam carving (edges) + watershed; fallback: split a blob that is a whole multiple of a normal item | Objects with no gap would otherwise count as one |
| Tracking | Hungarian matching, position predicted with the measured belt motion; tracks coast if detection is lost | A merged blob or a flicker does not lose or double an object |
| Counting | Count when a confirmed track's centre crosses the line, each ID once | A belt that stops/restarts or jitters cannot count the same object twice |
| Object speed | Least-squares slope of position over the last 0.6 s, in cm | Smooth, not noisy frame-to-frame |
| Stop detection | Belt speed below 0.8 cm/s for 5 frames = STOPPED (hysteresis to restart) | Plant manager sees stops clearly |

## Results on the synthetic scene (ground truth known)

10 objects (12 generated; 2 never reach the line), uneven gaps, 2 touching pairs, belt
15 -> 5 cm/s -> stopped 3 s -> restart, light dips to 65%, noise + blur, off-angle camera.

* Count: 10 / 10. Also 10 / 10 on 8 other random seeds.
* Belt speed: mean error 0.55 cm/s (95th percentile 1.2 cm/s).
* Object speed at the counting line: mean error 0.37 cm/s.
* Stop: 70 of 76 stopped frames flagged (the 6 missed are the 5-frame confirmation delay).
* Latency ~15 ms/frame on a laptop CPU, no GPU.

## Known limits (be honest about these in your write-up)

* Needs a belt colour that differs from the objects. A same-colour object (black box on a
  black belt) would be missed. Fix: fine-tune a tiny detector (YOLO-nano / NanoDet) on your own
  frames and keep the same tracker/counter. I did not do this.
* Belt speed needs some belt texture (ribs, seams, scuffs, marks). On a perfectly plain belt it
  falls back to the median speed of tracked objects (works only while objects are on the belt).
* Splitting touching objects works with a visible seam or equal-sized items. Two identical
  objects with zero visible seam, and different sizes, can still merge. The tracker keeps both
  IDs alive so the count is usually still right, but it is not guaranteed.
* Thin belt features (< 1.5 cm) are ignored on purpose; very small objects need `open_cm` lowered.
* Heavy shadows / glare / a hand in the frame are not handled specially.
* Verified only on a synthetic scene so far. Real footage needs a re-check of `thr`, `line_frac`.

## Tuning (`--config my_config.json`, see `src/conveyor/config.py`)

`thr` (lower = more sensitive), `open_cm`, `min_area_cm2`, `line_frac`, `stop_cm_s`,
`max_missed`. Start by only changing `thr`.

## Project layout

```
run.py                  main program (video/camera -> outputs)
src/conveyor/           geometry, belt speed, detector, tracker, pipeline, overlay, config
tools/calibrate.py      click 4 corners + type cm
tools/make_synthetic.py synthetic test scene with ground truth
tools/evaluate.py       compare results with ground truth
tests/                  pytest
.vscode/                launch + tasks
```
