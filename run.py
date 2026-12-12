"""Run the conveyor counter on a video file or a camera.

Examples
  python run.py --video samples/synthetic_demo.mp4 --calib samples/synthetic_demo_calib.json
  python run.py --video my_belt.mp4 --calib my_calib.json --show
  python run.py --camera 0 --calib my_calib.json --show
"""
import argparse
import csv
import json
import os
import sys
import time
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from conveyor import Config, ConveyorCounter, load_calibration  # noqa: E402
from conveyor.overlay import draw  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video")
    ap.add_argument("--camera", type=int)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--config", help="optional JSON with Config overrides")
    ap.add_argument("--out", default="output")
    ap.add_argument("--show", action="store_true", help="live window (press q to quit)")
    ap.add_argument("--no-video", action="store_true", help="do not write annotated video")
    ap.add_argument("--thr", type=float)
    a = ap.parse_args()
    if a.video is None and a.camera is None:
        ap.error("give --video or --camera")

    cfg = Config.from_json(a.config) if a.config else Config()
    if a.thr:
        cfg.thr = a.thr
    cap = cv2.VideoCapture(a.video if a.video else a.camera)
    if not cap.isOpened():
        sys.exit("cannot open input")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    live = a.video is None
    ok, frame = cap.read()
    if not ok:
        sys.exit("empty input")
    scale = min(1.0, cfg.max_width / frame.shape[1])
    size = (int(frame.shape[1] * scale), int(frame.shape[0] * scale))
    calib = load_calibration(a.calib)
    counter = ConveyorCounter(calib, cfg, fps=fps, frame_size=size)

    os.makedirs(a.out, exist_ok=True)
    writer = None
    if not a.no_video:
        writer = cv2.VideoWriter(os.path.join(a.out, "annotated.mp4"),
                                 cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    belt_rows = []
    idx, t_start, t_prev = 0, time.perf_counter(), time.perf_counter()
    while ok:
        if scale < 1.0:
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        t = (time.perf_counter() - t_start) if live else idx / fps
        res = counter.process(frame, t)
        now = time.perf_counter()
        fps_now = 1.0 / max(now - t_prev, 1e-6)
        t_prev = now
        belt_rows.append((idx, round(t, 3), "" if res["belt_cm_s"] is None else round(res["belt_cm_s"], 3),
                          res["state"], res["count"]))
        if writer or a.show:
            vis = draw(frame, counter, res, fps_now)
            if writer:
                writer.write(vis)
            if a.show:
                cv2.imshow("conveyor", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        ok, frame = cap.read()
        idx += 1
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    with open(os.path.join(a.out, "events.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["count", "track_id", "time_s", "speed_cm_s"])
        for e in counter.events:
            w.writerow([e["count"], e["track_id"], round(e["time_s"], 3), round(e["speed_cm_s"], 2)])
    with open(os.path.join(a.out, "belt_speed.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "time_s", "belt_cm_s", "state", "count"])
        w.writerows(belt_rows)
    summary = dict(total_count=counter.trk.count, frames=idx, timing=counter.timing_summary(),
                   config=cfg.to_dict())
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    tm = summary["timing"]
    print(f"Objects counted : {summary['total_count']}")
    print(f"Frames          : {idx}")
    print(f"Per-frame time  : mean {tm['mean_ms']:.1f} ms, p95 {tm['p95_ms']:.1f} ms "
          f"(~{tm['fps_possible']:.0f} FPS on this machine, CPU only)")
    print(f"Results in      : {a.out}/")


if __name__ == "__main__":
    main()
