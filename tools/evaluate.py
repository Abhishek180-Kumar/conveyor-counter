"""Compare run output with the ground truth of a synthetic video.

  python tools/evaluate.py --gt samples/synthetic_demo_gt.json --out output_synthetic_demo
"""
import argparse
import csv
import json
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--out", default="output_synthetic_demo")
    ap.add_argument("--warmup", type=int, default=10, help="frames ignored at the start")
    a = ap.parse_args()
    gt = json.load(open(a.gt))
    fr = gt["frames"]
    ev = list(csv.DictReader(open(f"{a.out}/events.csv")))
    bs = list(csv.DictReader(open(f"{a.out}/belt_speed.csv")))

    print(f"COUNT  ground truth = {gt['total_count']}   system = {len(ev)}")

    # belt speed per frame
    err, n_na = [], 0
    for g, b in zip(fr[a.warmup:], bs[a.warmup:]):
        if b["belt_cm_s"] == "":
            n_na += 1
            continue
        err.append(abs(float(b["belt_cm_s"]) - g["belt_cm_s"]))
    err = np.array(err)
    print(f"BELT   mean abs error = {err.mean():.2f} cm/s, 95th pct = {np.percentile(err, 95):.2f} cm/s "
          f"({n_na} frames without a value)")
    stopped_gt = [g["belt_cm_s"] == 0 for g in fr]
    stopped_sys = [b["state"] == "STOPPED" for b in bs]
    tp = sum(1 for x, y in zip(stopped_gt, stopped_sys) if x and y)
    print(f"STOP   frames with belt really stopped = {sum(stopped_gt)}, detected as STOPPED = {tp}, "
          f"false STOPPED = {sum(stopped_sys) - tp}")

    # object speed at the moment of crossing
    cross = [(g["t"], g["belt_cm_s"]) for g in fr for _ in g["crossed"]]
    e2 = []
    for e, (t, v) in zip(ev, cross):
        e2.append(abs(float(e["speed_cm_s"]) - v))
        print(f"  object {e['count']:>2}: system t={float(e['time_s']):5.2f}s v={float(e['speed_cm_s']):5.2f}   "
              f"truth t={t:5.2f}s v={v:5.2f}")
    if e2:
        print(f"OBJECT speed mean abs error at crossing = {np.mean(e2):.2f} cm/s")


if __name__ == "__main__":
    main()
