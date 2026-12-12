"""One-time calibration for YOUR camera (needs a desktop window).

  python tools/calibrate.py --video my_belt.mp4 --out my_calib.json

1. A frame from the video opens. Click the 4 corners of a belt area, in this order:
      1 = start edge, far side     2 = end edge, far side
      3 = end edge, near side      4 = start edge, near side
   "start -> end" must be the direction the belt moves. (If the belt moves right to left
   in the image, click the corners so that 1-4 are on the RIGHT side of the image.)
2. Type the real width (across the belt) and length (along the belt) of that rectangle in cm.
   Lay a ruler / tape on the belt and measure it once. Better accuracy = better cm/s.
3. Press Enter/Space to save, r to reset the clicks, q to quit.
"""
import argparse
import json
import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--out", default="calib.json")
    ap.add_argument("--max-width", type=int, default=640)
    a = ap.parse_args()
    cap = cv2.VideoCapture(a.video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, a.frame)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("cannot read frame")
    scale = min(1.0, a.max_width / frame.shape[1])
    if scale < 1.0:
        frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    pts = []

    def on_mouse(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x, y))

    cv2.namedWindow("calibrate")
    cv2.setMouseCallback("calibrate", on_mouse)
    while True:
        vis = frame.copy()
        for i, p in enumerate(pts):
            cv2.circle(vis, p, 4, (0, 255, 255), -1)
            cv2.putText(vis, str(i + 1), (p[0] + 6, p[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        if len(pts) > 1:
            cv2.polylines(vis, [np.int32(pts)], len(pts) == 4, (0, 255, 0), 1)
        msg = "click 4 corners (start-far, end-far, end-near, start-near)" if len(pts) < 4 else "Enter = save, r = reset"
        cv2.putText(vis, msg, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.imshow("calibrate", vis)
        k = cv2.waitKey(30) & 0xFF
        if k == ord("q"):
            return
        if k == ord("r"):
            pts.clear()
        if k in (13, 32) and len(pts) == 4:
            break
    cv2.destroyAllWindows()
    width = float(input("Real width ACROSS the belt in cm (edge 1-4 to ... e.g. 40): "))
    length = float(input("Real length ALONG the belt in cm (e.g. 80): "))
    ppc = min(8.0, 800.0 / length)
    json.dump(dict(src_pts=[list(map(float, p)) for p in pts], width_cm=width, length_cm=length,
                   px_per_cm=ppc, frame_size=[frame.shape[1], frame.shape[0]]),
              open(a.out, "w"), indent=2)
    print("saved", a.out)


if __name__ == "__main__":
    main()
