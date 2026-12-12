"""Draw the results on the camera frame."""
import cv2
import numpy as np

PALETTE = [(60, 76, 231), (219, 152, 52), (113, 204, 46), (15, 196, 241),
           (182, 89, 155), (156, 188, 26), (34, 126, 230), (199, 194, 189)]


def draw(frame, counter, res, fps_now, flash=None):
    out = frame.copy()
    r = counter.rect
    belt = r.to_cam([[0, 0], [r.w, 0], [r.w, r.h], [0, r.h]]).astype(np.int32)
    cv2.polylines(out, [belt], True, (200, 200, 200), 1, cv2.LINE_AA)
    ln = r.to_cam([[counter.line_x, 0], [counter.line_x, r.h]]).astype(int)
    cv2.line(out, tuple(ln[0]), tuple(ln[1]), (0, 255, 255), 2, cv2.LINE_AA)
    for tr in res["tracks"]:
        if not tr.confirmed:
            continue
        col = PALETTE[tr.id % len(PALETTE)]
        x0, x1 = tr.x - tr.w / 2, tr.x + tr.w / 2
        y0, y1 = tr.y - tr.h / 2, tr.y + tr.h / 2
        poly = r.to_cam([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]).astype(np.int32)
        cv2.polylines(out, [poly], True, col, 2 if tr.missed == 0 else 1, cv2.LINE_AA)
        if len(tr.hist) < counter.cfg.min_speed_samples:
            vtxt = "--"
        else:
            v = counter.trk.speed_cm_s(tr)
            vtxt = f"{0.0 if v < 0.5 else v:.1f}cm/s"
        label = f"#{tr.id} {vtxt}" + (" *" if tr.counted else "")
        p = tuple(poly[0] + [0, -5])
        cv2.putText(out, label, p, cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, label, p, cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
    # HUD
    belt_txt = "n/a" if res["belt_cm_s"] is None else f"{res['belt_cm_s']:.1f} cm/s"
    lines = [f"COUNT: {res['count']}", f"BELT: {belt_txt}  [{res['state']}]", f"FPS: {fps_now:.0f}"]
    cv2.rectangle(out, (6, 6), (230, 72), (0, 0, 0), -1)
    cv2.rectangle(out, (6, 6), (230, 72), (90, 90, 90), 1)
    for i, s in enumerate(lines):
        col = (0, 255, 255) if i == 0 else (255, 255, 255)
        cv2.putText(out, s, (14, 26 + i * 19), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6 if i == 0 else 0.5, col, 1, cv2.LINE_AA)
    # picture-in-picture: top-down view
    if counter.rect_img is not None:
        pip = counter.rect_img.copy()
        for d in counter.dets:
            cv2.rectangle(pip, (d["x0"], d["y0"]), (d["x1"], d["y1"]), (0, 255, 0), 1)
        cv2.line(pip, (int(counter.line_x), 0), (int(counter.line_x), r.h), (0, 255, 255), 2)
        pw = min(240, out.shape[1] // 3)
        ph = int(pip.shape[0] * pw / pip.shape[1])
        pip = cv2.resize(pip, (pw, ph))
        H, W = out.shape[:2]
        out[H - ph - 6:H - 6, W - pw - 6:W - 6] = pip
        cv2.rectangle(out, (W - pw - 6, H - ph - 6), (W - 6, H - 6), (255, 255, 255), 1)
    return out
