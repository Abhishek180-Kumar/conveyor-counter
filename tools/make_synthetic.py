"""Make a SYNTHETIC CCTV-like conveyor video with ground truth, to test the code.

This is only a test bench (known count and speeds). For the assignment you must submit a
REAL recording of your own set-up. The generator builds a top-down belt, moves it with a
speed profile (run, slow down, stop, restart), adds objects with uneven gaps and two
touching pairs, changes the light, then views it through an off-angle camera at 640x360.
"""
import argparse
import json
import os
import cv2
import numpy as np

PX_PER_CM = 8.0
W, H = 640, 320                      # top-down belt view: 80 cm x 40 cm
CAM_W, CAM_H = 640, 360
CAM_PTS = np.float32([[120, 110], [600, 85], [630, 300], [30, 330]])   # off-angle quad
LINE_X = 0.62 * W
FPS = 25


def belt_speed_cm_s(t):
    if t < 10: return 15.0
    if t < 14: return 15.0 - (t - 10) * (10.0 / 4)      # slow down to 5
    if t < 17: return 0.0                                # stopped
    if t < 19: return (t - 17) * 7.5                     # restart
    return 15.0


def light_gain(t):
    if 8 <= t < 10: return 1 - 0.35 * (t - 8) / 2
    if 10 <= t < 14: return 0.65
    if 14 <= t < 16: return 0.65 + 0.35 * (t - 14) / 2
    return 1.0


COLORS = [(50, 50, 200), (200, 110, 40), (40, 200, 220), (60, 170, 70), (30, 120, 230),
          (215, 215, 210), (80, 125, 175)]
# (gap_px to previous object, width, height)
OBJECTS = [(0, 90, 80), (0, 100, 70), (150, 90, 85), (0, 85, 80), (60, 95, 75), (220, 90, 80),
           (0, 100, 85), (100, 90, 70), (300, 95, 80), (50, 90, 85), (0, 85, 75), (180, 95, 80)]


def build_objects(rng):
    objs, x = [], -60.0
    prev_w = 0
    for i, (gap, w, h) in enumerate(OBJECTS):
        if i > 0:
            x = x - (prev_w + w) / 2 - gap
        y = rng.uniform(h / 2 + 12, H - h / 2 - 12)
        objs.append(dict(x0=x, y=y, w=w, h=h, color=COLORS[i % len(COLORS)]))
        prev_w = w
    return objs


def make_belt_texture(rng, length):
    tex = np.full((H, length, 3), (62, 64, 66), np.uint8)
    noise = rng.normal(0, 4, (H, length, 1))
    tex = np.clip(tex + noise, 0, 255).astype(np.uint8)
    for x in range(0, length, 55):                         # cleats / ribs
        cv2.line(tex, (x, 0), (x, H), (40, 42, 44), 3)
    for _ in range(int(length * H / 900)):                 # specks and scuffs
        x, y = rng.integers(0, length), rng.integers(0, H)
        c = int(rng.integers(30, 110))
        cv2.circle(tex, (int(x), int(y)), int(rng.integers(1, 3)), (c, c, c), -1)
    return cv2.GaussianBlur(tex, (3, 3), 0.7)


def draw_object(img, ox, o):
    x0, x1 = int(ox - o["w"] / 2), int(ox + o["w"] / 2)
    y0, y1 = int(o["y"] - o["h"] / 2), int(o["y"] + o["h"] / 2)
    if x1 < 0 or x0 >= W:
        return
    sh = img.copy()
    cv2.rectangle(sh, (x0 + 5, y0 + 5), (x1 + 5, y1 + 5), (20, 20, 20), -1)
    img[:] = cv2.addWeighted(sh, 0.3, img, 0.7, 0)
    cv2.rectangle(img, (x0, y0), (x1, y1), o["color"], -1)
    cv2.rectangle(img, (x0, y0), (x1, y1), tuple(int(c * 0.55) for c in o["color"]), 2)
    cv2.line(img, (x0 + 3, y0 + 4), (x1 - 3, y0 + 4), tuple(min(255, int(c * 1.25)) for c in o["color"]), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="samples")
    ap.add_argument("--name", default="synthetic_demo")
    ap.add_argument("--seconds", type=float, default=24)
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    os.makedirs(a.out, exist_ok=True)
    n = int(a.seconds * FPS)
    objs = build_objects(rng)
    tex_len = 4000
    tex = make_belt_texture(rng, tex_len)
    floor = np.clip(np.full((CAM_H, CAM_W, 3), (108, 114, 112), np.float32) +
                    rng.normal(0, 3, (CAM_H, CAM_W, 1)), 0, 255).astype(np.uint8)
    Hc = cv2.getPerspectiveTransform(np.float32([[0, 0], [W, 0], [W, H], [0, H]]), CAM_PTS)
    mask = cv2.warpPerspective(np.full((H, W), 255, np.uint8), Hc, (CAM_W, CAM_H))
    mask3 = cv2.merge([mask] * 3).astype(np.float32) / 255
    vw = cv2.VideoWriter(os.path.join(a.out, a.name + ".mp4"),
                         cv2.VideoWriter_fourcc(*"mp4v"), FPS, (CAM_W, CAM_H))
    B, gt_frames, count = 0.0, [], 0
    counted = set()
    prev_cx = [o["x0"] for o in objs]
    for f in range(n):
        t = f / FPS
        v = belt_speed_cm_s(t)
        B += v * PX_PER_CM / FPS
        offs = int(B) % (tex_len - W)
        world = tex[:, offs:offs + W][:, ::-1].copy()     # reversed: texture drifts to +x
        world = np.ascontiguousarray(world)
        cross = []
        for i, o in enumerate(objs):
            cx = o["x0"] + B
            draw_object(world, cx, o)
            if i not in counted and prev_cx[i] < LINE_X <= cx:
                counted.add(i)
                count += 1
                cross.append(i)
            prev_cx[i] = cx
        world = np.clip(world.astype(np.float32) * light_gain(t), 0, 255)
        cam = cv2.warpPerspective(world, Hc, (CAM_W, CAM_H))
        cam = cam * mask3 + floor.astype(np.float32) * (1 - mask3)
        cam += rng.normal(0, 3, cam.shape)
        cam = cv2.GaussianBlur(np.clip(cam, 0, 255).astype(np.uint8), (3, 3), 0.8)
        vw.write(cam)
        gt_frames.append(dict(frame=f, t=t, belt_cm_s=v, count=count, crossed=cross))
    vw.release()
    json.dump(dict(total_count=count, fps=FPS, line_x=LINE_X, frames=gt_frames),
              open(os.path.join(a.out, a.name + "_gt.json"), "w"))
    json.dump(dict(src_pts=CAM_PTS.tolist(), width_cm=H / PX_PER_CM, length_cm=W / PX_PER_CM,
                   px_per_cm=PX_PER_CM, frame_size=[CAM_W, CAM_H]),
              open(os.path.join(a.out, a.name + "_calib.json"), "w"), indent=2)
    print(f"wrote {a.out}/{a.name}.mp4  ({n} frames)  ground-truth count = {count}")


if __name__ == "__main__":
    main()
