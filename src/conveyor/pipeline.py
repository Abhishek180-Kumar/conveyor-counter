"""End-to-end pipeline: frame -> (count, per-object speed, belt speed)."""
import json
import time
import cv2
import numpy as np
from .config import Config
from .geometry import Rectifier
from .belt import BeltSpeed
from .detector import Detector
from .tracker import Tracker


def load_calibration(path):
    with open(path) as f:
        return json.load(f)


class ConveyorCounter:
    def __init__(self, calib, cfg=None, fps=25.0, frame_size=None):
        self.cfg = cfg or Config()
        self.fps = fps
        pts = np.float32(calib["src_pts"])
        if frame_size and calib.get("frame_size"):
            sx = frame_size[0] / calib["frame_size"][0]
            sy = frame_size[1] / calib["frame_size"][1]
            pts = pts * np.float32([sx, sy])
        ppc = calib.get("px_per_cm") or self.cfg.px_per_cm
        self.rect = Rectifier(pts, calib["width_cm"], calib["length_cm"], ppc)
        self.ppc = ppc
        self.line_x = self.cfg.line_frac * self.rect.w
        self.belt = BeltSpeed(self.cfg)
        self.det = Detector(self.cfg, ppc)
        self.trk = Tracker(self.cfg, ppc, self.line_x, self.rect.w)
        self.clahe = cv2.createCLAHE(2.0, (4, 4))
        self.state = "STARTING"
        self._below = 0
        self.belt_cm_s = None
        self.timings = []
        self.dets = []
        self.rect_img = None

    # ------------------------------------------------------------------
    def process(self, frame, t):
        t0 = time.perf_counter()
        rect = self.rect.warp(frame)
        self.rect_img = rect
        dets = self.det.detect(rect)
        gray = self.clahe.apply(cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY))
        dx = self.belt.update(gray, self.det.last_mask)
        valid = self.belt.valid
        cm_s = dx * self.fps / self.ppc if valid else None
        # fallback when the belt has no texture: median speed of confirmed tracks
        if cm_s is None:
            v = [self.trk.speed_cm_s(tr) for tr in self.trk.tracks
                 if tr.confirmed and tr.vx > 0]
            if v:
                cm_s = float(np.median(v))
                dx, valid = cm_s * self.ppc / self.fps, True
        # stop / go with hysteresis
        if cm_s is not None:
            if cm_s < self.cfg.stop_cm_s:
                self._below += 1
            elif cm_s > self.cfg.go_cm_s:
                self._below = 0
            if self._below >= self.cfg.stop_frames:
                self.state = "STOPPED"
            elif self.state != "STOPPED" or cm_s > self.cfg.go_cm_s:
                self.state = "RUNNING"
        else:
            self.state = "UNKNOWN"
        stopped = self.state == "STOPPED"
        self.belt_cm_s = 0.0 if stopped else cm_s
        self.trk.update(dets, t, 0.0 if stopped else dx, valid or stopped)
        self.dets = dets
        self.timings.append((time.perf_counter() - t0) * 1000.0)
        return dict(count=self.trk.count, belt_cm_s=self.belt_cm_s, state=self.state,
                    tracks=self.trk.tracks)

    @property
    def events(self):
        return self.trk.events

    def timing_summary(self):
        a = np.array(self.timings[5:] or [0.0])
        return dict(mean_ms=float(a.mean()), p50_ms=float(np.percentile(a, 50)),
                    p95_ms=float(np.percentile(a, 95)), fps_possible=float(1000.0 / a.mean()))
