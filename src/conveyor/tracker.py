"""Tracking + counting. Each object gets an ID; it is counted once when its centre
crosses the virtual line. Tracks keep moving with the belt even if the detector
briefly loses them (e.g. two touching objects merge into one blob)."""
from collections import deque
import numpy as np
from scipy.optimize import linear_sum_assignment


class Track:
    def __init__(self, tid, d, t):
        self.id = tid
        self.x, self.y = d["cx"], d["cy"]
        self.prev_x = self.px = self.x
        self.w, self.h = d["w"], d["h"]
        self.born_x = self.x
        self.hits = 1
        self.missed = 0
        self.confirmed = False
        self.counted = False
        self.count_no = None
        self.border = d["border"]
        self.hist = deque(maxlen=40)         # (t, x, y)
        if not d["border"]:
            self.hist.append((t, self.x, self.y))
        self.vx = 0.0                        # px/s, from regression
        self.vy = 0.0
        self.last_det = d


class Tracker:
    def __init__(self, cfg, px_per_cm, line_x, view_w):
        self.cfg, self.ppc, self.line_x, self.view_w = cfg, px_per_cm, line_x, view_w
        self.tracks, self.next_id, self.count = [], 1, 0
        self.events = []                      # dicts, one per counted object

    def _speed(self, tr):
        if len(tr.hist) < self.cfg.min_speed_samples:
            return
        h = np.array(tr.hist)
        keep = h[:, 0] >= h[-1, 0] - self.cfg.speed_window_s
        h = h[keep]
        if len(h) < self.cfg.min_speed_samples:
            return
        tt = h[:, 0] - h[:, 0].mean()
        den = (tt ** 2).sum()
        if den <= 0:
            return
        tr.vx = float((tt * (h[:, 1] - h[:, 1].mean())).sum() / den)
        tr.vy = float((tt * (h[:, 2] - h[:, 2].mean())).sum() / den)

    def speed_cm_s(self, tr):
        return float(np.hypot(tr.vx, tr.vy) / self.ppc)

    def update(self, dets, t, belt_dx, belt_valid):
        """belt_dx: belt motion in rectified px per frame (used to predict positions)."""
        for tr in self.tracks:
            tr.prev_x = tr.x
            tr.px = tr.x + (belt_dx if belt_valid else 0.0)
        # ---- associate -------------------------------------------------
        matched_t, matched_d = set(), set()
        if self.tracks and dets:
            C = np.full((len(self.tracks), len(dets)), 1e6)
            for i, tr in enumerate(self.tracks):
                for j, d in enumerate(dets):
                    gate = max(25.0, self.cfg.gate_frac * max(tr.w, d["w"]))
                    dist = np.hypot(tr.px - d["cx"], tr.y - d["cy"])
                    if dist < gate:
                        C[i, j] = dist
            ri, ci = linear_sum_assignment(C)
            for i, j in zip(ri, ci):
                if C[i, j] < 1e5:
                    matched_t.add(i)
                    matched_d.add(j)
                    self._apply(self.tracks[i], dets[j], t)
        for i, tr in enumerate(self.tracks):
            if i not in matched_t:
                tr.missed += 1
                tr.x = tr.px                       # coast with the belt
        for j, d in enumerate(dets):
            if j not in matched_d:
                self.tracks.append(Track(self.next_id, d, t))
                self.next_id += 1
        # ---- count crossings ------------------------------------------
        for tr in self.tracks:
            if tr.confirmed and not tr.counted and tr.prev_x < self.line_x <= tr.x:
                tr.counted = True
                self.count += 1
                tr.count_no = self.count
                self._speed(tr)
                self.events.append(dict(count=self.count, track_id=tr.id, time_s=t,
                                        speed_cm_s=self.speed_cm_s(tr)))
        # drop tracks that were lost for too long or have left the view
        self.tracks = [tr for tr in self.tracks if tr.missed <= self.cfg.max_missed
                       and tr.x - tr.w / 2 < self.view_w]
        return self.tracks

    def _apply(self, tr, d, t):
        tr.missed = 0
        tr.hits += 1
        if tr.hits >= self.cfg.confirm_hits:
            tr.confirmed = True
        tr.border = d["border"]
        if d["border"]:
            tr.x = tr.px + 0.25 * (d["cx"] - tr.px)      # partial view: trust prediction
            tr.w = max(tr.w, d["w"])
            tr.h = max(tr.h, d["h"])
        else:
            tr.x, tr.y = d["cx"], d["cy"]
            tr.w, tr.h = d["w"], d["h"]
            tr.hist.append((t, tr.x, tr.y))
            self._speed(tr)
        tr.last_det = d
