"""Find objects on the belt with plain colour segmentation (no neural network).

Idea: in the top-down view the belt is the majority colour. Anything that differs from
the per-frame median belt colour is an object. Using the *current* frame's median (and
normalising brightness) keeps it working when the light changes.
Touching objects are split by (1) carving the seams between them, (2) watershed,
(3) as a last resort by dividing a blob that is a whole multiple of a normal item.
"""
from collections import deque
import cv2
import numpy as np


def _blob_from_mask(mask, offset=(0, 0)):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    ox, oy = offset
    x0, x1, y0, y1 = xs.min() + ox, xs.max() + ox, ys.min() + oy, ys.max() + oy
    return dict(cx=float(xs.mean() + ox), cy=float(ys.mean() + oy),
                x0=int(x0), x1=int(x1), y0=int(y0), y1=int(y1),
                w=int(x1 - x0 + 1), h=int(y1 - y0 + 1), area=int(len(xs)))


class Detector:
    def __init__(self, cfg, px_per_cm):
        self.cfg = cfg
        self.ppc = px_per_cm
        self.min_area = cfg.min_area_cm2 * px_per_cm ** 2
        self.ref_areas = deque(maxlen=60)   # areas of clearly single items
        self.last_mask = None
        self.last_thr = 0.0

    # ------------------------------------------------------------------
    def foreground(self, rect_bgr):
        blur = cv2.GaussianBlur(rect_bgr, (5, 5), 0)
        lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB).astype(np.float32)
        sub = lab[::4, ::4].reshape(-1, 3)
        Lm, am, bm = np.median(sub, axis=0)
        gain = min(2.0, 110.0 / max(Lm, 20.0))          # cancel global brightness change
        dL = (lab[..., 0] - Lm) * gain
        dist = np.sqrt(0.6 * dL ** 2 + (lab[..., 1] - am) ** 2 + (lab[..., 2] - bm) ** 2)
        noise = float(np.median(dist))
        thr = max(self.cfg.thr, self.cfg.noise_mult * noise)
        self.last_thr = thr
        mask = (dist > thr).astype(np.uint8) * 255
        # opening removes thin belt features (ribs, seams, scuffs) but keeps real objects
        k = max(3, int(round(self.cfg.open_cm * self.ppc)) | 1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        # fill holes (printed labels etc.)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(mask)
        cv2.drawContours(filled, cnts, -1, 255, -1)
        return filled, blur

    # ------------------------------------------------------------------
    def _split(self, comp, img, area):
        """comp: uint8 mask (cropped). Returns list of sub-masks."""
        ref = float(np.median(self.ref_areas)) if len(self.ref_areas) >= 3 else None
        # 1) carve seams (edges inside the blob), then watershed on distance transform
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 35, 100)
        inner = cv2.erode(comp, np.ones((3, 3), np.uint8), iterations=3)
        seams = cv2.dilate(cv2.bitwise_and(edges, inner), np.ones((3, 3), np.uint8))
        carved = cv2.bitwise_and(comp, cv2.bitwise_not(seams))
        dt = cv2.distanceTransform(carved, cv2.DIST_L2, 5)
        if dt.max() > 0:
            _, seeds = cv2.threshold(dt, 0.55 * dt.max(), 255, cv2.THRESH_BINARY)
            seeds = seeds.astype(np.uint8)
            n, lab = cv2.connectedComponents(seeds)
            min_seed = max(0.06 * area, 0.1 * ref if ref else 0)
            keep = [i for i in range(1, n) if (lab == i).sum() >= min_seed]
            if len(keep) >= 2:
                markers = np.zeros(comp.shape, np.int32)
                for k, i in enumerate(keep, start=2):
                    markers[lab == i] = k
                markers[comp == 0] = 1
                ws = cv2.watershed(img.copy(), markers)
                parts = []
                for k in range(2, len(keep) + 2):
                    m = ((ws == k) & (comp > 0)).astype(np.uint8) * 255
                    if m.sum() / 255 >= self.min_area:
                        parts.append(m)
                if len(parts) >= 2:
                    return parts
        # 2) last resort: a blob that is a whole multiple of a normal item
        if ref and area > self.cfg.split_area_ratio * ref:
            k = int(round(area / ref))
            if k >= 2:
                ys, xs = np.nonzero(comp)
                order = np.argsort(xs)
                parts = []
                for chunk in np.array_split(order, k):
                    m = np.zeros_like(comp)
                    m[ys[chunk], xs[chunk]] = 255
                    parts.append(m)
                return parts
        return [comp]

    # ------------------------------------------------------------------
    def detect(self, rect_bgr):
        mask, blur = self.foreground(rect_bgr)
        self.last_mask = mask
        H, W = mask.shape
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        dets = []
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if area < self.min_area or area > 0.6 * H * W:
                continue
            # belt ribs / cleats / seams: thin strips spanning the whole belt width
            if h >= 0.85 * H and w < 0.18 * H:
                continue
            comp = (labels[y:y + h, x:x + w] == i).astype(np.uint8) * 255
            cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            hull = cv2.contourArea(cv2.convexHull(max(cnts, key=cv2.contourArea)))
            solidity = area / hull if hull > 0 else 1.0
            ref = float(np.median(self.ref_areas)) if len(self.ref_areas) >= 3 else None
            border = x <= 1 or x + w >= W - 1
            aspect = max(w / h, h / w)
            need_split = (solidity < self.cfg.split_solidity or aspect > self.cfg.split_aspect or
                          (ref is not None and area > self.cfg.split_area_ratio * ref))
            if need_split and not border:
                parts = self._split(comp, blur[y:y + h, x:x + w], area)
            else:
                parts = [comp]
                if not border and solidity > 0.9 and aspect < self.cfg.split_aspect:
                    self.ref_areas.append(float(area))
            for p in parts:
                b = _blob_from_mask(p, (x, y))
                if b is None or b["area"] < self.min_area:
                    continue
                b["border"] = b["x0"] <= 1 or b["x1"] >= W - 2
                b["split"] = len(parts) > 1
                dets.append(b)
        return dets
