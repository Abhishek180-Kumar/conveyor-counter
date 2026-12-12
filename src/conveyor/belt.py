"""Belt speed from optical flow on the belt texture (objects are masked out)."""
from collections import deque
import cv2
import numpy as np


class BeltSpeed:
    def __init__(self, cfg):
        self.cfg = cfg
        self.prev = None
        self.hist = deque(maxlen=cfg.belt_smooth)
        self.px_per_frame = 0.0      # smoothed, +x = belt direction
        self.valid = False
        self._kernel = np.ones((5, 5), np.uint8)

    def update(self, gray, fg_mask):
        """gray: top-down grayscale (CLAHE), fg_mask: 255 where objects are."""
        if self.prev is None:
            self.prev = gray
            self.valid = False
            return self.px_per_frame
        free = cv2.bitwise_not(cv2.dilate(fg_mask, self._kernel, iterations=2))
        pts = cv2.goodFeaturesToTrack(self.prev, 200, 0.01, 6, mask=free)
        dx = None
        if pts is not None and len(pts) >= self.cfg.min_flow_pts:
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, gray, pts, None,
                                                  winSize=(21, 21), maxLevel=3)
            ok = st.ravel() == 1
            d = (nxt - pts).reshape(-1, 2)[ok]
            if len(d) >= self.cfg.min_flow_pts:
                med = np.median(d[:, 0])
                inl = np.abs(d[:, 0] - med) < max(1.0, 0.25 * abs(med))
                if inl.sum() >= self.cfg.min_flow_pts:
                    dx = float(np.median(d[inl, 0]))
        self.prev = gray
        if dx is None:
            self.valid = False
            return self.px_per_frame
        self.hist.append(dx)
        self.px_per_frame = float(np.median(self.hist))
        self.valid = True
        return self.px_per_frame
