"""Perspective correction: camera view -> top-down view of the belt (in cm)."""
import cv2
import numpy as np


class Rectifier:
    """Maps the 4 belt corners seen by the (off-angle) camera to a flat rectangle.

    Corner order: top-left, top-right, bottom-right, bottom-left, chosen so the belt
    moves from the left edge (TL-BL) toward the right edge (TR-BR) of the rectangle.
    """

    def __init__(self, src_pts, width_cm, length_cm, px_per_cm):
        self.px_per_cm = float(px_per_cm)
        self.w = int(round(length_cm * px_per_cm))   # along the belt  (x)
        self.h = int(round(width_cm * px_per_cm))    # across the belt (y)
        dst = np.float32([[0, 0], [self.w, 0], [self.w, self.h], [0, self.h]])
        self.H = cv2.getPerspectiveTransform(np.float32(src_pts), dst)
        self.Hinv = np.linalg.inv(self.H)

    def warp(self, frame):
        return cv2.warpPerspective(frame, self.H, (self.w, self.h), flags=cv2.INTER_LINEAR)

    def to_cam(self, pts):
        p = np.asarray(pts, np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(p, self.Hinv).reshape(-1, 2)
