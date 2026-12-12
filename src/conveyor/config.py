"""All tunable settings in one place. Every value has a reason; see README."""
from dataclasses import dataclass, asdict
import json


@dataclass
class Config:
    # ---- geometry -------------------------------------------------------
    px_per_cm: float = 8.0          # resolution of the top-down (rectified) view
    line_frac: float = 0.62         # counting line position along the belt (0..1)

    # ---- object detection (colour distance from the belt colour) --------
    thr: float = 16.0               # minimum Lab distance to call a pixel "object"
    noise_mult: float = 4.0         # threshold is also >= noise_mult * median distance
    open_cm: float = 1.5            # features thinner than this are belt texture, not objects
    min_area_cm2: float = 8.0       # ignore blobs smaller than this
    split_area_ratio: float = 1.8   # blob this many times bigger than a normal item -> try to split
    split_solidity: float = 0.88    # or a blob this "non-convex" -> try to split
    split_aspect: float = 1.6       # or a blob this elongated (merged neighbours) -> try to split

    # ---- belt speed (optical flow on the belt texture) ------------------
    min_flow_pts: int = 12
    belt_smooth: int = 5            # median over last N frames
    stop_cm_s: float = 0.8          # below this the belt is "stopped"
    go_cm_s: float = 1.5            # above this it is "moving" again (hysteresis)
    stop_frames: int = 5

    # ---- tracking -------------------------------------------------------
    confirm_hits: int = 3           # detections needed before a track is trusted
    max_missed: int = 30            # frames a track may coast without a detection
    gate_frac: float = 0.8          # match gate as a fraction of object width
    speed_window_s: float = 0.6     # window for object speed regression
    min_speed_samples: int = 5

    # ---- misc -----------------------------------------------------------
    max_width: int = 640            # frames wider than this are downscaled (edge speed)

    def update(self, d: dict):
        for k, v in d.items():
            if hasattr(self, k):
                setattr(self, k, type(getattr(self, k))(v))
        return self

    @classmethod
    def from_json(cls, path):
        with open(path) as f:
            return cls().update(json.load(f))

    def to_dict(self):
        return asdict(self)
