from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class BBoxXYXY:
    x1: float
    y1: float
    x2: float
    y2: float

    def as_tuple(self) -> Tuple[float, float, float, float]:
        return (float(self.x1), float(self.y1), float(self.x2), float(self.y2))


def is_valid_bbox(b: BBoxXYXY) -> bool:
    return (b.x2 > b.x1) and (b.y2 > b.y1)


def clamp_bbox(b: BBoxXYXY, width: int, height: int) -> BBoxXYXY:
    x1 = float(np.clip(b.x1, 0.0, float(width)))
    y1 = float(np.clip(b.y1, 0.0, float(height)))
    x2 = float(np.clip(b.x2, 0.0, float(width)))
    y2 = float(np.clip(b.y2, 0.0, float(height)))
    return BBoxXYXY(x1=x1, y1=y1, x2=x2, y2=y2)


def bbox_from_xyxy(x1: float, y1: float, x2: float, y2: float) -> BBoxXYXY:
    return BBoxXYXY(x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2))


def expand_bbox(b: BBoxXYXY, expand_ratio: float, width: int, height: int) -> BBoxXYXY:
    if expand_ratio <= 0:
        return clamp_bbox(b, width, height)
    cx = (b.x1 + b.x2) / 2.0
    cy = (b.y1 + b.y2) / 2.0
    bw = (b.x2 - b.x1) * (1.0 + expand_ratio)
    bh = (b.y2 - b.y1) * (1.0 + expand_ratio)
    nb = BBoxXYXY(x1=cx - bw / 2.0, y1=cy - bh / 2.0, x2=cx + bw / 2.0, y2=cy + bh / 2.0)
    return clamp_bbox(nb, width, height)


def jitter_bbox(
    b: BBoxXYXY,
    jitter_scale_min: float,
    jitter_scale_max: float,
    jitter_shift_ratio: float,
    width: int,
    height: int,
    rng: np.random.RandomState,
) -> BBoxXYXY:
    """Simulate detector box errors by random expand + shift around bbox center."""
    if not is_valid_bbox(b):
        return clamp_bbox(b, width, height)

    bw = (b.x2 - b.x1)
    bh = (b.y2 - b.y1)
    cx = (b.x1 + b.x2) / 2.0
    cy = (b.y1 + b.y2) / 2.0

    smin = float(jitter_scale_min)
    smax = float(jitter_scale_max)
    if smin <= 0:
        smin = 1.0
    if smax <= 0:
        smax = 1.0
    if smin > smax:
        smin, smax = smax, smin
    # allow shrink (<1.0) or expand (>1.0)
    scale = float(rng.uniform(smin, smax))
    dx = float(rng.uniform(-jitter_shift_ratio * bw, jitter_shift_ratio * bw))
    dy = float(rng.uniform(-jitter_shift_ratio * bh, jitter_shift_ratio * bh))

    nbw = bw * scale
    nbh = bh * scale
    nb = BBoxXYXY(x1=(cx + dx) - nbw / 2.0, y1=(cy + dy) - nbh / 2.0, x2=(cx + dx) + nbw / 2.0, y2=(cy + dy) + nbh / 2.0)
    return clamp_bbox(nb, width, height)


def fallback_full_image_bbox(width: int, height: int) -> BBoxXYXY:
    return BBoxXYXY(x1=0.0, y1=0.0, x2=float(width), y2=float(height))


