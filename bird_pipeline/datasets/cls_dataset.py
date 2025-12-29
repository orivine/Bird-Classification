from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from ..transforms.bbox_ops import bbox_from_xyxy, expand_bbox, fallback_full_image_bbox, is_valid_bbox, jitter_bbox
from ..transforms.img_transforms import build_cls_eval_transform, build_cls_train_transform


class BirdClsDataset(Dataset):
    """Classification dataset with bbox crop + light jitter + optional full-image regularization."""

    def __init__(
        self,
        samples: List[Dict[str, Any]],
        img_size: int,
        train: bool,
        p_full: float = 0.02,
        train_expand_ratio: float = 0.10,
        train_expand_jitter: float = 0.02,
        jitter_scale_min: float = 0.95,
        jitter_scale_max: float = 1.10,
        jitter_shift_ratio: float = 0.05,
        eval_expand_ratio: float = 0.10,
        use_randaugment: bool = True,
        ra_num_ops: int = 2,
        ra_magnitude: int = 7,
    ) -> None:
        self.samples = samples
        self.img_size = int(img_size)
        self.train = bool(train)
        self.p_full = float(p_full)
        self.train_expand_ratio = float(train_expand_ratio)
        self.train_expand_jitter = float(train_expand_jitter)
        self.jitter_scale_min = float(jitter_scale_min)
        self.jitter_scale_max = float(jitter_scale_max)
        self.jitter_shift_ratio = float(jitter_shift_ratio)
        self.eval_expand_ratio = float(eval_expand_ratio)

        self.tf_train = build_cls_train_transform(
            img_size=self.img_size,
            use_randaugment=bool(use_randaugment),
            ra_num_ops=int(ra_num_ops),
            ra_magnitude=int(ra_magnitude),
        )
        self.tf_eval = build_cls_eval_transform(self.img_size)

    def __len__(self) -> int:
        return len(self.samples)

    def _load_pil(self, path: str) -> Image.Image:
        img = Image.open(path).convert("RGB")
        return img

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        s = self.samples[idx]
        image_path = s["image_path"]
        label = int(s["label"])
        bbox_xyxy = s.get("bbox_xyxy", None)

        if not os.path.exists(image_path):
            raise FileNotFoundError(image_path)

        img = self._load_pil(image_path)
        w, h = img.size

        if self.train:
            # p_full regularization: if bbox exists, sometimes ignore bbox and use the full image.
            use_full = (bbox_xyxy is None) or (np.random.rand() < self.p_full)
            if use_full:
                x = self.tf_train(img)
                return x, label

            x1, y1, x2, y2 = map(float, bbox_xyxy)
            b = bbox_from_xyxy(x1, y1, x2, y2)
            # small random expand to simulate detector distribution shift
            if self.train_expand_ratio > 0:
                lo = max(0.0, self.train_expand_ratio - max(0.0, self.train_expand_jitter))
                hi = self.train_expand_ratio + max(0.0, self.train_expand_jitter)
                expand_ratio = float(np.random.uniform(lo, hi))
                b = expand_bbox(b, expand_ratio=expand_ratio, width=w, height=h)
            b = jitter_bbox(
                b=b,
                jitter_scale_min=self.jitter_scale_min,
                jitter_scale_max=self.jitter_scale_max,
                jitter_shift_ratio=self.jitter_shift_ratio,
                width=w,
                height=h,
                rng=np.random,
            )
            if not is_valid_bbox(b):
                b = fallback_full_image_bbox(w, h)
            crop = img.crop(b.as_tuple())
            x = self.tf_train(crop)
            return x, label

        # eval / val
        if bbox_xyxy is None:
            x = self.tf_eval(img)
            return x, label

        x1, y1, x2, y2 = map(float, bbox_xyxy)
        b = bbox_from_xyxy(x1, y1, x2, y2)
        b = expand_bbox(b, expand_ratio=self.eval_expand_ratio, width=w, height=h)
        if not is_valid_bbox(b):
            b = fallback_full_image_bbox(w, h)
        crop = img.crop(b.as_tuple())
        x = self.tf_eval(crop)
        return x, label


