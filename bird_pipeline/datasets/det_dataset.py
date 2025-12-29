from __future__ import annotations

import os
from typing import Any, Dict, List, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as F

from ..transforms.bbox_ops import bbox_from_xyxy, clamp_bbox, fallback_full_image_bbox, is_valid_bbox


class BirdDetDataset(Dataset):
    """Single-class detection dataset (bird=1). Each image has one GT bbox."""

    def __init__(self, samples: List[Dict[str, Any]]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        s = self.samples[idx]
        image_path = s["image_path"]
        image_id = int(s.get("image_id", idx))
        bbox_xyxy = s.get("bbox_xyxy", None)

        if not os.path.exists(image_path):
            raise FileNotFoundError(image_path)

        img = Image.open(image_path).convert("RGB")
        w, h = img.size
        img_t = F.to_tensor(img)  # float [0,1]

        if bbox_xyxy is None:
            b = fallback_full_image_bbox(w, h)
        else:
            x1, y1, x2, y2 = map(float, bbox_xyxy)
            b = bbox_from_xyxy(x1, y1, x2, y2)
            b = clamp_bbox(b, width=w, height=h)
            if not is_valid_bbox(b):
                b = fallback_full_image_bbox(w, h)

        boxes = torch.tensor([list(b.as_tuple())], dtype=torch.float32)
        labels = torch.tensor([1], dtype=torch.int64)  # bird
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        iscrowd = torch.zeros((1,), dtype=torch.int64)

        target: Dict[str, torch.Tensor] = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([image_id], dtype=torch.int64),
            "area": area,
            "iscrowd": iscrowd,
        }
        return img_t, target


def det_collate_fn(batch):
    images, targets = zip(*batch)
    return list(images), list(targets)


