from __future__ import annotations

from typing import Optional, Tuple

from PIL import Image, ImageOps
from torchvision import transforms
from torchvision.transforms import InterpolationMode

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMAGENET_MEAN_RGB255 = tuple(int(round(x * 255.0)) for x in IMAGENET_MEAN)


class PadToSquare:
    """Pad a PIL image to a square using a constant fill color."""

    def __init__(self, fill: Tuple[int, int, int] = IMAGENET_MEAN_RGB255) -> None:
        self.fill = fill

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        if w == h:
            return img
        if w > h:
            pad_total = w - h
            pad_top = pad_total // 2
            pad_bottom = pad_total - pad_top
            border = (0, pad_top, 0, pad_bottom)
        else:
            pad_total = h - w
            pad_left = pad_total // 2
            pad_right = pad_total - pad_left
            border = (pad_left, 0, pad_right, 0)
        return ImageOps.expand(img, border=border, fill=self.fill)


def build_cls_train_transform(
    img_size: int,
    use_randaugment: bool = True,
    ra_num_ops: int = 2,
    ra_magnitude: int = 7,
) -> transforms.Compose:
    """Unified train transform for both bbox-crop and full-image.\n\n    Pipeline (PIL): pad_to_square -> resize(256,bicubic) -> flip -> randaugment -> colorjitter\n    Pipeline (Tensor): to_tensor -> normalize -> random_erasing\n    """
    ops = [
        PadToSquare(fill=IMAGENET_MEAN_RGB255),
        transforms.Resize(int(img_size), interpolation=InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(p=0.5),
    ]
    if use_randaugment:
        ops.append(
            transforms.RandAugment(
                num_ops=int(ra_num_ops),
                magnitude=int(ra_magnitude),
                interpolation=InterpolationMode.BICUBIC,
            )
        )
    ops.extend(
        [
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.08), ratio=(0.3, 3.3), value="random"),
        ]
    )
    return transforms.Compose(ops)


def build_cls_train_transform_bbox(img_size: int) -> transforms.Compose:
    """Backward compatible alias."""
    return build_cls_train_transform(img_size=img_size)


def build_cls_train_transform_full(img_size: int) -> transforms.Compose:
    """Backward compatible alias.\n\n    Note: old full-image branch used RandomResizedCrop; we intentionally avoid aggressive cropping.\n    """
    return build_cls_train_transform(img_size=img_size)


def build_cls_eval_transform(img_size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            PadToSquare(fill=IMAGENET_MEAN_RGB255),
            transforms.Resize(int(img_size), interpolation=InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


