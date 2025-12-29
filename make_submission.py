import argparse
import os
import time
import datetime
from typing import Dict, List, Optional, Tuple

import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset

from bird_pipeline.models.swinv2_factory import build_swinv2_from_yaml
from bird_pipeline.transforms.bbox_ops import bbox_from_xyxy, expand_bbox, fallback_full_image_bbox, is_valid_bbox
from bird_pipeline.transforms.img_transforms import build_cls_eval_transform
from bird_pipeline.utils.io import BBoxRow, ensure_dir, read_bbox_csv, setup_logger
from bird_pipeline.utils.meter import softmax_max_prob
from bird_pipeline.utils.seed import get_torch_device


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="End-to-end test inference and submission file generation.")
    p.add_argument("--cls_ckpt", required=True, type=str, help="Classifier checkpoint best.pth")
    p.add_argument(
        "--swin_cfg",
        default="/data3/wwt/classification/SwinV2-B/swinv2_base_patch4_window12to16_192to256_22kto1k_ft.yaml",
        type=str,
    )
    p.add_argument(
        "--swin_repo",
        default="/data3/wwt/classification/Swin-Transformer-main",
        type=str,
    )
    p.add_argument(
        "--test_dir",
        default="/data3/wwt/classification/dataset/test_DataSet",
        type=str,
    )
    p.add_argument(
        "--bbox_csv",
        default="/data3/wwt/classification/outputs/bboxes/test_bboxes.csv",
        type=str,
    )
    p.add_argument("--expand_ratio", default=0.10, type=float)
    p.add_argument("--img_size", default=256, type=int)
    p.add_argument("--batch_size", default=32, type=int)
    p.add_argument("--num_workers", default=4, type=int)
    p.add_argument("--limit", default=0, type=int, help="Only process first N images (0 = all).")
    p.add_argument("--print_freq", default=10, type=int, help="Log every N batches.")
    p.add_argument(
        "--tta",
        action="store_true",
        help="Enable test-time augmentation (2-view): original + horizontal flip, average logits.",
    )
    p.add_argument("--submit_name", default="09118000李飞飞", type=str)
    p.add_argument("--out_dir", default="/data3/wwt/classification/outputs/submissions", type=str)
    p.add_argument("--device", default="", type=str)
    return p.parse_args()


def load_model_weights(model: torch.nn.Module, ckpt_path: str) -> None:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt.get("model", ckpt)
    model.load_state_dict(state, strict=True)


class TestClsDataset(Dataset):
    def __init__(
        self,
        test_dir: str,
        img_size: int,
        bbox_map: Dict[int, BBoxRow],
        expand_ratio: float,
        limit: int = 0,
        tta: bool = False,
    ) -> None:
        self.test_dir = test_dir
        self.img_size = int(img_size)
        self.bbox_map = bbox_map
        self.expand_ratio = float(expand_ratio)
        self.tta = bool(tta)

        # Deterministic eval preprocess (must match training): pad_to_square -> resize(256,bicubic) -> to_tensor -> normalize
        self.tf = build_cls_eval_transform(self.img_size)

        ids: List[int] = []
        for fn in os.listdir(test_dir):
            if not fn.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            stem = os.path.splitext(fn)[0]
            try:
                ids.append(int(stem))
            except Exception:
                continue
        ids = sorted(ids)
        if limit and limit > 0:
            ids = ids[: int(limit)]
        self.image_ids = ids

    def _make_tta_views(self, img: Image.Image) -> torch.Tensor:
        """Return tensor of shape (2, C, H, W): original + horizontal flip."""
        v0 = self.tf(img)
        v1 = self.tf(ImageOps.mirror(img))
        return torch.stack([v0, v1], dim=0)

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, idx: int) -> Tuple[int, torch.Tensor]:
        image_id = self.image_ids[idx]
        path = os.path.join(self.test_dir, f"{image_id}.jpg")
        img = Image.open(path).convert("RGB")
        w, h = img.size

        row = self.bbox_map.get(image_id, None)
        if row is None:
            b = fallback_full_image_bbox(w, h)
            crop = img
        else:
            b = bbox_from_xyxy(row.x1, row.y1, row.x2, row.y2)
            b = expand_bbox(b, expand_ratio=self.expand_ratio, width=w, height=h)
            if not is_valid_bbox(b):
                b = fallback_full_image_bbox(w, h)
            crop = img.crop(b.as_tuple())

        if not self.tta:
            x = self.tf(crop)
            return image_id, x

        views = self._make_tta_views(crop)
        return image_id, views


def main() -> None:
    args = parse_args()
    logger = setup_logger("make_submission")
    device = get_torch_device(args.device)

    bbox_map: Dict[int, BBoxRow] = {}
    if args.bbox_csv and os.path.exists(args.bbox_csv):
        bbox_map = read_bbox_csv(args.bbox_csv)
        logger.info(f"Loaded bbox csv: {args.bbox_csv} (n={len(bbox_map)})")
    else:
        logger.info("bbox_csv not found; will fallback to full-image bbox for all test images.")

    model, _cfg = build_swinv2_from_yaml(
        yaml_path=args.swin_cfg,
        swin_repo_dir=args.swin_repo,
        num_classes=70,
        img_size=args.img_size,
        use_checkpoint=False,
    )
    load_model_weights(model, args.cls_ckpt)
    model.to(device)
    model.eval()

    ds = TestClsDataset(
        args.test_dir,
        args.img_size,
        bbox_map=bbox_map,
        expand_ratio=args.expand_ratio,
        limit=args.limit,
        tta=bool(args.tta),
    )
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    if args.tta:
        logger.info(
            f"Start end-to-end inference (TTA enabled, 2-view hflip): n_images={len(ds)} batch_size={args.batch_size}"
        )
    else:
        logger.info(f"Start end-to-end inference: n_images={len(ds)} batch_size={args.batch_size}")

    preds: List[Tuple[int, int, float]] = []
    t0 = time.time()
    seen = 0
    with torch.no_grad():
        for bi, (image_ids, images) in enumerate(dl):
            if args.tta:
                # images: (B, V, C, H, W) on CPU/pinned memory
                v = int(images.shape[1])
                logits_sum = None
                for vi in range(v):
                    x = images[:, vi].to(device, non_blocking=True)
                    out = model(x)
                    logits_sum = out if logits_sum is None else (logits_sum + out)
                logits = logits_sum / float(max(1, v))
            else:
                images = images.to(device, non_blocking=True)
                logits = model(images)
            probs = softmax_max_prob(logits).detach().cpu().tolist()
            pred_idx = torch.argmax(logits, dim=1).detach().cpu().tolist()
            for iid, pi, pr in zip(image_ids.tolist(), pred_idx, probs):
                class_id = int(pi) + 1
                preds.append((int(iid), class_id, float(pr)))

            seen += int(image_ids.shape[0])
            if ((bi + 1) % int(args.print_freq)) == 0 or (bi == len(dl) - 1):
                elapsed = time.time() - t0
                speed = seen / max(1e-9, elapsed)
                eta = (len(ds) - seen) / max(1e-9, speed)
                logger.info(
                    f"Infer batch [{bi + 1}/{len(dl)}] images={seen}/{len(ds)} "
                    f"({speed:.2f} img/s) eta={str(datetime.timedelta(seconds=int(eta)))}"
                )

    preds = sorted(preds, key=lambda x: x[0])

    ensure_dir(args.out_dir)
    out_path = os.path.join(args.out_dir, f"{args.submit_name}.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"{args.submit_name}\n")
        for image_id, class_id, _prob in preds:
            f.write(f"{image_id} {class_id}\n")

    logger.info(f"Saved submission file to: {out_path}")


if __name__ == "__main__":
    main()


