import argparse
import os
import time
import datetime
from typing import List, Tuple

import torch
from PIL import Image
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.faster_rcnn import FasterRCNN_ResNet50_FPN_Weights
from torchvision.transforms import functional as F

from bird_pipeline.utils.io import BBoxRow, setup_logger, write_bbox_csv
from bird_pipeline.utils.seed import get_torch_device


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run detector on test set and export bbox CSV.")
    p.add_argument("--ckpt", required=True, type=str, help="Path to detector checkpoint (best.pth/last.pth).")
    p.add_argument(
        "--test_dir",
        default="/data3/wwt/classification/dataset/test_DataSet",
        type=str,
    )
    p.add_argument("--score_thresh", default=0.5, type=float)
    p.add_argument("--limit", default=0, type=int, help="Only process first N test images (0 = all).")
    p.add_argument("--print_freq", default=50, type=int, help="Log every N images.")
    p.add_argument(
        "--out_csv",
        default="/data3/wwt/classification/outputs/bboxes/test_bboxes.csv",
        type=str,
    )
    p.add_argument("--device", default="", type=str)
    return p.parse_args()


def load_detector_weights(model: torch.nn.Module, ckpt_path: str) -> None:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt.get("model", ckpt)
    model.load_state_dict(state, strict=True)


def list_test_images(test_dir: str) -> List[int]:
    ids: List[int] = []
    for fn in os.listdir(test_dir):
        if not fn.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        stem = os.path.splitext(fn)[0]
        try:
            ids.append(int(stem))
        except Exception:
            continue
    return sorted(ids)


def main() -> None:
    args = parse_args()
    logger = setup_logger("infer_det")
    device = get_torch_device(args.device)

    model = fasterrcnn_resnet50_fpn(weights=None)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes=2)
    load_detector_weights(model, args.ckpt)
    model.to(device)
    model.eval()

    image_ids = list_test_images(args.test_dir)
    if args.limit and args.limit > 0:
        image_ids = image_ids[: int(args.limit)]
    logger.info(f"Found test images: {len(image_ids)}")

    rows: List[BBoxRow] = []
    t0 = time.time()
    with torch.no_grad():
        for idx, image_id in enumerate(image_ids):
            path = os.path.join(args.test_dir, f"{image_id}.jpg")
            img = Image.open(path).convert("RGB")
            w, h = img.size
            img_t = F.to_tensor(img).to(device)
            outputs = model([img_t])
            pred = outputs[0]

            is_fallback = 0
            score = 0.0
            if pred.get("boxes") is None or pred["boxes"].numel() == 0:
                is_fallback = 1
                x1, y1, x2, y2 = 0.0, 0.0, float(w), float(h)
            else:
                scores = pred["scores"].detach().cpu()
                best_idx = int(torch.argmax(scores).item())
                score = float(scores[best_idx].item())
                if score < float(args.score_thresh):
                    is_fallback = 1
                    x1, y1, x2, y2 = 0.0, 0.0, float(w), float(h)
                    score = float(score)
                else:
                    box = pred["boxes"][best_idx].detach().cpu().tolist()
                    x1, y1, x2, y2 = map(float, box)

            rows.append(
                BBoxRow(
                    image_id=int(image_id),
                    x1=float(x1),
                    y1=float(y1),
                    x2=float(x2),
                    y2=float(y2),
                    score=float(score),
                    is_fallback=int(is_fallback),
                )
            )

            if ((idx + 1) % int(args.print_freq)) == 0 or (idx == len(image_ids) - 1):
                elapsed = time.time() - t0
                done = idx + 1
                speed = done / max(1e-9, elapsed)
                remaining = len(image_ids) - done
                eta = remaining / max(1e-9, speed)
                logger.info(
                    f"Processed {done}/{len(image_ids)} images "
                    f"({speed:.2f} img/s) eta={str(datetime.timedelta(seconds=int(eta)))}"
                )

    write_bbox_csv(args.out_csv, rows)
    logger.info(f"Saved bbox csv to: {args.out_csv}")


if __name__ == "__main__":
    main()


