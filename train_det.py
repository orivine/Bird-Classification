import argparse
import json
import os
import time
import datetime
from typing import Dict, List, Tuple

import torch
from torch.utils.data import DataLoader
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.faster_rcnn import FasterRCNN_ResNet50_FPN_Weights

from bird_pipeline.datasets.det_dataset import BirdDetDataset, det_collate_fn
from bird_pipeline.utils.io import append_jsonl, ensure_dir, setup_logger, write_json
from bird_pipeline.utils.seed import get_torch_device, seed_everything


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train single-class bird detector (Faster R-CNN).")
    p.add_argument(
        "--split_json",
        default="/data3/wwt/classification/splits/bird_train_val_seed42_v0.1.json",
        type=str,
    )
    p.add_argument("--batch_size", default=2, type=int)
    p.add_argument("--epochs", default=10, type=int)
    p.add_argument("--lr", default=0.005, type=float)
    p.add_argument("--momentum", default=0.9, type=float)
    p.add_argument("--weight_decay", default=0.0005, type=float)
    p.add_argument("--step_size", default=8, type=int)
    p.add_argument("--gamma", default=0.1, type=float)
    p.add_argument("--seed", default=42, type=int)
    p.add_argument("--num_workers", default=4, type=int)
    p.add_argument("--print_freq", default=20, type=int, help="Log every N train iterations.")
    p.add_argument("--device", default="", type=str)
    p.add_argument(
        "--output_dir",
        default="/data3/wwt/classification/outputs/det/frcnn_r50fpn_seed42",
        type=str,
    )
    return p.parse_args()


def iou_xyxy(a: torch.Tensor, b: torch.Tensor) -> float:
    # a,b: (4,)
    ax1, ay1, ax2, ay2 = a.tolist()
    bx1, by1, bx2, by2 = b.tolist()
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    iw = max(0.0, inter_x2 - inter_x1)
    ih = max(0.0, inter_y2 - inter_y1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return float(inter / union)


def save_checkpoint(path: str, state: Dict) -> None:
    parent = os.path.dirname(path)
    if parent:
        ensure_dir(parent)
    torch.save(state, path)


def _fmt_eta(seconds: float) -> str:
    if seconds < 0:
        seconds = 0.0
    return str(datetime.timedelta(seconds=int(seconds)))


def main() -> None:
    args = parse_args()
    ensure_dir(args.output_dir)
    logger = setup_logger("train_det", log_file=os.path.join(args.output_dir, "train.log"))
    seed_everything(args.seed, deterministic=False)

    device = get_torch_device(args.device)
    logger.info(f"Device: {device}")

    with open(args.split_json, "r", encoding="utf-8") as f:
        split = json.load(f)
    train_samples = split["train"]
    val_samples = split["val"]
    logger.info(f"Loaded split: train={len(train_samples)} val={len(val_samples)}")

    ds_train = BirdDetDataset(train_samples)
    ds_val = BirdDetDataset(val_samples)
    dl_train = DataLoader(
        ds_train,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=det_collate_fn,
    )
    dl_val = DataLoader(
        ds_val,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=det_collate_fn,
    )

    # Try COCO-pretrained weights first; if unavailable (e.g. offline), fall back to random init.
    try:
        model = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT, progress=False)
    except Exception as e:
        logger.warning(f"Failed to load COCO pretrained weights, fallback to weights=None. Error: {e}")
        model = fasterrcnn_resnet50_fpn(weights=None, progress=False)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes=2)  # background + bird
    model.to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.step_size, gamma=args.gamma)

    write_json(os.path.join(args.output_dir, "hparams.json"), vars(args))

    best_iou = 0.0
    for epoch in range(args.epochs):
        logger.info(f"========== Epoch {epoch + 1}/{args.epochs} ==========")
        model.train()
        t0 = time.time()
        running_loss = 0.0
        n_batches = 0
        end = time.time()

        for it, (images, targets) in enumerate(dl_train):
            images = [im.to(device) for im in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())

            optimizer.zero_grad(set_to_none=True)
            losses.backward()
            optimizer.step()

            running_loss += float(losses.item())
            n_batches += 1

            iter_time = time.time() - end
            end = time.time()
            if (it % int(args.print_freq)) == 0 or (it == len(dl_train) - 1):
                avg_time = (time.time() - t0) / max(1, it + 1)
                eta_epoch = avg_time * (len(dl_train) - it - 1)
                remaining_iters_total = ((args.epochs - epoch - 1) * len(dl_train)) + (len(dl_train) - it - 1)
                eta_total = avg_time * remaining_iters_total

                lr = float(optimizer.param_groups[0]["lr"])
                mem_mb = 0.0
                if torch.cuda.is_available() and str(device).startswith("cuda"):
                    mem_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

                loss_items = " ".join([f"{k}={float(v.item()):.3f}" for k, v in loss_dict.items()])
                logger.info(
                    f"Train iter [{it + 1}/{len(dl_train)}] "
                    f"loss={float(losses.item()):.4f} ({loss_items}) "
                    f"lr={lr:.2e} time={iter_time:.2f}s avg_time={avg_time:.2f}s "
                    f"eta_epoch={_fmt_eta(eta_epoch)} eta_total={_fmt_eta(eta_total)} "
                    f"mem={mem_mb:.0f}MB"
                )

        scheduler.step()
        train_loss = running_loss / max(1, n_batches)
        train_time = time.time() - t0

        # val IoU (top-1 box vs GT)
        model.eval()
        ious: List[float] = []
        with torch.no_grad():
            for images, targets in dl_val:
                images = [im.to(device) for im in images]
                outputs = model(images)
                pred = outputs[0]
                gt_box = targets[0]["boxes"][0]
                if pred.get("boxes") is None or pred["boxes"].numel() == 0:
                    ious.append(0.0)
                    continue
                scores = pred["scores"]
                best_idx = int(torch.argmax(scores).item())
                best_box = pred["boxes"][best_idx].detach().cpu()
                ious.append(iou_xyxy(best_box, gt_box))

        mean_iou = float(sum(ious) / max(1, len(ious)))
        is_best = mean_iou > best_iou
        if is_best:
            best_iou = mean_iou

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_mean_iou": mean_iou,
            "best_val_mean_iou": best_iou,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "time_sec": train_time,
        }
        append_jsonl(os.path.join(args.output_dir, "metrics.jsonl"), record)
        logger.info(
            f"Epoch[{epoch+1}/{args.epochs}] train_loss={train_loss:.4f} "
            f"val_mean_iou={mean_iou:.4f} best_iou={best_iou:.4f} time={train_time:.1f}s"
        )

        state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "best_iou": best_iou,
            "args": vars(args),
        }
        save_checkpoint(os.path.join(args.output_dir, "last.pth"), state)
        if is_best:
            save_checkpoint(os.path.join(args.output_dir, "best.pth"), state)
            logger.info(f"New best checkpoint saved: {os.path.join(args.output_dir, 'best.pth')}")


if __name__ == "__main__":
    main()


