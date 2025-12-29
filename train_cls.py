import argparse
import copy
import json
import math
import os
import time
import datetime
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from bird_pipeline.datasets.cls_dataset import BirdClsDataset
from bird_pipeline.models.swinv2_factory import build_swinv2_from_yaml, load_pretrained_swin_checkpoint
from bird_pipeline.utils.io import append_jsonl, ensure_dir, setup_logger, write_json
from bird_pipeline.utils.meter import AverageMeter, top1_accuracy
from bird_pipeline.utils.seed import get_torch_device, seed_everything


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train SwinV2 bird classifier (bbox crop + light jitter + strong regularization).")
    p.add_argument(
        "--swin_cfg",
        default="/data3/wwt/classification/SwinV2-B/swinv2_base_patch4_window12to16_192to256_22kto1k_ft.yaml",
        type=str,
    )
    p.add_argument(
        "--pretrained_ckpt",
        default="/data3/wwt/classification/SwinV2-B/swinv2_base_patch4_window12to16_192to256_22kto1k_ft.pth",
        type=str,
    )
    p.add_argument(
        "--swin_repo",
        default="/data3/wwt/classification/Swin-Transformer-main",
        type=str,
        help="Path to Swin-Transformer-main repo.",
    )
    p.add_argument(
        "--split_json",
        default="/data3/wwt/classification/splits/bird_train_val_seed42_v0.1.json",
        type=str,
    )
    p.add_argument("--num_classes", default=70, type=int)
    p.add_argument("--img_size", default=256, type=int)
    p.add_argument("--batch_size", default=16, type=int)
    p.add_argument("--grad_accum", default=2, type=int)
    p.add_argument("--epochs", default=30, type=int)
    p.add_argument("--lr", default=5e-5, type=float)
    p.add_argument("--min_lr", default=1e-6, type=float)
    p.add_argument("--weight_decay", default=0.05, type=float)
    p.add_argument("--warmup_epochs", default=3, type=int)
    p.add_argument("--clip_grad", default=1.0, type=float)
    # bbox / crop strategy
    p.add_argument("--p_full", default=0.02, type=float, help="Prob to ignore bbox and use full image (regularization).")
    p.add_argument("--train_expand_ratio", default=0.10, type=float, help="Base bbox expand ratio for training.")
    p.add_argument("--train_expand_jitter", default=0.02, type=float, help="Plus/minus jitter on train_expand_ratio.")
    p.add_argument("--jitter_scale_min", default=0.95, type=float, help="BBox jitter scale min (allow shrink).")
    # keep backward compatibility: --jitter_scale is treated as max scale
    p.add_argument("--jitter_scale", "--jitter_scale_max", dest="jitter_scale_max", default=1.10, type=float, help="BBox jitter scale max.")
    p.add_argument("--jitter_shift", default=0.05, type=float, help="BBox jitter shift ratio.")
    p.add_argument("--eval_expand_ratio", default=0.10, type=float, help="Det bbox expand ratio for val/test.")
    # image-level augmentation
    p.add_argument("--no_randaugment", action="store_true", help="Disable RandAugment.")
    p.add_argument("--ra_num_ops", default=2, type=int, help="RandAugment num_ops.")
    p.add_argument("--ra_magnitude", default=5, type=int, help="RandAugment magnitude.")
    # batch-level regularization
    p.add_argument("--label_smoothing", default=0.1, type=float, help="Label smoothing for training (also used by mixup).")
    p.add_argument("--mixup_alpha", default=0.2, type=float, help="Mixup alpha (0 disables).")
    p.add_argument("--mixup_prob", default=0.5, type=float, help="Mixup probability.")
    # EMA
    p.add_argument("--no_ema", action="store_true", help="Disable model EMA.")
    p.add_argument("--ema_decay", default=0.9999, type=float, help="EMA decay.")
    p.add_argument("--seed", default=42, type=int)
    p.add_argument("--num_workers", default=32, type=int)
    p.add_argument("--print_freq", default=50, type=int, help="Log every N train iterations.")
    p.add_argument("--amp", action="store_true")
    p.add_argument("--use_checkpoint", action="store_true", help="Enable gradient checkpointing inside SwinV2.")
    p.add_argument("--resume", default="", type=str, help="Resume training from checkpoint (last/best).")
    p.add_argument(
        "--output_dir",
        default="/data3/wwt/classification/outputs/cls/swinv2b256_bboxmix_seed42",
        type=str,
    )
    p.add_argument("--device", default="", type=str, help="cuda/cpu/cuda:0 ... (default auto)")
    return p.parse_args()


def _worker_init_fn(worker_id: int) -> None:
    # ensure numpy randomness differs across workers
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed + worker_id)


def adjust_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for pg in optimizer.param_groups:
        pg["lr"] = lr


def lr_schedule(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_lr: float) -> float:
    if total_steps <= 0:
        return base_lr
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    if total_steps == warmup_steps:
        return base_lr
    t = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return float(min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * t)))


def save_checkpoint(path: str, state: Dict) -> None:
    parent = os.path.dirname(path)
    if parent:
        ensure_dir(parent)
    torch.save(state, path)


def _fmt_eta(seconds: float) -> str:
    if seconds < 0:
        seconds = 0.0
    return str(datetime.timedelta(seconds=int(seconds)))


class ModelEma:
    """Exponential Moving Average of model weights (kept as a separate model)."""

    def __init__(self, model: nn.Module, decay: float, device: torch.device) -> None:
        self.decay = float(decay)
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.ema.to(device)

    @torch.no_grad()
    def set(self, model: nn.Module) -> None:
        """Set EMA weights equal to current model weights."""
        self.ema.load_state_dict(model.state_dict(), strict=True)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        msd = model.state_dict()
        esd = self.ema.state_dict()
        d = self.decay
        for k, v in esd.items():
            mv = msd.get(k, None)
            if mv is None:
                continue
            if torch.is_floating_point(v):
                v.mul_(d).add_(mv.detach(), alpha=(1.0 - d))
            else:
                v.copy_(mv)


class SoftTargetCrossEntropy(nn.Module):
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # targets: (N, C) float distribution
        logp = torch.log_softmax(logits, dim=1)
        loss = (-targets * logp).sum(dim=1)
        return loss.mean()


def _one_hot(
    targets: torch.Tensor,
    num_classes: int,
    on_value: float,
    off_value: float,
) -> torch.Tensor:
    y = torch.full((targets.shape[0], num_classes), off_value, device=targets.device, dtype=torch.float32)
    y.scatter_(1, targets.view(-1, 1).long(), on_value)
    return y


def mixup_batch(
    images: torch.Tensor,
    targets: torch.Tensor,
    *,
    alpha: float,
    prob: float,
    num_classes: int,
    label_smoothing: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Batch-level mixup with soft targets.

    Always returns soft targets of shape (B, C) (with label smoothing). If mixup is not applied
    for this batch (by prob), images stay unchanged and targets become smoothed one-hot.
    """
    bs = int(images.shape[0])
    ls = float(max(0.0, label_smoothing))
    off_value = ls / float(num_classes)
    on_value = 1.0 - ls + off_value
    y1 = _one_hot(targets, num_classes=num_classes, on_value=on_value, off_value=off_value)

    if alpha <= 0 or prob <= 0:
        return images, y1

    if float(torch.rand(1).item()) > float(prob):
        return images, y1

    lam = float(np.random.beta(alpha, alpha))
    perm = torch.randperm(bs, device=images.device)
    images = images * lam + images[perm] * (1.0 - lam)
    y2 = _one_hot(targets[perm], num_classes=num_classes, on_value=on_value, off_value=off_value)
    targets_soft = y1 * lam + y2 * (1.0 - lam)
    return images, targets_soft


def load_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    ema: Optional[ModelEma] = None,
) -> Tuple[int, float, float, bool]:
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model"], strict=True)
    if "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    if "scaler" in ckpt and scaler is not None:
        scaler.load_state_dict(ckpt["scaler"])

    ema_loaded = False
    if ema is not None and ckpt.get("ema", None) is not None:
        ema.ema.load_state_dict(ckpt["ema"], strict=True)
        ema_loaded = True

    start_epoch = int(ckpt.get("epoch", -1)) + 1
    best_score_raw = float(ckpt.get("best_score_raw", ckpt.get("best_score", ckpt.get("best_acc", 0.0))))
    best_score_ema = float(ckpt.get("best_score_ema", 0.0))
    return start_epoch, best_score_raw, best_score_ema, ema_loaded


def main() -> None:
    args = parse_args()
    ensure_dir(args.output_dir)
    logger = setup_logger("train_cls", log_file=os.path.join(args.output_dir, "train.log"))

    seed_everything(args.seed, deterministic=False)
    device = get_torch_device(args.device)
    logger.info(f"Device: {device}")

    with open(args.split_json, "r", encoding="utf-8") as f:
        split = json.load(f)
    train_samples = split["train"]
    val_samples = split["val"]
    logger.info(f"Loaded split: train={len(train_samples)} val={len(val_samples)}")

    ds_train = BirdClsDataset(
        train_samples,
        img_size=args.img_size,
        train=True,
        p_full=args.p_full,
        train_expand_ratio=args.train_expand_ratio,
        train_expand_jitter=args.train_expand_jitter,
        jitter_scale_min=args.jitter_scale_min,
        jitter_scale_max=args.jitter_scale_max,
        jitter_shift_ratio=args.jitter_shift,
        eval_expand_ratio=args.eval_expand_ratio,
        use_randaugment=not bool(args.no_randaugment),
        ra_num_ops=args.ra_num_ops,
        ra_magnitude=args.ra_magnitude,
    )
    ds_val = BirdClsDataset(
        val_samples,
        img_size=args.img_size,
        train=False,
        p_full=0.0,
        eval_expand_ratio=args.eval_expand_ratio,
    )

    dl_train = DataLoader(
        ds_train,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        worker_init_fn=_worker_init_fn,
    )
    dl_val = DataLoader(
        ds_val,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    model, _cfg = build_swinv2_from_yaml(
        yaml_path=args.swin_cfg,
        swin_repo_dir=args.swin_repo,
        num_classes=args.num_classes,
        img_size=args.img_size,
        use_checkpoint=args.use_checkpoint,
    )
    logger.info(f"Built model: {model.__class__.__name__}")
    logger.info(f"Loading pretrained: {args.pretrained_ckpt}")
    msg = load_pretrained_swin_checkpoint(model, args.pretrained_ckpt)
    logger.info(f"Pretrained load msg: {msg}")

    model.to(device)

    use_mixup = (args.mixup_alpha > 0) and (args.mixup_prob > 0)
    if use_mixup:
        criterion_train = SoftTargetCrossEntropy()
        logger.info(f"Mixup enabled: alpha={args.mixup_alpha} prob={args.mixup_prob} label_smoothing={args.label_smoothing}")
    else:
        if float(args.label_smoothing) > 0:
            criterion_train = nn.CrossEntropyLoss(label_smoothing=float(args.label_smoothing))
        else:
            criterion_train = nn.CrossEntropyLoss()

    # validation loss (hard labels, deterministic)
    criterion_val = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=bool(args.amp))

    start_epoch = 0
    best_score_raw = 0.0
    best_score_ema = 0.0
    ema = None if bool(args.no_ema) else ModelEma(model, decay=float(args.ema_decay), device=device)
    if ema is not None:
        # make sure EMA starts equal to current model (after pretrained load)
        ema.set(model)
        logger.info(f"EMA enabled: decay={args.ema_decay}")
    if args.resume:
        logger.info(f"Resuming from: {args.resume}")
        start_epoch, best_score_raw, best_score_ema, ema_loaded = load_checkpoint(args.resume, model, optimizer, scaler, ema=ema)
        if ema is not None and not ema_loaded:
            # resume ckpt has no EMA weights; align EMA to current resumed model
            ema.set(model)
            logger.info("Resume checkpoint has no EMA; EMA reset to current model weights.")
        logger.info(
            f"Resume start_epoch={start_epoch} best_score_raw={best_score_raw:.4f} best_score_ema={best_score_ema:.4f}"
        )

    steps_per_epoch = math.ceil(len(dl_train) / max(1, args.grad_accum))
    total_steps = int(args.epochs * steps_per_epoch)
    warmup_steps = int(args.warmup_epochs * steps_per_epoch)
    logger.info(f"steps_per_epoch={steps_per_epoch} total_steps={total_steps} warmup_steps={warmup_steps}")

    write_json(os.path.join(args.output_dir, "hparams.json"), vars(args))

    global_step = start_epoch * steps_per_epoch
    for epoch in range(start_epoch, args.epochs):
        logger.info(f"========== Epoch {epoch + 1}/{args.epochs} ==========")
        model.train()
        loss_meter = AverageMeter()
        t0 = time.time()
        end = time.time()
        optimizer.zero_grad(set_to_none=True)

        for it, (images, targets) in enumerate(dl_train):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            if use_mixup:
                images, targets = mixup_batch(
                    images,
                    targets,
                    alpha=float(args.mixup_alpha),
                    prob=float(args.mixup_prob),
                    num_classes=int(args.num_classes),
                    label_smoothing=float(args.label_smoothing),
                )

            with torch.cuda.amp.autocast(enabled=bool(args.amp)):
                logits = model(images)
                loss = criterion_train(logits, targets)
                loss = loss / float(max(1, args.grad_accum))

            scaler.scale(loss).backward()

            if (it + 1) % max(1, args.grad_accum) == 0:
                # lr update per optimizer step
                lr = lr_schedule(global_step, total_steps, warmup_steps, args.lr, args.min_lr)
                adjust_lr(optimizer, lr)

                if args.clip_grad and args.clip_grad > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(args.clip_grad))

                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if ema is not None:
                    ema.update(model)

                global_step += 1

            loss_meter.update(loss.item() * float(max(1, args.grad_accum)), n=images.size(0))

            iter_time = time.time() - end
            end = time.time()
            if (it % int(args.print_freq)) == 0 or (it == len(dl_train) - 1):
                avg_time = (time.time() - t0) / max(1, it + 1)
                eta_epoch = avg_time * (len(dl_train) - it - 1)
                remaining_iters_total = ((args.epochs - epoch - 1) * len(dl_train)) + (len(dl_train) - it - 1)
                eta_total = avg_time * remaining_iters_total
                mem_mb = 0.0
                if torch.cuda.is_available() and str(device).startswith("cuda"):
                    mem_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
                logger.info(
                    f"Train iter [{it + 1}/{len(dl_train)}] "
                    f"loss={loss_meter.avg:.4f} lr={optimizer.param_groups[0]['lr']:.2e} "
                    f"time={iter_time:.2f}s avg_time={avg_time:.2f}s "
                    f"eta_epoch={_fmt_eta(eta_epoch)} eta_total={_fmt_eta(eta_total)} "
                    f"mem={mem_mb:.0f}MB"
                )

        train_time = time.time() - t0

        # validation (raw model)
        model.eval()
        val_acc_meter = AverageMeter()
        val_loss_meter = AverageMeter()
        with torch.no_grad():
            for images, targets in dl_val:
                images = images.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                with torch.cuda.amp.autocast(enabled=bool(args.amp)):
                    logits = model(images)
                    loss = criterion_val(logits, targets)
                acc = top1_accuracy(logits, targets)
                val_acc_meter.update(acc, n=images.size(0))
                val_loss_meter.update(loss.item(), n=images.size(0))

        val_acc_raw = float(val_acc_meter.avg)
        val_loss_raw = float(val_loss_meter.avg)

        val_acc_ema = None
        val_loss_ema = None
        if ema is not None:
            ema.ema.eval()
            acc_m = AverageMeter()
            loss_m = AverageMeter()
            with torch.no_grad():
                for images, targets in dl_val:
                    images = images.to(device, non_blocking=True)
                    targets = targets.to(device, non_blocking=True)
                    with torch.cuda.amp.autocast(enabled=bool(args.amp)):
                        logits = ema.ema(images)
                        loss = criterion_val(logits, targets)
                    acc = top1_accuracy(logits, targets)
                    acc_m.update(acc, n=images.size(0))
                    loss_m.update(loss.item(), n=images.size(0))
            val_acc_ema = float(acc_m.avg)
            val_loss_ema = float(loss_m.avg)

        is_best_raw = val_acc_raw > best_score_raw
        if is_best_raw:
            best_score_raw = val_acc_raw

        is_best_ema = False
        if val_acc_ema is not None:
            is_best_ema = val_acc_ema > best_score_ema
            if is_best_ema:
                best_score_ema = val_acc_ema

        record = {
            "epoch": epoch,
            "train_loss": float(loss_meter.avg),
            # keep old keys for backward compatibility (equal to raw)
            "val_loss": val_loss_raw,
            "val_top1_raw": val_acc_raw,
            "val_loss_raw": val_loss_raw,
            "best_val_top1_raw": best_score_raw,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "time_sec": train_time,
        }
        if val_acc_ema is not None and val_loss_ema is not None:
            record["val_loss_ema"] = val_loss_ema
            record["val_top1_ema"] = val_acc_ema
            record["best_val_top1_ema"] = best_score_ema
        append_jsonl(os.path.join(args.output_dir, "metrics.jsonl"), record)
        if val_acc_ema is None:
            logger.info(
                f"Epoch[{epoch+1}/{args.epochs}] done. train_loss={loss_meter.avg:.4f} "
                f"val_loss_raw={val_loss_raw:.4f} val_top1_raw={val_acc_raw*100:.2f}% best_raw={best_score_raw*100:.2f}% "
                f"time={train_time:.1f}s"
            )
        else:
            logger.info(
                f"Epoch[{epoch+1}/{args.epochs}] done. train_loss={loss_meter.avg:.4f} "
                f"val_top1_raw={val_acc_raw*100:.2f}% best_raw={best_score_raw*100:.2f}% "
                f"val_top1_ema={val_acc_ema*100:.2f}% best_ema={best_score_ema*100:.2f}% "
                f"time={train_time:.1f}s"
            )

        state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "best_score_raw": best_score_raw,
            "best_score_ema": best_score_ema,
            "args": vars(args),
        }
        if ema is not None:
            state["ema"] = ema.ema.state_dict()
        save_checkpoint(os.path.join(args.output_dir, "last.pth"), state)
        if is_best_raw:
            save_checkpoint(os.path.join(args.output_dir, "best.pth"), state)
            logger.info(f"New best RAW checkpoint saved: {os.path.join(args.output_dir, 'best.pth')}")

        if ema is not None and is_best_ema:
            # Save EMA weights into "model" field so inference scripts can load it directly.
            state_ema = {
                "model": ema.ema.state_dict(),
                "epoch": epoch,
                "best_score_raw": best_score_raw,
                "best_score_ema": best_score_ema,
                "args": vars(args),
            }
            save_checkpoint(os.path.join(args.output_dir, "best_ema.pth"), state_ema)
            logger.info(f"New best EMA checkpoint saved: {os.path.join(args.output_dir, 'best_ema.pth')}")


if __name__ == "__main__":
    main()


