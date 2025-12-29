import argparse
import csv
import datetime
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont


@dataclass(frozen=True)
class BBoxRow:
    image_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    is_fallback: int


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Draw detector bboxes on test images and save visualizations.")
    p.add_argument(
        "--test_dir",
        default="/data3/wwt/classification/dataset/test_DataSet",
        type=str,
        help="Directory containing test images (e.g., 1.jpg ... 1666.jpg).",
    )
    p.add_argument(
        "--bbox_csv",
        default="/data3/wwt/classification/outputs/bboxes/test_bboxes.csv",
        type=str,
        help="CSV with columns: image_id,x1,y1,x2,y2,score,is_fallback",
    )
    p.add_argument(
        "--out_dir",
        default="/data3/wwt/classification/dataset/test_DataSet_boxed",
        type=str,
        help="Output directory to save images with drawn boxes.",
    )
    p.add_argument("--det_color", default="lime", type=str, help="Box color for normal detections.")
    p.add_argument("--fallback_color", default="red", type=str, help="Box color for fallback boxes.")
    p.add_argument("--text_color", default="white", type=str, help="Text color.")
    p.add_argument("--draw_text", action="store_true", help="Draw image_id/score/fallback text on image.")
    p.add_argument("--skip_existing", action="store_true", help="Skip if output file already exists.")
    p.add_argument("--limit", default=0, type=int, help="Only process first N images (0 = all).")
    p.add_argument("--print_freq", default=50, type=int, help="Log every N images.")
    return p.parse_args()


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def read_bbox_csv(path: str) -> Dict[int, BBoxRow]:
    out: Dict[int, BBoxRow] = {}
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            image_id = int(r["image_id"])
            out[image_id] = BBoxRow(
                image_id=image_id,
                x1=float(r["x1"]),
                y1=float(r["y1"]),
                x2=float(r["x2"]),
                y2=float(r["y2"]),
                score=float(r.get("score", 0.0) or 0.0),
                is_fallback=int(r.get("is_fallback", 0) or 0),
            )
    return out


def scan_images(test_dir: str) -> Dict[int, str]:
    """Map image_id -> filepath by scanning directory."""
    out: Dict[int, str] = {}
    for fn in os.listdir(test_dir):
        if not fn.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        stem = os.path.splitext(fn)[0]
        try:
            image_id = int(stem)
        except Exception:
            continue
        out[image_id] = os.path.join(test_dir, fn)
    return out


def clamp(v: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, v)))


def sanitize_bbox(x1: float, y1: float, x2: float, y2: float, w: int, h: int) -> Tuple[float, float, float, float]:
    x1 = clamp(x1, 0.0, float(w))
    y1 = clamp(y1, 0.0, float(h))
    x2 = clamp(x2, 0.0, float(w))
    y2 = clamp(y2, 0.0, float(h))
    if x2 <= x1 or y2 <= y1:
        return (0.0, 0.0, float(w), float(h))
    return (x1, y1, x2, y2)


def _fmt_eta(seconds: float) -> str:
    if seconds < 0:
        seconds = 0.0
    return str(datetime.timedelta(seconds=int(seconds)))


def _try_load_font(size: int = 16) -> ImageFont.ImageFont:
    # Try common fonts; fallback to default.
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ]
    for p in candidates:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def main() -> None:
    args = parse_args()
    ensure_dir(args.out_dir)

    bbox_map = read_bbox_csv(args.bbox_csv)
    img_map = scan_images(args.test_dir)

    ids = sorted(set(bbox_map.keys()) & set(img_map.keys()))
    if args.limit and args.limit > 0:
        ids = ids[: int(args.limit)]

    missing_img = sorted(set(bbox_map.keys()) - set(img_map.keys()))
    if missing_img:
        print(f"[WARN] bbox_csv has {len(missing_img)} ids without image files in test_dir (show head): {missing_img[:10]}")

    missing_bbox = sorted(set(img_map.keys()) - set(bbox_map.keys()))
    if missing_bbox:
        print(f"[WARN] test_dir has {len(missing_bbox)} image files without bbox rows in csv (show head): {missing_bbox[:10]}")

    print(f"[INFO] Start drawing bboxes: n={len(ids)} out_dir={args.out_dir}")
    t0 = time.time()
    done = 0
    font = _try_load_font(size=18)

    for idx, image_id in enumerate(ids):
        in_path = img_map[image_id]
        out_path = os.path.join(args.out_dir, os.path.basename(in_path))
        if args.skip_existing and os.path.exists(out_path):
            done += 1
            continue

        row = bbox_map.get(image_id)
        if row is None:
            # no bbox row -> fallback to full image
            x1 = y1 = 0.0
            score = 0.0
            is_fallback = 1
        else:
            score = float(row.score)
            is_fallback = int(row.is_fallback)
            x1, y1, x2, y2 = row.x1, row.y1, row.x2, row.y2

        img = Image.open(in_path).convert("RGB")
        w, h = img.size

        if is_fallback == 1:
            x1, y1, x2, y2 = (0.0, 0.0, float(w), float(h))
        else:
            x1, y1, x2, y2 = sanitize_bbox(x1, y1, x2, y2, w=w, h=h)

        line_w = max(2, int(round(min(w, h) / 300.0)))
        line_w = min(line_w, 20)
        color = args.fallback_color if is_fallback == 1 else args.det_color

        draw = ImageDraw.Draw(img)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_w)

        if args.draw_text:
            text = f"id={image_id} score={score:.4f} fallback={is_fallback}"
            tx = float(max(0.0, min(float(w - 1), x1 + 3)))
            ty = float(max(0.0, min(float(h - 1), y1 + 3)))
            # text background for readability
            try:
                tb = draw.textbbox((tx, ty), text, font=font)
                tw, th = (tb[2] - tb[0]), (tb[3] - tb[1])
            except Exception:
                # Pillow<8 fallback (deprecated in newer versions, but ok as fallback)
                tw, th = draw.textsize(text, font=font)
            pad = 2
            bg = [tx, ty, min(float(w), tx + tw + 2 * pad), min(float(h), ty + th + 2 * pad)]
            draw.rectangle(bg, fill="black")
            draw.text((tx + pad, ty + pad), text, fill=args.text_color, font=font)

        # save
        ensure_dir(os.path.dirname(out_path))
        # keep extension; for jpeg, set quality
        ext = os.path.splitext(out_path)[1].lower()
        if ext in [".jpg", ".jpeg"]:
            img.save(out_path, quality=95)
        else:
            img.save(out_path)

        done += 1
        if ((idx + 1) % int(args.print_freq)) == 0 or (idx == len(ids) - 1):
            elapsed = time.time() - t0
            speed = done / max(1e-9, elapsed)
            eta = (len(ids) - done) / max(1e-9, speed)
            print(
                f"[INFO] {done}/{len(ids)} done | {speed:.2f} img/s | eta={_fmt_eta(eta)}",
                flush=True,
            )

    print(f"[INFO] Finished. Saved to: {args.out_dir}")


if __name__ == "__main__":
    main()


