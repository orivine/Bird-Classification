import csv
import json
import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def read_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str, obj: Any) -> None:
    parent = os.path.dirname(path)
    if parent:
        ensure_dir(parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def append_jsonl(path: str, record: Dict[str, Any]) -> None:
    parent = os.path.dirname(path)
    if parent:
        ensure_dir(parent)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def setup_logger(name: str, log_file: Optional[str] = None) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if logger.handlers:
        return logger

    fmt = logging.Formatter("[%(asctime)s] %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    if log_file:
        parent = os.path.dirname(log_file)
        if parent:
            ensure_dir(parent)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger


@dataclass(frozen=True)
class BBoxRow:
    image_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    is_fallback: int


def read_bbox_csv(path: str) -> Dict[int, BBoxRow]:
    """Read bbox CSV produced by infer_det.py."""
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
                score=float(r.get("score", 0.0)),
                is_fallback=int(r.get("is_fallback", 0)),
            )
    return out


def write_bbox_csv(path: str, rows: Iterable[BBoxRow]) -> None:
    parent = os.path.dirname(path)
    if parent:
        ensure_dir(parent)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_id", "x1", "y1", "x2", "y2", "score", "is_fallback"])
        for r in rows:
            writer.writerow([r.image_id, r.x1, r.y1, r.x2, r.y2, r.score, r.is_fallback])


def write_pred_csv(path: str, rows: List[Tuple[int, int, float]]) -> None:
    """rows: (image_id, class_id, prob)"""
    parent = os.path.dirname(path)
    if parent:
        ensure_dir(parent)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_id", "class_id", "prob"])
        for image_id, class_id, prob in rows:
            writer.writerow([image_id, class_id, prob])


