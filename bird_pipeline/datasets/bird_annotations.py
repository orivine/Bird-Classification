from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class BirdAnn:
    image_id: int
    rel_path: str
    image_path: str
    folder_name: str
    class_id: int  # 1..70
    label: int  # 0..69
    bbox_xyxy: Tuple[float, float, float, float]


def read_classes_txt(classes_txt: str) -> Dict[str, int]:
    """Return mapping: folder_name -> class_id (1-based)."""
    out: Dict[str, int] = {}
    with open(classes_txt, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            class_id = int(parts[0])
            folder = parts[1]
            out[folder] = class_id
    return out


def infer_class_id_from_folder(folder_name: str) -> Optional[int]:
    # folder_name like "001.Black_footed_Albatross"
    try:
        prefix = folder_name.split(".")[0]
        return int(prefix)
    except Exception:
        return None


def parse_train_dataset_mixed(
    ann_txt: str, images_root: str, classes_map: Optional[Dict[str, int]] = None
) -> List[BirdAnn]:
    """Parse `trainDataSet_mixed.txt`.\n\n    Format per line:\n      <id> <relative_path> <x1> <y1> <x2> <y2>\n    """
    out: List[BirdAnn] = []
    with open(ann_txt, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 6:
                # be tolerant: sometimes multiple spaces
                if len(parts) < 6:
                    continue
                parts = parts[:6]

            image_id = int(parts[0])
            rel_path = parts[1]
            x1, y1, x2, y2 = map(float, parts[2:6])
            folder = rel_path.split("/")[0]

            class_id: Optional[int] = None
            if classes_map and folder in classes_map:
                class_id = classes_map[folder]
            if class_id is None:
                class_id = infer_class_id_from_folder(folder)
            if class_id is None:
                raise ValueError(f"Cannot infer class_id for folder={folder} (rel_path={rel_path})")

            image_path = os.path.join(images_root, rel_path)
            out.append(
                BirdAnn(
                    image_id=image_id,
                    rel_path=rel_path,
                    image_path=image_path,
                    folder_name=folder,
                    class_id=int(class_id),
                    label=int(class_id) - 1,
                    bbox_xyxy=(x1, y1, x2, y2),
                )
            )
    return out


