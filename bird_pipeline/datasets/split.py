from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import asdict
from typing import Dict, List, Tuple

from .bird_annotations import BirdAnn


def stratified_split(
    samples: List[BirdAnn],
    val_ratio: float,
    seed: int,
) -> Tuple[List[BirdAnn], List[BirdAnn]]:
    rng = random.Random(seed)
    by_class: Dict[int, List[BirdAnn]] = defaultdict(list)
    for s in samples:
        by_class[s.class_id].append(s)

    train: List[BirdAnn] = []
    val: List[BirdAnn] = []
    for class_id, items in sorted(by_class.items(), key=lambda x: x[0]):
        items = list(items)
        rng.shuffle(items)
        n = len(items)
        if n <= 1:
            # extremely unlikely; put it into train
            train.extend(items)
            continue
        val_n = max(1, int(round(n * val_ratio)))
        val_n = min(val_n, n - 1)
        val.extend(items[:val_n])
        train.extend(items[val_n:])

    # sort for reproducibility
    train = sorted(train, key=lambda x: x.image_id)
    val = sorted(val, key=lambda x: x.image_id)
    return train, val


def to_split_json(train: List[BirdAnn], val: List[BirdAnn], meta: Dict) -> Dict:
    return {
        "meta": meta,
        "train": [asdict(x) for x in train],
        "val": [asdict(x) for x in val],
    }


