import argparse

from bird_pipeline.datasets.bird_annotations import parse_train_dataset_mixed, read_classes_txt
from bird_pipeline.datasets.split import stratified_split, to_split_json
from bird_pipeline.utils.io import setup_logger, write_json


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stratified split for bird dataset (train/val).")
    p.add_argument(
        "--ann",
        default="/data3/wwt/classification/dataset/bird/trainDataSet_mixed.txt",
        type=str,
        help="Path to trainDataSet_mixed.txt",
    )
    p.add_argument(
        "--classes_txt",
        default="/data3/wwt/classification/dataset/bird/classes.txt",
        type=str,
        help="Path to classes.txt",
    )
    p.add_argument(
        "--images_root",
        default="/data3/wwt/classification/dataset/bird/images",
        type=str,
        help="Root dir for training images",
    )
    p.add_argument("--val_ratio", default=0.1, type=float)
    p.add_argument("--seed", default=42, type=int)
    p.add_argument(
        "--out_json",
        default="/data3/wwt/classification/splits/bird_train_val_seed42_v0.1.json",
        type=str,
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    logger = setup_logger("split")
    classes_map = read_classes_txt(args.classes_txt)
    samples = parse_train_dataset_mixed(args.ann, images_root=args.images_root, classes_map=classes_map)
    train, val = stratified_split(samples, val_ratio=args.val_ratio, seed=args.seed)

    meta = {
        "ann": args.ann,
        "classes_txt": args.classes_txt,
        "images_root": args.images_root,
        "val_ratio": args.val_ratio,
        "seed": args.seed,
        "num_train": len(train),
        "num_val": len(val),
        "num_total": len(samples),
    }
    out = to_split_json(train=train, val=val, meta=meta)
    write_json(args.out_json, out)
    logger.info(f"Saved split json to: {args.out_json}")
    logger.info(f"Train: {len(train)} | Val: {len(val)} | Total: {len(samples)}")


if __name__ == "__main__":
    main()


