from __future__ import annotations

import os
import sys
from typing import Optional, Tuple

import torch


def _add_swin_repo_to_syspath(swin_repo_dir: str) -> None:
    swin_repo_dir = os.path.abspath(swin_repo_dir)
    if swin_repo_dir not in sys.path:
        sys.path.insert(0, swin_repo_dir)


def build_swinv2_from_yaml(
    yaml_path: str,
    swin_repo_dir: str,
    num_classes: int,
    img_size: int = 256,
    use_checkpoint: bool = False,
) -> Tuple[torch.nn.Module, object]:
    """Build SwinV2 model using official repo's config/build_model."""
    _add_swin_repo_to_syspath(swin_repo_dir)
    from config import _C  # type: ignore
    from models import build_model  # type: ignore

    cfg = _C.clone()
    cfg.defrost()
    cfg.merge_from_file(yaml_path)
    cfg.MODEL.NUM_CLASSES = int(num_classes)
    cfg.DATA.IMG_SIZE = int(img_size)
    cfg.TRAIN.USE_CHECKPOINT = bool(use_checkpoint)
    cfg.freeze()

    model = build_model(cfg)
    return model, cfg


def load_pretrained_swin_checkpoint(model: torch.nn.Module, ckpt_path: str) -> str:
    """Load official Swin checkpoint. The 22k/1k weights use `checkpoint['model']`."""
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    state_dict = checkpoint.get("model", checkpoint)

    # drop always-reinitialized buffers
    drop_keys = [k for k in state_dict.keys() if ("relative_position_index" in k) or ("relative_coords_table" in k) or ("attn_mask" in k)]
    for k in drop_keys:
        state_dict.pop(k, None)

    # drop classifier head if mismatch
    if hasattr(model, "head") and "head.weight" in state_dict and "head.bias" in state_dict:
        try:
            nc_pre = state_dict["head.weight"].shape[0]
            nc_cur = model.head.weight.shape[0]  # type: ignore[attr-defined]
            if nc_pre != nc_cur:
                state_dict.pop("head.weight", None)
                state_dict.pop("head.bias", None)
        except Exception:
            pass

    msg = model.load_state_dict(state_dict, strict=False)
    return str(msg)


