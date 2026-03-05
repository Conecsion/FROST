# my_project/utils/checkpoint.py

from pathlib import Path
from typing import Optional, Dict, Any

import torch
from FROST.utils.distributed import is_main_process


def save_checkpoint(
    path: str | Path,
    model,
    optimizer=None,
    scheduler=None,
    step: Optional[int] = None,
    extra: Optional[Dict[str, Any]] = None,
):
    """
    保存 checkpoint（非 DeepSpeed）
    """
    if not is_main_process():
        return

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    state = {
        "model": model.state_dict(),
    }

    if optimizer is not None:
        state["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        state["scheduler"] = scheduler.state_dict()
    if step is not None:
        state["step"] = step
    if extra is not None:
        state["extra"] = extra

    torch.save(state, path)


def load_checkpoint(
    path: str | Path,
    model,
    optimizer=None,
    scheduler=None,
    map_location="cpu",
):
    ckpt = torch.load(path, map_location=map_location)

    model.load_state_dict(ckpt["model"])

    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None and "scheduler" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler"])

    return ckpt.get("step", None), ckpt.get("extra", None)

def save_ds_checkpoint(engine, ckpt_dir, tag=None):
    """
    engine: deepspeed.DeepSpeedEngine
    """
    if not is_main_process():
        return
    engine.save_checkpoint(ckpt_dir, tag=tag)


def load_ds_checkpoint(engine, ckpt_dir, tag=None):
    engine.load_checkpoint(ckpt_dir, tag=tag)


