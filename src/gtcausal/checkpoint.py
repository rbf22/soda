"""Checkpoint helpers for resumable multi-day training."""
from __future__ import annotations

import torch


def save_checkpoint(path, model, optimizer=None, step=0, best_val=float("inf"), extra=None):
    ckpt = {"model": model.state_dict(), "step": int(step), "best_val": float(best_val)}
    if optimizer is not None:
        ckpt["optimizer"] = optimizer.state_dict()
    if extra is not None:
        ckpt["extra"] = extra
    torch.save(ckpt, path)


def load_checkpoint(path, model, optimizer=None, map_location="cpu"):
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt
