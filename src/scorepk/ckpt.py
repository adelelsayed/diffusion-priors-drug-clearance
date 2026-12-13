"""Crash-safe checkpointing helpers (atomic writes, RNG capture) shared by the experiment scripts.

Every write goes to <file>.tmp and is then moved over the target with os.replace, which is atomic on the same
volume: a crash, power loss or sleep during a save leaves either the old or the new file, never a torn one.
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import torch


def atomic_save(obj, path):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_text(text: str, path):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_json(obj, path):
    atomic_text(json.dumps(obj, indent=1), path)


def atomic_npz(path, **arrays):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def rng_state(gen: torch.Generator | None = None) -> dict:
    return {"torch": torch.get_rng_state(), "gen": gen.get_state() if gen is not None else None,
            "numpy": np.random.get_state(), "python": random.getstate()}


def set_rng_state(st: dict, gen: torch.Generator | None = None) -> None:
    torch.set_rng_state(st["torch"])
    if gen is not None and st.get("gen") is not None:
        gen.set_state(st["gen"])
    np.random.set_state(st["numpy"])
    random.setstate(st["python"])


def load(path):
    path = Path(path)
    return torch.load(path, weights_only=False) if path.exists() else None


def same_config(saved: dict, now: dict, ignore=("threads",)) -> list[str]:
    """Keys whose values differ between a saved run config and the current invocation (ignoring `ignore`)."""
    keys = (set(saved) | set(now)) - set(ignore)
    return sorted(k for k in keys if saved.get(k) != now.get(k))
