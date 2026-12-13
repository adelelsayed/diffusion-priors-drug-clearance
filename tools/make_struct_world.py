"""Structurally mismatched synthetic test world (v3, ANALYSIS_PLAN R3.2): per-patient log-normal Q and V2 (SD 0.4 each)
around the population values, while every fitted model keeps Q and V2 fixed. Everything else as the default simulator.
    python tools/make_struct_world.py   ->  data/synth/test2k_struct_s505.pt
"""
import json
import sys
from dataclasses import asdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from scorepk import sim  # noqa: E402

cfg = sim.SimConfig(q_sd=0.4, v2_sd=0.4)
d = sim.generate(2000, seed=505, cfg=cfg)
torch.save(d, ROOT / "data/synth/test2k_struct_s505.pt")
(ROOT / "data/synth/struct_world_config.json").write_text(json.dumps(asdict(cfg), indent=1))
print("struct world: courses", len(d["end"]), "levels", int((d["lev_idx"] >= 0).sum()))
