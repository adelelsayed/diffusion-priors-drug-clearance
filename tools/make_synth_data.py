"""Regenerate the synthetic datasets used by the paper (data/synth/). No credentials needed.

    python tools/make_synth_data.py            # train20k_s101, val1k_s303, test2k_s202, test2k_mismatch_s404
    python experiments/make_synth_records.py   # record-error worlds (separate script)
    python tools/make_struct_world.py          # structural-mismatch world (test2k_struct_s505)

The regenerated files match the ones used in the study up to floating-point rounding of the PK solver (max level difference
about 2e-4 mg/L, checked on test2k_s202 on 2026-11-20).
"""
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from scorepk import sim  # noqa: E402

OUT = ROOT / "data" / "synth"
OUT.mkdir(parents=True, exist_ok=True)
# distribution-shift test world: more AKI, less recovery, more drift, larger and heavier-tailed level error (stored in the file as sim_config)
MISMATCH = sim.SimConfig(p_aki_base=0.25, p_recover=0.4, ou_sd=0.15, prop_err=0.18, add_err=2.5, t_df=3.0)
for name, n, seed, cfg in (("train20k_s101", 20000, 101, None), ("val1k_s303", 1000, 303, None), ("test2k_s202", 2000, 202, None),
                           ("test2k_mismatch_s404", 2000, 404, MISMATCH)):
    d = sim.generate(n, seed=seed, cfg=cfg)
    if cfg is not None:
        d["sim_config"] = {k: v for k, v in vars(cfg).items() if k in json.loads(json.dumps(vars(cfg)))}
    torch.save(d, OUT / f"{name}.pt")
    print(name, json.dumps(sim.summary(d)))
