"""Generate the 'imperfect records' synthetic world: same patients/physics as the main simulator, but the charted doses
and draw times contain realistic errors (SimConfig record-quality fields). Tests whether record errors alone make a
black-box forecaster beat physics-based priors, as observed on real data (2026-11-10).

    python experiments/make_synth_records.py [--only timing|missing|duration|drawtime|loading]
Writes data/synth/{train20k_rec_s111, val1k_rec_s313, test2k_rec_s212}.pt (all error types), or with --only one error
type at the same size: data/synth/{train20k_rec-<type>_s111, ...}.pt
"""
import json
import sys
from dataclasses import asdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from scorepk import sim  # noqa: E402

ALL = dict(rec_dose_bias_h=0.25, rec_dose_sd_h=0.75, p_dose_unrecorded=0.05, p_dose_phantom=0.03,
           dur_mult_sd=0.35, lev_time_sd_h=0.5, p_load_unrecorded=0.3)
GROUPS = {"timing": ("rec_dose_bias_h", "rec_dose_sd_h"), "missing": ("p_dose_unrecorded", "p_dose_phantom"),
          "duration": ("dur_mult_sd",), "drawtime": ("lev_time_sd_h",), "loading": ("p_load_unrecorded",)}
only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None
CFG = sim.SimConfig(**({k: ALL[k] for k in GROUPS[only]} if only else ALL))
tag = f"rec-{only}" if only else "rec"
out = ROOT / "data" / "synth"
for name, n, seed in ((f"train20k_{tag}_s111", 20000, 111), (f"val1k_{tag}_s313", 1000, 313), (f"test2k_{tag}_s212", 2000, 212)):
    d = sim.generate(n, seed=seed, cfg=CFG)
    torch.save(d, out / f"{name}.pt")
    print(name, "courses", n, "recorded/true dose mass", round(float(d["rates"].sum() / d["rates_true"].sum()), 3), flush=True)
(out / f"{tag}_world_config.json").write_text(json.dumps(asdict(CFG), indent=1))
