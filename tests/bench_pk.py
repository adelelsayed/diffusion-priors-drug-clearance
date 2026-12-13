"""Benchmark + equivalence check for pk.simulate (synthetic data only).

    python tests/bench_pk.py [--ref <OLD_REPO>/src]
Times simulate() on a realistic batch and, with --ref, checks the result against another implementation of the package.
"""
import argparse
import importlib
import sys
import time
from pathlib import Path

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--ref", default=None, help="src folder of the reference implementation")
ap.add_argument("--B", type=int, default=4096)
ap.add_argument("--threads", type=int, default=4)
a = ap.parse_args()
torch.set_num_threads(a.threads)
ROOT = Path(__file__).resolve().parents[1]


def load(src):
    for k in [k for k in sys.modules if k.startswith("scorepk")]:
        del sys.modules[k]
    sys.path.insert(0, str(src))
    pk = importlib.import_module("scorepk.pk")
    sys.path.pop(0)
    return pk


d = torch.load(ROOT / "data/synth/test2k_s202.pt", weights_only=False)
g = torch.Generator().manual_seed(0)
idx = torch.randint(0, len(d["end"]), (a.B,), generator=g)
rates = d["rates"][idx].float()
cl = torch.exp(torch.log(torch.tensor(4.0)) + 0.4 * torch.randn(a.B, 336, generator=g).cumsum(1) / 20)
v1 = 40 + 40 * torch.rand(a.B, generator=g)
obs = d["lev_idx"][idx]

pk_new = load(ROOT / "src")
res = {}
for name, pkm in [("new", pk_new)] + ([("ref", load(Path(a.ref)))] if a.ref else []):
    for mode, kw in (("full", {}), ("obs", {"obs_idx": obs})):
        pkm.simulate(cl[:64], v1[:64], rates[:64], **({"obs_idx": obs[:64]} if mode == "obs" else {}))   # warm-up
        t0 = time.perf_counter()
        out = pkm.simulate(cl, v1, rates, **kw)
        res[(name, mode)] = (time.perf_counter() - t0, out)
        print(f"{name:4s} {mode:4s}: {res[(name, mode)][0]:.3f} s for B={a.B}")
if a.ref:
    for mode in ("full", "obs"):
        x, y = res[("new", mode)][1], res[("ref", mode)][1]
        rel = ((x - y).abs() / y.abs().clamp(min=1e-3)).max().item()
        print(f"{mode}: max relative difference new vs ref = {rel:.2e}; speed-up x{res[('ref', mode)][0] / res[('new', mode)][0]:.2f}")
