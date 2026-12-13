"""Equivalence + speed of pk.simulate (hourly exact) vs pk.simulate_ref (per 15-min step). Synthetic data only.
    python tests/test_pk_fast.py
"""
import sys, time
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from scorepk import pk  # noqa: E402

torch.set_num_threads(3)
d = torch.load(ROOT / "data/synth/test2k_s202.pt", weights_only=False)
g = torch.Generator().manual_seed(0)
B = 8192
idx = torch.randint(0, len(d["end"]), (B,), generator=g)
rates = d["rates"][idx].float()
cl = torch.exp(torch.log(torch.tensor(4.0)) + 0.4 * torch.randn(B, 336, generator=g).cumsum(1) / 20).clamp(0.05, 50)
v1 = 40 + 40 * torch.rand(B, generator=g)
obs = d["lev_idx"][idx]
ok = True
for name, kw in (("full", {}), ("obs", {"obs_idx": obs}), ("odd length", {"obs_idx": torch.full((B, 1), 101)})):
    pk.simulate_ref(cl[:32], v1[:32], rates[:32], **{k: v[:32] for k, v in kw.items()})
    pk.simulate(cl[:32], v1[:32], rates[:32], **{k: v[:32] for k, v in kw.items()})
    t = time.perf_counter(); a = pk.simulate_ref(cl, v1, rates, **kw); ta = time.perf_counter() - t
    t = time.perf_counter(); b = pk.simulate(cl, v1, rates, **kw); tb = time.perf_counter() - t
    absd = (a - b).abs().max().item()
    rel = ((a - b).abs() / a.abs().clamp(min=0.1)).max().item()
    ok &= absd < 1e-3 and a.shape == b.shape
    print(f"{name:10s}: ref {ta:.2f}s  new {tb:.2f}s  speed-up x{ta / tb:.1f}  max |diff| {absd:.1e} mg/L  max rel {rel:.1e}  shape ok {a.shape == b.shape}")
print("PASS" if ok else "FAIL")
