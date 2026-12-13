"""Naive bedside rules as forecasters for level k >= 1 (no model, no physics):

  P1 persistence   : next level = previous level
  P2 dose-scaled   : previous level x (mg in the 24 h before this draw / mg in the 24 h before the previous draw)

Predictive distribution: point x exp(r), r drawn from the empirical log-ratio residuals log(y / point) of the
training rows (uncensored). Scored with the same metric code; per_row.npz uses evaluate.py row order (k = 0 rows NaN).

    python experiments/naive_rules.py --train <train.pt> --test <test.pt> --out <dir>
Prints only aggregate metrics.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from scorepk import metrics as mt, pk  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--train", required=True)
ap.add_argument("--test", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
W = int(24 / pk.DT)


def rows(d):
    nlev = (d["lev_idx"] >= 0).sum(1)
    course = torch.cat([torch.full((int(n),), i) for i, n in enumerate(nlev)])
    kk = torch.cat([torch.arange(int(n)) for n in nlev])
    lt, lv, lc, rates = d["lev_t"].numpy(), d["lev_v"].numpy(), d["lev_cens"].numpy(), d["rates"].numpy()
    p1 = np.full(len(kk), np.nan)
    p2 = np.full(len(kk), np.nan)
    for i, (c, k) in enumerate(zip(course.tolist(), kk.tolist())):
        if k == 0:
            continue
        prev = lv[c, k - 1]
        if lc[c, k - 1]:
            prev = 2.0                         # censored previous level: use LLOQ / 2
        p1[i] = prev
        s1, s0 = int(lt[c, k] / pk.DT), int(lt[c, k - 1] / pk.DT)
        m1 = rates[c, max(0, s1 - W):s1].sum()
        m0 = rates[c, max(0, s0 - W):s0].sum()
        p2[i] = prev * (float(np.clip(m1 / m0, 0.25, 4.0)) if m0 > 0 else 1.0)
    y = torch.tensor(lv[course.numpy(), kk.numpy()])
    cens = torch.tensor(lc[course.numpy(), kk.numpy()])
    return course, kk, y, cens, {"P1_persistence": p1, "P2_dose_scaled": np.clip(p2, 0.5, None)}


_, ktr, ytr, ctr, Ptr = rows(torch.load(a.train, weights_only=False))
course, kk, y, cens, P = rows(torch.load(a.test, weights_only=False))
gen = torch.Generator().manual_seed(0)
results, per = {}, {}
for name in P:
    ok = (ktr > 0).numpy() & ~ctr.numpy() & (ytr.numpy() > 0) & np.isfinite(Ptr[name])
    resid = np.log(ytr.numpy()[ok] / np.maximum(Ptr[name][ok], 0.1))
    sel = kk > 0
    pt = torch.tensor(np.maximum(P[name][sel.numpy()], 0.1))
    r = torch.tensor(resid)[torch.randint(0, len(resid), (int(sel.sum()), 128), generator=gen)]
    ys = (pt[:, None] * torch.exp(r)).float()
    results[name] = {"bayesian": mt.level_metrics(ys, y[sel], cens[sel], gen), "n_train_resid": int(ok.sum())}
    pr = mt.per_row(ys, y[sel], cens[sel])
    full = {k: np.full(len(kk), np.nan, np.float32) for k in pr}
    for k, v in pr.items():
        full[k][sel.numpy()] = v.numpy()
    per[name] = full
    b = results[name]["bayesian"]
    print(name, {k: round(b[k], 3) for k in ("CRPS", "MAPE", "RMSE", "R2", "cov80", "width80")})
(out / "metrics.json").write_text(json.dumps(results, indent=1))
np.savez_compressed(out / "per_row.npz", course=course.numpy(), k=kk.numpy(),
                    **{f"{m}__{k}": v for m, r in per.items() for k, v in r.items()})
