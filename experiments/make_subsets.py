"""Stratified, nested training subsets for the data-efficiency (learning-curve) experiment.

    python experiments/make_subsets.py --train <real_train.pt> --sizes 500,1000,2000,5000 --reps 3 --out <dir>
Strata: ICU vs ward x levels per course (1 / 2-3 / 4+) x admission-SCr tertile (plus 'missing'). For each repeat r
every stratum is shuffled once (seed r) and each size takes a proportional prefix (largest-remainder allocation), so
the subsets are nested (500 in 1000 in 2000 in 5000) and keep the full training set's mix.
Writes <out>/sub_<n>_r<r>.pt (course indices into the training tensor file). Prints aggregate counts only
(cells 1-10 suppressed); nothing patient-level.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from scorepk import ckpt  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--train", required=True)
ap.add_argument("--sizes", default="500,1000,2000,5000")
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--out", required=True)
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
sizes = [int(x) for x in a.sizes.split(",")]
if all((out / f"sub_{n}_r{r}.pt").exists() for n in sizes for r in range(a.reps)):
    print("subsets already exist, nothing to do")
    sys.exit(0)

d = torch.load(a.train, weights_only=False)
N = len(d["end"])
names = d["cov_names"]
X, M = d["X"].numpy(), d["M"].numpy()
icu = (X[:, names.index("icu")] > 0).astype(int)
nlev = (d["lev_idx"] >= 0).sum(1).numpy()
lev_band = np.where(nlev <= 1, 0, np.where(nlev <= 3, 1, 2))
scr, scr_ok = X[:, names.index("scr_adm")], M[:, names.index("scr_adm")] > 0
t1, t2 = np.quantile(scr[scr_ok], [1 / 3, 2 / 3])
scr_band = np.where(~scr_ok, 3, np.where(scr <= t1, 0, np.where(scr <= t2, 1, 2)))
stratum = icu * 100 + lev_band * 10 + scr_band
labels, counts = np.unique(stratum, return_counts=True)
sup = lambda v: "<11" if 0 < v < 11 else str(v)  # noqa: E731
print(f"training courses: {N}; strata: {len(labels)}")


def allocate(n):
    exact = counts * n / N
    k = np.floor(exact).astype(int)
    k[np.argsort(-(exact - k))[: n - k.sum()]] += 1        # largest remainder
    return k


for r in range(a.reps):
    rng = np.random.default_rng(1000 + r)
    perm = {lab: rng.permutation(np.where(stratum == lab)[0]) for lab in labels}
    for n in sizes:
        k = allocate(min(n, N))
        idx = np.sort(np.concatenate([perm[lab][:kk] for lab, kk in zip(labels, k)]))
        ckpt.atomic_save(torch.tensor(idx, dtype=torch.long), out / f"sub_{n}_r{r}.pt")
    if r == 0:
        for n in sizes:
            k = allocate(min(n, N))
            share_icu = sum(kk for lab, kk in zip(labels, k) if lab >= 100) / max(k.sum(), 1)
            print(f"size {n}: {k.sum()} courses, ICU share {share_icu:.3f} (full {icu.mean():.3f}); "
                  f"smallest non-empty stratum {sup(int(k[k > 0].min()))}")
print(f"wrote {len(sizes) * a.reps} subset files to {out}")
