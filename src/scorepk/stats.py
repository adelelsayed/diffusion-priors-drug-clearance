"""Statistical comparison of methods.

Unit of analysis = course (forecast rows within a course are correlated): per-course mean of the
per-forecast loss, then
  * paired course-cluster bootstrap 95% CI of the mean difference (method - reference),
  * Wilcoxon signed-rank test on the per-course differences,
  * Holm-Bonferroni correction across the family of comparisons,
  * across seeds: mean +/- sd of the headline metric and an exact sign test on seed-level wins.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats as st


_GRP = None   # patient index per course index of the evaluated data file (set once per script; v3 cluster inference)


def set_groups(course_idx=None, grp=None, data=None):
    """Register the patient grouping: from a data dict with 'grp' (indexed by course), or from per-row arrays
    (course index, patient index) as stored in per_row.npz. Without 'grp' (v2 outputs, synthetic data) nothing changes."""
    global _GRP
    if data is not None:
        if "grp" in data:
            _GRP = np.asarray(data["grp"])
        return _GRP is not None
    if course_idx is None or grp is None:
        return False
    course_idx, grp = np.asarray(course_idx), np.asarray(grp)
    m = np.full(int(course_idx.max()) + 1, -1, dtype=np.int64)
    m[course_idx] = grp
    _GRP = m
    return True


def set_groups_npz(z):
    return set_groups(z["course"], z["grp"]) if "grp" in z.files else False


def per_course_mean(values: np.ndarray, course: np.ndarray):
    ok = ~np.isnan(values)
    ids, inv = np.unique(course[ok], return_inverse=True)
    s = np.bincount(inv, values[ok])
    c = np.bincount(inv)
    return ids, s / c


def paired(values_a, values_b, course, n_boot=2000, seed=0, cluster=None, n_perm=10000) -> dict:
    """values_*: per-forecast losses for the same rows (a = method, b = reference). Lower is better.

    Unit of analysis = course (per-course mean loss); d_i = course difference.
    cluster: optional per-row patient index. When given (v3 analysis plan), courses of the same patient are resampled
    together (patient-cluster bootstrap CI of mean(d)) and the p-value is a two-sided patient-level sign-flip
    permutation test of mean(d), i.e. the same quantity as the CI. Without it, courses are treated as independent.
    The Wilcoxon signed-rank p (typical course, not the mean) is always reported as a secondary statistic."""
    if cluster is None and _GRP is not None:
        cluster = _GRP[np.asarray(course)]
    ok = ~(np.isnan(values_a) | np.isnan(values_b))
    ids, ma = per_course_mean(np.where(ok, values_a, np.nan), course)
    _, mb = per_course_mean(np.where(ok, values_b, np.nan), course)
    d = ma - mb
    rng = np.random.default_rng(seed)
    if cluster is None:
        g = np.arange(len(d))
    else:
        cl = np.asarray(cluster)
        first = {}
        for c_, p_ in zip(np.asarray(course)[ok], cl[ok]):
            first.setdefault(int(c_), int(p_))
        _, g = np.unique(np.array([first[int(i)] for i in ids]), return_inverse=True)
    G = int(g.max()) + 1
    s_g = np.bincount(g, d, minlength=G)          # per-patient sum of course differences
    n_g = np.bincount(g, minlength=G).astype(float)
    pick = rng.integers(0, G, (n_boot, G))
    boots = s_g[pick].sum(1) / n_g[pick].sum(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    obs = abs(s_g.sum())
    signs = rng.choice([-1.0, 1.0], (n_perm, G))
    perm_p = float((1 + (np.abs(signs @ s_g) >= obs - 1e-12).sum()) / (n_perm + 1))
    w = st.wilcoxon(d, zero_method="wilcox") if np.any(d != 0) else None
    return {
        "n_courses": int(len(d)), "n_clusters": G,
        "mean_a": float(ma.mean()), "mean_b": float(mb.mean()),
        "diff": float(d.mean()), "ci95": [float(lo), float(hi)],
        "rel_diff_pct": float(d.mean() / mb.mean() * 100),
        "frac_courses_better": float((d < 0).mean()),
        "perm_p": perm_p,
        "p": perm_p if cluster is not None else (float(w.pvalue) if w is not None else 1.0),
        "wilcoxon_p": float(w.pvalue) if w is not None else 1.0,
    }


def holm(pvals: dict) -> dict:
    keys = sorted(pvals, key=pvals.get)
    m = len(keys)
    out, running = {}, 0.0
    for i, k in enumerate(keys):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        out[k] = running
    return out


def seed_summary(values: list[float], ref_values: list[float] | None = None) -> dict:
    v = np.asarray(values, float)
    rec = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "n_seeds": len(v)}
    if ref_values is not None:
        r = np.asarray(ref_values, float)
        wins = int((v < r).sum())
        n = len(v)
        rec["seed_wins"] = wins
        rec["sign_test_p"] = float(sum(math.comb(n, k) for k in range(wins, n + 1)) / 2 ** n)
    return rec
