"""Forecast and trajectory metrics.

Level forecasts are scored from predictive samples (posterior particles pushed through the PK model
plus the fitted residual-error model). Censored observations (< LLOQ) are excluded from point
metrics and kept for PIT/coverage with a randomised PIT inside the censored mass.
"""
from __future__ import annotations

import numpy as np
import torch


def crps_samples(samples: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Energy-form CRPS from samples [R, S] -> [R] (sorted-sample O(S log S) formula).
    v3: unbiased ("fair") estimator of 0.5 E|X - X'| over pairs i != j, divisor S(S-1); v2 used S^2 (V-statistic),
    which overstated CRPS by about 0.5 E|X - X'| / S and slightly penalised wider predictive distributions."""
    s, _ = torch.sort(samples, -1)
    S = s.shape[-1]
    t1 = (s - y[:, None]).abs().mean(-1)
    i = torch.arange(1, S + 1, dtype=s.dtype)
    t2 = ((2 * i - S - 1) * s).sum(-1) / (S * (S - 1))   # = 0.5 E|X - X'| (unbiased)
    return t1 - t2


def pit(samples, y, cens=None, gen=None):
    below = (samples < y[:, None]).float().mean(-1)
    eq = (samples == y[:, None]).float().mean(-1)
    u = torch.rand(len(y), generator=gen)
    p = below + u * eq
    if cens is not None:   # censored: true value somewhere below LLOQ -> uniform on [0, F(LLOQ)]
        p = torch.where(cens, u * below, p)
    return p


def level_metrics(samples, y, cens, gen=None) -> dict:
    """samples [R, S] predictive draws; y [R] observed; cens [R] bool."""
    ok = ~cens
    pred = samples.median(-1).values
    e = (pred - y)[ok]
    yy = y[ok]
    p = pit(samples, y, cens, gen)
    q = torch.quantile(samples, torch.tensor([0.025, 0.1, 0.9, 0.975, 0.25, 0.75]), dim=-1)
    return {
        "n": int(len(y)),
        "MAPE": float((e.abs() / yy).mean() * 100),
        "MPE": float((e / yy).mean() * 100),
        "RMSE": float((e ** 2).mean().sqrt()),
        "MAE": float(e.abs().mean()),
        "R2": float(1 - (e ** 2).sum() / ((yy - yy.mean()) ** 2).sum()),
        "CRPS": float(crps_samples(samples[ok], yy).mean()),
        "cov80": float(((y >= q[1]) & (y <= q[2]))[ok].float().mean()),
        "cov95": float(((y >= q[0]) & (y <= q[3]))[ok].float().mean()),
        "PIT_KS": float(ks_uniform(p.numpy())),
        "cov50": float(((y >= q[4]) & (y <= q[5]))[ok].float().mean()),
        "width80": float((q[2] - q[1])[ok].mean()),
        "width95": float((q[3] - q[0])[ok].mean()),
        "PIT_hist10": np.histogram(p.numpy(), bins=10, range=(0, 1))[0].tolist(),
        "within_20pct": float(((e.abs() / yy) <= 0.2).float().mean() * 100),
    }


def ks_uniform(u: np.ndarray) -> float:
    u = np.sort(u)
    n = len(u)
    if n == 0:
        return float("nan")
    i = np.arange(1, n + 1)
    return float(max((i / n - u).max(), (u - (i - 1) / n).max()))


def per_row(samples, y, cens):
    """Per-forecast quantities used for paired tests: APE, squared error, CRPS (NaN when censored)."""
    pred = samples.median(-1).values
    ape = ((pred - y).abs() / y * 100).masked_fill(cens, float("nan"))
    se = ((pred - y) ** 2).masked_fill(cens, float("nan"))
    crps = crps_samples(samples, y).masked_fill(cens, float("nan"))
    q = torch.quantile(samples, torch.tensor([0.1, 0.9]), dim=-1)
    pitv = pit(samples, y, cens)
    return {"ape": ape, "se": se, "crps": crps, "pit": pitv, "width80": (q[1] - q[0])}
