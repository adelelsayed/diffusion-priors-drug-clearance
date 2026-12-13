import sys
from pathlib import Path

import numpy as np
import torch
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scorepk import pk  # noqa: E402

torch.set_default_dtype(torch.float64)


def ode_reference(cl_hourly, v1, doses, t_eval, q=pk.POP["q"], v2=pk.POP["v2"]):
    def rate(t):
        return sum(mg / dur for s, dur, mg in doses if s <= t < s + dur)

    def f(t, a):
        cl = cl_hourly[min(int(t), len(cl_hourly) - 1)]
        return [rate(t) - (cl + q) / v1 * a[0] + q / v2 * a[1], q / v1 * a[0] - q / v2 * a[1]]

    bps = sorted({0.0, *[x for s, d, _ in doses for x in (s, s + d)], *range(len(cl_hourly) + 1)})
    bps = [b for b in bps if b <= t_eval[-1]] + [t_eval[-1]]
    a = np.zeros(2)
    out = {}
    for lo, hi in zip(bps[:-1], bps[1:]):
        if hi <= lo:
            continue
        te = [t for t in t_eval if lo < t <= hi]
        grid = sorted(set(te) | {hi})
        sol = solve_ivp(f, (lo, hi), a, t_eval=grid, rtol=1e-10, atol=1e-10, method="LSODA")
        for t, y in zip(grid, sol.y[0]):
            if t in te:
                out[t] = y / v1
        a = sol.y[:, -1]
    return np.array([out[t] for t in t_eval])


def test_matches_ode_time_varying_cl():
    rng = np.random.default_rng(0)
    H = 72
    cl = np.exp(rng.normal(np.log(4.0), 0.4, H))
    doses = [(0.0, 1.5, 1750.0), (12.0, 1.0, 1000.0), (24.25, 1.25, 1250.0), (36.0, 1.0, 1000.0), (48.0, 2.0, 1500.0)]
    t_eval = [3.0, 11.75, 23.5, 30.0, 47.75, 60.0, 72.0]
    v1 = 55.0
    T = H * pk.STEPS_PER_HOUR
    r = torch.tensor(pk.infusion_rates(doses, T))[None]
    conc = pk.simulate(torch.tensor(cl)[None], torch.tensor([v1]), r)[0].numpy()
    got = conc[pk.time_to_step(t_eval)]
    ref = ode_reference(cl, v1, doses, t_eval)
    np.testing.assert_allclose(got, ref, rtol=1e-6)


def test_mass_balance_and_obs_idx():
    H = 48
    T = H * pk.STEPS_PER_HOUR
    doses = [(0.0, 1.0, 1000.0)]
    r = torch.tensor(pk.infusion_rates(doses, T))
    assert abs(r.sum().item() * pk.DT - 1000.0) < 1e-9
    cl = torch.full((2, H), 4.0)
    full = pk.simulate(cl, torch.tensor([50.0, 60.0]), r[None].repeat(2, 1))
    idx = torch.tensor([[3, 40, -1], [10, 20, 100]])
    sub = pk.simulate(cl, torch.tensor([50.0, 60.0]), r[None].repeat(2, 1), obs_idx=idx)
    assert torch.allclose(sub[0, :2], full[0, [3, 40]])
    assert sub[0, 2] == 0
    assert torch.allclose(sub[1], full[1, [10, 20, 100]])


def test_steady_state_auc():
    # AUC over a dosing interval at steady state = dose / CL (any compartment structure)
    H = 240
    T = H * pk.STEPS_PER_HOUR
    doses = [(12.0 * i, 1.0, 1000.0) for i in range(20)]
    r = torch.tensor(pk.infusion_rates(doses, T))[None]
    conc = pk.simulate(torch.full((1, H), 5.0), torch.tensor([58.4]), r)[0].numpy()
    k0, k1 = int(216 / pk.DT), int(228 / pk.DT)
    auc = conc[k0:k1].sum() * pk.DT
    assert abs(auc - 1000.0 / 5.0) / 200.0 < 0.01


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
