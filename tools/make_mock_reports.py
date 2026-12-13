"""SYNTHETIC mock of the v3 stage-4 report folders, to test tools/fill_tmlr_results.py before the real reports exist.
Uses runs/v3synth/eval_matched (synthetic): PopPK baselines + 3 FM seeds (named like the real runs) + the oracle as a stand-in
'other family'. Writes runs/xbook/mock_v3/{eval_baselines, real_main_s*, real_b3_s0, report_*}. Never touches real data."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "runs/v3synth/eval_matched"
OUT = ROOT / "runs/xbook/mock_v3"
shutil.rmtree(OUT, ignore_errors=True)
z = np.load(SRC / "per_row.npz")
m = json.loads((SRC / "metrics.json").read_text())
base = ("B0_PopPK_tvCrCl_IOV", "B1_PopPK_prior_only", "B2_constCL")
LOSS = ("ape", "se", "crps")          # the real data have no truth-based losses


def write(d, methods, rename=None):
    d.mkdir(parents=True, exist_ok=True)
    arr = {"course": z["course"], "k": z["k"], "grp": z["grp"]}
    met = {}
    for meth in methods:
        nm = (rename or {}).get(meth, meth)
        for l in LOSS:
            arr[f"{nm}__{l}"] = z[f"{meth}__{l}"]
        met[nm] = {p: {k: v for k, v in m[meth][p].items() if not k.startswith(("logCL", "AUC"))} for p in ("a_priori", "bayesian")}
    np.savez(d / "per_row.npz", **arr)
    (d / "metrics.json").write_text(json.dumps(met))


write(OUT / "eval_baselines", base)
for s in range(3):
    write(OUT / f"real_main_s{s}" / "eval", [f"FM_fm_s{s}"], {f"FM_fm_s{s}": f"FM_real_main_s{s}"})
write(OUT / "real_b3_s0" / "eval", ["ORACLE_FM_true_CL"], {"ORACLE_FM_true_CL": "B3_real_b3_s0"})
PY = sys.executable
R = str(OUT)
calls = [
    ["--runs", f"{R}/real_main_s*", "--group", f"FM={R}/real_main_s*", "--contrast", "FM:B0_PopPK_tvCrCl_IOV", "--out", f"{R}/report_f1_primary"],
    ["--runs", f"{R}/real_main_s*", "--group", f"FM={R}/real_main_s*", "--group", f"B3={R}/real_b3_s*", "--contrast", "FM:B3",
     "--out", f"{R}/report_f3_priors"],
    ["--runs", f"{R}/real_main_s*", "--runs", f"{R}/real_b3_s*", "--group", f"FM={R}/real_main_s*", "--group", f"B3={R}/real_b3_s*",
     "--contrast", "FM:B0_PopPK_tvCrCl_IOV", "--contrast", "B3:B0_PopPK_tvCrCl_IOV", "--out", f"{R}/report_descriptive_vs_b0"],
]
for c in calls:
    subprocess.run([PY, str(ROOT / "experiments/compare.py"), "--baselines", f"{R}/eval_baselines", *c], check=True, capture_output=True)
print("mock reports:", sorted(p.name for p in OUT.glob("report_*")))
