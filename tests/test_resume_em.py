"""Crash/resume test for run_em.py on synthetic data.

Run A: uninterrupted. Run B: killed hard as soon as a mid-M-step checkpoint exists, then the same command again.
PASS if B finishes from the checkpoint and its final model matches A's (up to float noise).
    python tests/test_resume_em.py
"""
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
OUT = ROOT / "runs" / "_resume_test"
shutil.rmtree(OUT, ignore_errors=True)
ARGS = ["--n", "400", "--iters", "2", "--steps0", "1100", "--steps", "1100", "--k_max", "256", "--threads", "3",
        "--seed", "7", "--out_root", str(OUT)]


def cmd(name):
    return [PY, str(ROOT / "experiments/run_em.py"), "--name", name] + ARGS


t = time.time()
subprocess.run(cmd("A"), check=True, capture_output=True)
print(f"run A (uninterrupted): {time.time() - t:.0f}s")

p = subprocess.Popen(cmd("B"), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
killed_at = None
while p.poll() is None:
    st = OUT / "B" / "state.pt"
    if st.exists():
        try:
            s = torch.load(st, weights_only=False)
            if s["phase"] == "m_mid" and s["it"] >= 1:
                p.kill()
                killed_at = (s["it"], s["phase"], s["m_done"])
                break
        except Exception:
            pass
    time.sleep(1)
p.wait()
print("run B killed at (round, phase, m-steps done):", killed_at)
r = subprocess.run(cmd("B"), capture_output=True, text=True)
resumed = any('"msg": "resume"' in line for line in r.stdout.splitlines())
print("run B restarted; resumed from checkpoint:", resumed, "| exit code", r.returncode)

a = torch.load(OUT / "A" / "model.pt")
b = torch.load(OUT / "B" / "model.pt")
diff = max((a[k].float() - b[k].float()).abs().max().item() for k in a)
done = (OUT / "B" / "DONE").exists() and not (OUT / "B" / "state.pt").exists()
print(f"max |param diff| A vs B = {diff:.2e}; B DONE and state cleaned: {done}")
again = subprocess.run(cmd("B"), capture_output=True, text=True)
print("re-running finished job:", again.stdout.strip()[:80])
ok = killed_at is not None and resumed and r.returncode == 0 and diff < 1e-3 and done
print("PASS" if ok else "FAIL")
