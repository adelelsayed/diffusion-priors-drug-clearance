"""Run a plan of shell commands with N parallel workers; crash-safe and resumable.

    python experiments/jobqueue.py experiments/plan_real_v2.txt --workers 3 --logs <dir> [--retries 2]

Plan file: one command per line. Lines starting with '#' are comments, except '#BARRIER', which makes every later job
wait until all earlier jobs have finished OK (dependencies, e.g. reports after all runs).
State: finished commands are appended to <plan>.done; a lock file stops two runners on the same plan; a status
file (<logs>/<plan>.status.json) is rewritten every few seconds. Each job's own output goes to <logs>/<tag>.out
(appended, so the history of a resumed job is kept). The jobs themselves checkpoint and resume, so re-running this
command after a crash, restart or shutdown continues where everything stopped.
Failed jobs are retried (default 2 times); the failure printout contains only the exception type and code locations.
"""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

plan = Path(sys.argv[1])
arg = lambda k, d: type(d)(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d  # noqa: E731
workers = arg("--workers", 2)
retries = arg("--retries", 2)
PY = r"python"
root = Path(__file__).resolve().parents[1]
logs = Path(arg("--logs", str(root / "runs" / "queue_logs")))
logs.mkdir(parents=True, exist_ok=True)
done_file = plan.with_suffix(".done")
status_file = logs / f"{plan.stem}.status.json"
lock = logs / f"{plan.stem}.lock"


def pid_alive(pid):
    try:
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
        return str(pid) in out
    except Exception:
        return False


if lock.exists():
    try:
        old = int(lock.read_text().strip())
    except ValueError:
        old = -1
    if old > 0 and old != os.getpid() and pid_alive(old):
        sys.exit(f"another runner (PID {old}) is already working on {plan.name}")
lock.write_text(str(os.getpid()))


def read_plan():
    jobs, stage = [], 0
    for line in plan.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        if s.upper().startswith("#BARRIER"):
            stage += 1
            continue
        if s.startswith("#"):
            continue
        jobs.append((stage, s))
    return jobs


def done_set():
    return set(done_file.read_text(encoding="utf-8").splitlines()) if done_file.exists() else set()


def tag_of(i, j):
    m = re.search(r"--(?:name|out) (\S+)", j)
    return re.sub(r"[\\/:]", "_", m.group(1))[-80:] if m else f"job{i:03d}"


running, fails, started_ok = [], {}, set()
t_start = time.time()
jobs = read_plan()
print(f"{time.strftime('%H:%M:%S')} plan {plan.name}: {len(jobs)} jobs, {len(jobs) - len(done_set() & {j for _, j in jobs})} to run, "
      f"{workers} workers", flush=True)
try:
    while True:
        jobs = read_plan()                                  # edits to the plan take effect without a restart
        done = done_set()
        running_cmds = {r[1] for r in running}
        blocked_stage = min([st for st, j in jobs if j not in done] or [10 ** 9])
        given_up = {j for j, n in fails.items() if n > retries}
        # a stage may start only when every job of all earlier stages is done
        eligible = [(i, st, j) for i, (st, j) in enumerate(jobs)
                    if j not in done and j not in running_cmds and j not in given_up and st <= blocked_stage]
        while eligible and len(running) < workers:
            i, st, j = eligible.pop(0)
            tag = tag_of(i, j)
            f = open(logs / f"{tag}.out", "a", encoding="utf-8")
            f.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} start (attempt {fails.get(j, 0) + 1}) =====\n")
            f.flush()
            cmd = re.sub(r"(^|&&\s*)python ", lambda m: f'{m.group(1)}"{PY}" ', j)
            p = subprocess.Popen(cmd, shell=True, cwd=root, stdout=f, stderr=subprocess.STDOUT)
            running.append((i, j, p, f, time.time(), tag))
            print(time.strftime("%H:%M:%S"), "START", i, tag, flush=True)
        for r in list(running):
            i, j, p, f, t0, tag = r
            if p.poll() is None:
                continue
            f.close()
            running.remove(r)
            mins = (time.time() - t0) / 60
            if p.returncode == 0:
                with open(done_file, "a", encoding="utf-8") as g:
                    g.write(j + "\n")
                print(time.strftime("%H:%M:%S"), "OK", i, tag, f"{mins:.1f} min", flush=True)
            else:
                fails[j] = fails.get(j, 0) + 1
                print(time.strftime("%H:%M:%S"), f"FAIL({p.returncode})", i, tag, f"{mins:.1f} min",
                      f"(attempt {fails[j]}/{retries + 1})", flush=True)
                try:   # sanitized diagnosis: exception type + code locations only (no message text)
                    txt = Path(logs / f"{tag}.out").read_text(encoding="utf-8", errors="replace").split("===== ")[-1].splitlines()
                    exc = [l.split(":")[0] for l in txt if re.match(r"^[A-Za-z_.]+(Error|Exception)", l)]
                    frames = [re.sub(r'File "([^"]+)"', lambda m: Path(m.group(1)).name, l.strip())
                              for l in txt if l.strip().startswith('File "')][-4:]
                    print("   [diag] error type:", exc[-1] if exc else "unknown", flush=True)
                    for fr in frames:
                        print("   [diag]   at", fr, flush=True)
                except Exception:
                    pass
        done = done_set()
        given_up = {j for j, n in fails.items() if n > retries}
        blocked_stage = min([st for st, j in jobs if j not in done] or [10 ** 9])     # refresh after completions
        n_done = sum(1 for _, j in jobs if j in done)
        status = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "jobs": len(jobs), "done": n_done,
                  "running": [r[5] for r in running], "failed_gave_up": sorted(tag_of(0, j) for j in given_up),
                  "stage_waiting": blocked_stage, "elapsed_h": round((time.time() - t_start) / 3600, 2)}
        tmp = status_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(status, indent=1), encoding="utf-8")
        os.replace(tmp, status_file)
        remaining = [j for _, j in jobs if j not in done and j not in given_up]
        if not running and (not remaining or not any(j not in done and j not in given_up and st <= blocked_stage
                                                      for st, j in jobs)):
            break
        time.sleep(5)
finally:
    lock.unlink(missing_ok=True)
gave_up = sorted(tag_of(0, j) for j, n in fails.items() if n > retries)
print(time.strftime("%H:%M:%S"), "QUEUE DONE" if not gave_up else f"QUEUE STOPPED: {len(gave_up)} job(s) failed {retries + 1}x: {gave_up}",
      flush=True)
