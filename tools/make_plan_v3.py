"""Write experiments/plan_real_v3.txt: the complete v3 re-run on real MIMIC (ANALYSIS_PLAN.md amendment R3, 2026-11-19).

    python tools/make_plan_v3.py [--threads 3] [--derived <DATA_DIR>]

Why v3: an independent pre-submission review found a non-causal covariate ('ICU' = any ICU-charted dose during the course),
non-causal thinning of bedside events, courses treated as independent although patients contribute several courses, and
PopPK refits on a 600-course subsample. v3 fixes these in code, freezes every specification below BEFORE any v3 run, and
re-runs everything into <derived>/runs_v3 from tensors rebuilt into <derived>/tensors_v3. v2 outputs are left untouched.

Stages ('#BARRIER' = wait for all earlier jobs):
  0  rebuild tensors (causal ICU flag, causal event thinning, patient grouping) + half splits + learning-curve subsets
  1  training: FM, B3, M1, M2, M3, SDE, SDE2 (5 seeds), M4 (5 seeds), PopPK refits on ALL training courses (B0-local, M5),
     half-data FMs, ablations (6 x 3 seeds), learning curve (FM, B3, M4 x 4 sizes x 3 repeats) + PopPK refit per subset,
     strict-dose sensitivity
  2  evaluations: PopPK baselines (test + validation), learned priors on validation (fallback), arm C (full lambda grid,
     chosen on validation), physics quantiles, sensitivity re-evaluations, per-subset PopPK evaluations, M4 validation scoring
  3  M4 + physics feature (5 seeds)
  4  aggregate reports: one compare.py call per pre-specified Holm family, subgroups, diagnostics, SDE parameters, hybrids,
     ablations, learning curve + fallback, robustness
Every job checkpoints and resumes; the runner skips finished jobs.
"""
import argparse
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--threads", type=int, default=3)
ap.add_argument("--derived", default="<DATA_DIR>")
a = ap.parse_args()
TH = a.threads
D = a.derived.rstrip("/\\").replace("\\", "/")
T, R, TS = f"{D}/tensors_v3", f"{D}/runs_v3", f"{D}/tensors_v3_strict"
base = f"--train {T}/real_train.pt --val {T}/real_val.pt --n 0 --out_root {R}"
EV = f"python experiments/evaluate.py --threads {TH} --data {T}/real_test.pt --train {T}/real_train.pt"
EVV = f"python experiments/evaluate.py --threads {TH} --data {T}/real_val.pt --train {T}/real_train.pt"
B0 = "B0_PopPK_tvCrCl_IOV"
SEEDS = range(5)
LAMBDAS = "0.25,0.5,1,2,3,5,10"          # arm C grid, fixed in advance (lambda = 0, unguided FM, is always a candidate)
PP_ITER = 600                            # Nelder-Mead iterations for the PopPK refits (v2: 250)


def em_job(name, args="", env="", train=None, evaluate=True):
    pre = f"set SCOREPK_KNOT_H={env}&& " if env else ""
    b = base if train is None else base.replace(f"{T}/real_train.pt", train)
    j = f"{pre}python experiments/run_em.py --threads {TH} --name {name} {b} {args}".rstrip()
    if evaluate:
        j += f" && {pre}{EV} --baselines none --flow {R}/{name} --out {R}/{name}/eval"
    return j


def bb_job(name, args=""):
    return (f"python experiments/run_blackbox.py --threads {TH} --name {name} --train {T}/real_train.pt --val {T}/real_val.pt "
            f"--test {T}/real_test.pt --n 0 --out_root {R} {args}").rstrip()


def pp_fit(out, extra=""):
    return (f"python experiments/fit_b0_local.py --train {T}/real_train.pt --val {T}/real_val.pt --n_fit 0 --k 128 "
            f"--maxiter {PP_ITER} --threads {TH} {extra} --out {out}").replace("  ", " ")


SUB = f"{T}/subsets"
SIZES = (500, 1000, 2000, 5000)
J = ["# ===== stage 0: rebuild tensors (v3 fixes), half splits, learning-curve subsets =====",
     f"python src/build_dataset.py {D} {T} && python experiments/split_half.py {T}/real_train.pt {T}/real_trainA.pt {T}/real_trainB.pt "
     f"&& python experiments/make_subsets.py --train {T}/real_train.pt --sizes {','.join(map(str, SIZES))} --reps 3 --out {SUB}",
     "#BARRIER",
     "# ===== stage 1: training =====",
     "# PopPK refits on ALL training courses (long; started first)",
     pp_fit(f"{R}/b0_local"), pp_fit(f"{R}/m5_gp", "--gp")]
zoo = {"real_main": "", "real_b3": "--prior_type gauss_nn", "real_m1": "--prior_type mdn", "real_m2": "--prior_type diffusion",
       "real_m3": "--prior_type coupling", "real_sde": "--prior_type sde", "real_sde2": "--prior_type sde2"}
for s in SEEDS:                                   # seed-major: every family gets seed 0 first
    for nm, args in zoo.items():
        J.append(em_job(f"{nm}_s{s}", f"--seed {s} {args}".strip()))
    J.append(bb_job(f"real_m4_s{s}", f"--seed {s}"))
J.append("# arm C sensitivity: a black box WITHOUT earlier levels as guide (avoids counting earlier levels twice)")
for s in SEEDS:
    J.append(bb_job(f"real_m4np_s{s}", f"--seed {s} --no_prev_levels"))
J.append("# M4 + physics: two half-data flows for cross-fitting")
J.append(em_job("real_fmA_s0", "--seed 0", train=f"{T}/real_trainA.pt", evaluate=False))
J.append(em_job("real_fmB_s0", "--seed 0", train=f"{T}/real_trainB.pt", evaluate=False))
J.append("# ablations (3 seeds)")
for s in range(3):
    J += [em_job(f"real_abl_noscr_s{s}", f"--seed {s} --no_scr"), em_job(f"real_abl_nots_s{s}", f"--seed {s} --no_ts"),
          em_job(f"real_abl_informed_s{s}", f"--seed {s} --source informed"), em_job(f"real_abl_noaug_s{s}", f"--seed {s} --no_augment"),
          em_job(f"real_abl_fixederr_s{s}", f"--seed {s} --fixed_error"), em_job(f"real_abl_knot24_s{s}", f"--seed {s}", env="24")]
J.append("# learning curve: FM, B3, M4 on stratified nested subsets (repeat r = subset r + seed r) and PopPK refitted on each subset")
for n in SIZES:
    for r in range(3):
        sub = f"{SUB}/sub_{n}_r{r}.pt"
        J.append(em_job(f"real_lc_fm_{n}_r{r}", f"--seed {r} --subset {sub}"))
        J.append(em_job(f"real_lc_b3_{n}_r{r}", f"--seed {r} --prior_type gauss_nn --subset {sub}"))
        J.append(bb_job(f"real_lc_m4_{n}_r{r}", f"--seed {r} --subset {sub}"))
        J.append(pp_fit(f"{R}/pp_lc_{n}_r{r}/b0_local", f"--subset {sub}") + " && " + pp_fit(f"{R}/pp_lc_{n}_r{r}/m5_gp", f"--gp --subset {sub}"))
J.append("# learning curve, OU and OU-2vol (R3.5, investigator request 2026-11-21, before any learning-curve result): same subsets and seeds")
for n in SIZES:
    for r in range(3):
        sub = f"{SUB}/sub_{n}_r{r}.pt"
        J.append(em_job(f"real_lc_sde_{n}_r{r}", f"--seed {r} --prior_type sde --subset {sub}"))
        J.append(em_job(f"real_lc_sde2_{n}_r{r}", f"--seed {r} --prior_type sde2 --subset {sub}"))
J.append("# sensitivity: training and testing on strictly resolved doses only")
J.append(f"python src/build_dataset.py {D} {TS} --train_doses strict --test_doses strict && python experiments/run_em.py --threads {TH} "
         f"--name sens_strict_s0 --train {TS}/real_train.pt --val {TS}/real_val.pt --n 0 --out_root {R} --seed 0 && "
         f"python experiments/evaluate.py --threads {TH} --baselines B0 --b0_error {R}/sens_strict_s0/error_b0.json "
         f"--data {TS}/real_test.pt --train {TS}/real_train.pt --flow {R}/sens_strict_s0 --out {R}/sens_strict_s0/eval")

J += ["#BARRIER", "# ===== stage 2: evaluations that need stage-1 outputs ====="]
PPA = f"--b0_error {R}/real_main_s0/error_b0.json --b0_local {R}/b0_local/b0_local.json --gp_poppk {R}/m5_gp/b0_local.json"
J.append(f"{EV} --baselines B2,B1,B0 {PPA} --out {R}/eval_baselines")
J.append(f"{EVV} --baselines B0 {PPA} --skip_logz --out {R}/eval_baselines_val")
flows = " ".join(f"--flow {R}/real_main_s{s}" for s in SEEDS)
J.append(f"{EV} --baselines B2,B0 --b0_error {R}/real_main_s0/error_b0.json {flows} --exclude_inf --out {R}/sens_exclude_inf")
J.append(f"{EV} --baselines B2,B0 --b0_error {R}/real_main_s0/error_b0.json {flows} --error_override {R}/real_main_s0/error_b0.json "
         f"--out {R}/sens_error_b0")
J.append("# validation scoring for the PopPK fallback (learned priors) and M4")
for s in SEEDS:
    J.append(f"{EVV} --baselines none --flow {R}/real_main_s{s} --skip_logz --out {R}/real_main_s{s}/eval_val")
    J.append(f"{EVV} --baselines none --flow {R}/real_b3_s{s} --skip_logz --out {R}/real_b3_s{s}/eval_val")
    J.append(bb_job(f"real_m4_s{s}", f"--seed {s} --score_val"))
for n in SIZES:
    for r in range(3):
        for fam in ("fm", "b3", "sde", "sde2"):
            J.append(f"{EVV} --baselines none --flow {R}/real_lc_{fam}_{n}_r{r} --skip_logz --out {R}/real_lc_{fam}_{n}_r{r}/eval_val")
        J.append(bb_job(f"real_lc_m4_{n}_r{r}", f"--seed {r} --subset {SUB}/sub_{n}_r{r}.pt --score_val"))
        P = f"{R}/pp_lc_{n}_r{r}"
        ppa = f"--b0_error {R}/real_main_s0/error_b0.json --b0_local {P}/b0_local/b0_local.json --gp_poppk {P}/m5_gp/b0_local.json"
        J.append(f"{EVV} --baselines B0 {ppa} --skip_logz --out {P}/eval_val && {EV} --baselines B0 {ppa} --skip_logz --out {P}/eval")
J.append("# arm C: black-box-guided FM (FM seed s with M4 seed s); full lambda grid on validation and test; lambda chosen on validation")
for s in SEEDS:
    J.append(f"{EVV} --baselines none --flow {R}/real_main_s{s} --skip_logz --guide_q {R}/real_m4_s{s}/eval/q_val.npz "
             f"--guide_lambda {LAMBDAS} --out {R}/guided_val_s{s}")
    J.append(f"{EV} --baselines none --flow {R}/real_main_s{s} --skip_logz --guide_q {R}/real_m4_s{s}/eval/q_test.npz "
             f"--guide_lambda {LAMBDAS} --out {R}/guided_test_s{s}")
for s in SEEDS:
    J.append(f"{EVV} --baselines none --flow {R}/real_main_s{s} --skip_logz --guide_q {R}/real_m4np_s{s}/eval/q_val.npz "
             f"--guide_lambda {LAMBDAS} --out {R}/guidednp_val_s{s}")
    J.append(f"{EV} --baselines none --flow {R}/real_main_s{s} --skip_logz --guide_q {R}/real_m4np_s{s}/eval/q_test.npz "
             f"--guide_lambda {LAMBDAS} --out {R}/guidednp_test_s{s}")
J.append("# M4 + physics: cross-fitted physics quantiles for training rows; full-data FM for validation/test rows")
J.append(f"python experiments/evaluate.py --threads {TH} --baselines none --skip_logz --data {T}/real_trainB.pt --train {T}/real_trainA.pt "
         f"--flow {R}/real_fmA_s0 --out {R}/real_fmA_s0/eval_onB --save_q {R}/real_fmA_s0/q_onB.npz")
J.append(f"python experiments/evaluate.py --threads {TH} --baselines none --skip_logz --data {T}/real_trainA.pt --train {T}/real_trainB.pt "
         f"--flow {R}/real_fmB_s0 --out {R}/real_fmB_s0/eval_onA --save_q {R}/real_fmB_s0/q_onA.npz")
J.append(f"{EVV} --baselines none --skip_logz --flow {R}/real_main_s0 --out {R}/real_main_s0/eval_val_q --save_q {R}/real_main_s0/q_val.npz")
J.append(f"{EV} --baselines none --skip_logz --flow {R}/real_main_s0 --out {R}/real_main_s0/eval_test_q --save_q {R}/real_main_s0/q_test.npz")

J += ["#BARRIER", "# ===== stage 3: M4 + physics feature (5 seeds) ====="]
for s in SEEDS:
    J.append(bb_job(f"real_m4phys_s{s}", f"--seed {s} --phys_train {R}/real_fmB_s0/q_onA.npz {R}/real_fmA_s0/q_onB.npz "
                                         f"--phys_val {R}/real_main_s0/q_val.npz --phys_test {R}/real_main_s0/q_test.npz"))

J += ["#BARRIER", "# ===== stage 4: aggregate reports (one compare.py call per pre-specified Holm family) ====="]
groups = {"FM": "real_main", "B3": "real_b3", "M1": "real_m1", "M2": "real_m2", "M3": "real_m3", "SDE": "real_sde",
          "SDE2": "real_sde2", "M4": "real_m4"}
g = lambda *names: " ".join(f'--group "{n}={R}/{groups[n]}_s*"' for n in names)  # noqa: E731
CMP = f'python experiments/compare.py --baselines {R}/eval_baselines --runs "{R}/real_main_s*"'
FAMILIES = {
    "report_f1_primary": (["FM"], [f"FM:{B0}"]),
    "report_f2_poppk": (["FM"], ["FM:B0local_PopPK_refit", "FM:M5GP_PopPK"]),
    "report_f3_priors": (["FM", "B3", "M1", "M2", "M3", "SDE", "SDE2"], ["FM:B3", "FM:M1", "FM:M2", "FM:M3", "FM:SDE", "FM:SDE2"]),
    "report_f5_structured": (["SDE", "SDE2"], ["SDE2:SDE"]),
    "report_descriptive_vs_b0": (list(groups), [f"{n}:{B0}" for n in groups] + [f"B0local_PopPK_refit:{B0}", f"M5GP_PopPK:{B0}"]),
}
for out_name, (gs, cons) in FAMILIES.items():
    cmp = CMP
    if out_name == "report_descriptive_vs_b0":      # all families' runs, so metrics_summary.json covers every method
        cmp += " " + " ".join(f'--runs "{R}/{p_}_s*"' for p_ in groups.values() if p_ != "real_main")
    J.append(f"{cmp} {g(*gs)} " + " ".join(f"--contrast {c}" for c in cons) + f" --out {R}/{out_name}")
J.append(f"python experiments/report_hybrids.py --runs {R} --test {T}/real_test.pt --family hybrids --out {R}/report_f4_hybrids")
J.append(f"python experiments/report_hybrids.py --runs {R} --test {T}/real_test.pt --family ablations --out {R}/report_f6_ablations")
J.append(f"python experiments/subgroups.py --data {T}/real_test.pt --baselines {R}/eval_baselines {g(*groups)} --out {R}/report_subgroups")
J.append("python experiments/diagnostics.py " + " ".join(f'--runs "{R}/{p}_s*"' for p in groups.values())
         + f" --baselines {R}/eval_baselines --out {R}/report_diagnostics")
J.append(f'python experiments/robustness.py --runs "{R}/real_*" --runs "{R}/eval_baselines" --runs "{R}/guided_test_s*" '
         f'--runs "{R}/sens_*" --out {R}/report_robustness')
J.append(f'python experiments/diag_m4.py --data {T}/real_test.pt --a "M4={R}/real_m4_s*" --b "FM={R}/real_main_s*" --out {R}/report_diag_m4')
J.append(f'python experiments/report_guarded_m4.py --test {T}/real_test.pt --m4 "{R}/real_m4_s*" --fm "{R}/real_main_s*" --out {R}/report_guarded_m4')
J.append(f'python experiments/report_guided.py --val "{R}/guided_val_s*" --test "{R}/guided_test_s*" --out {R}/report_guided')
J.append(f'python experiments/report_guided.py --val "{R}/guidednp_val_s*" --test "{R}/guidednp_test_s*" --out {R}/report_guided_noprev')
J.append(f'python experiments/report_learning_curve.py --runs "{R}/real_lc_*" --full_fm "{R}/real_main_s*" --full_b3 "{R}/real_b3_s*" '
         f'--full_m4 "{R}/real_m4_s*" --full_sde "{R}/real_sde_s*" --full_sde2 "{R}/real_sde2_s*" --baselines {R}/eval_baselines '
         f'--pp_lc "{R}/pp_lc_*_r*" --out {R}/report_lc')
J.append(f'python experiments/report_fallback.py --runs "{R}/real_lc_fm_*_r*;{R}/real_lc_b3_*_r*;{R}/real_lc_m4_*_r*;{R}/real_lc_sde_*_r*;{R}/real_lc_sde2_*_r*;{R}/real_main_s*;'
         f'{R}/real_b3_s*;{R}/real_m4_s*" --val_baselines {R}/eval_baselines_val --test_baselines {R}/eval_baselines '
         f'--subset_baselines "{R}/pp_lc_{{size}}_r{{rep}}" --out {R}/report_fallback')
J.append(f'python experiments/sde_params.py --threads {TH} --data {T}/real_test.pt --train {T}/real_train.pt --runs "{R}/real_sde_s*" --out {R}/report_sde_params')
J.append(f'python experiments/sde2_params.py --threads {TH} --data {T}/real_test.pt --train {T}/real_train.pt --runs "{R}/real_sde2_s*" --out {R}/report_sde2_params')
J.append(f"python experiments/compare.py --baselines {R}/sens_exclude_inf --contrast FM_real_main_s0:{B0} --out {R}/report_sens_exclude_inf")
J.append(f"python experiments/compare.py --baselines {R}/sens_error_b0 --contrast FM_real_main_s0:{B0} --out {R}/report_sens_error_b0")
J.append(f"python experiments/compare.py --baselines {R}/sens_strict_s0/eval --contrast FM_sens_strict_s0:{B0} --out {R}/report_sens_strict")

out = Path(__file__).resolve().parents[1] / "experiments" / "plan_real_v3.txt"
out.write_text("\n".join(J) + "\n", encoding="utf-8")
n = sum(1 for j in J if not j.startswith("#"))
print(out, n, "jobs")
