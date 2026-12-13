r"""Real-data results for the TMLR paper, from the v3 stage-4 AGGREGATE reports only (contrasts.json, seeds.json,
metrics_summary.json). Writes docs/paper/tmlr/results_v3.tex (\defres macros) and tab_main.tex / tab_families.tex.

    python tools/fill_tmlr_results.py                       # real reports: <DATA_DIR>/runs_v3
    python tools/fill_tmlr_results.py --reports runs/xbook/mock_v3 --out <dir>   # synthetic mock (tools/make_mock_reports.py)

Anything whose report does not exist yet is left out, so the PDF shows a red placeholder for it. Prose that depends on the
direction of results (txt_*) is NOT generated here: it is written after reading the numbers, following the interpretation rule
(CI excludes 0 AND Holm p < 0.05 -> a difference; otherwise "no evidence of a difference").
"""
import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--reports", default="<DATA_DIR>/runs_v3")
ap.add_argument("--out", default=str(ROOT / "docs/paper/tmlr"))
a = ap.parse_args()
R, OUT = Path(a.reports), Path(a.out)
OUT.mkdir(parents=True, exist_ok=True)

# cohort counts: from the stage-0 build summary the investigator pasted on 2026-11-20 (aggregate counts; no report file holds them)
COHORT = {"n_train_courses": "13{,}365", "n_train_patients": "10{,}581", "n_eligible": "20{,}969",
          "n_test_courses": "1{,}846", "n_test_patients": "1{,}429"}   # test split as built (tab_cohort)
B0 = "B0_PopPK_tvCrCl_IOV"
LABEL = {"B0_PopPK_tvCrCl_IOV": "PopPK-pub", "B2_constCL": "PopPK-const", "B1_PopPK_prior_only": "PopPK-pub (no levels)", "B0local_PopPK_refit": "PopPK-refit",
         "M5GP_PopPK": "PopPK-GP", "FM": "FM", "B3": "Gauss-NN", "M1": "MDN", "M2": "Diffusion", "M3": "RealNVP", "SDE": "SDE", "SDE2": "SDE2",
         "M4": "BB"}
ORDER = list(LABEL)


def rd(name):
    p = R / name
    return json.loads(p.read_text()) if p.exists() else None


def num(x, d=1):
    s = f"{x:.{d}f}"
    return s.replace("-", "$-$") if x < 0 else s


def pct(r):
    return num(r["rel_diff_pct"], 1) + r"\%"


def ci(r, unit=True):
    return f"{num(r['ci95'][0], 3)} to {num(r['ci95'][1], 3)}" + (r"~mg/L" if unit else "")


def eff(r):
    """Point estimate in mg/L with the relative change, so that it sits on the same scale as its CI."""
    return f"{num(r['diff'], 3)}~mg/L ({pct(r)}"


def pval(p):
    return r"$<0.001$" if p < 1e-3 else f"$={p:.3f}$"


def pfull(p):
    return r"$p<0.001$" if p < 1e-3 else f"$p={p:.3f}$"


def verdict(r, p):
    """The pre-specified interpretation rule."""
    lo, hi = r["ci95"]
    if p < 0.05 and (hi < 0 or lo > 0):
        return "lower" if r["diff"] < 0 else "higher"
    return "no evidence of a difference"


M = dict(COHORT)
# ---------------------------------------------------------------- F1 primary
f1 = rd("report_f1_primary/contrasts.json")
if f1:
    C = f1["contrasts"]
    r = C[f"FM vs {B0}|bayesian|crps"]
    p = r["holm_p_contrasts"]
    M.update(FM_B0_pct=pct(r), FM_B0_ci=ci(r), FM_B0_p=pval(p), FM_B0_frac=f"{100 * r['frac_courses_better']:.0f}\\%",
             n_scored_followup=f"{r['n_courses']:,}".replace(",", "{,}"))
    v = verdict(r, p)
    M["abs_FM_B0"] = (f"{eff(r)}; 95\\% CI {ci(r)}; Holm {pfull(p)})" + ("" if v != "no evidence of a difference" else ", which is no evidence of a difference"))
    r0 = C[f"FM vs {B0}|a_priori|crps"]
    M.update(FM_B0_first_pct=pct(r0), FM_B0_first_ci=ci(r0), n_scored_first=f"{r0['n_courses']:,}".replace(",", "{,}"))
    seeds = rd("report_f1_primary/seeds.json") or {}
    sk = next((k for k in seeds if k.startswith("FM_") and k.endswith("|bayesian|CRPS")), None)
    if sk:
        M["FM_B0_seeds"] = str(seeds[sk]["seed_wins"])
    ms = rd("report_f1_primary/metrics_summary.json") or {}
    fm = [v_ for k_, v_ in ms.items() if k_.startswith("FM_")]
    if fm:
        for c_ in ("cov80", "cov95"):
            vals = [x["bayesian"][c_] for x in fm]
            M[f"FM_{c_}"] = f"{sum(vals) / len(vals):.2f}"
# ---------------------------------------------------------------- F2 refitted PopPK
f2 = rd("report_f2_poppk/contrasts.json")
if f2:
    C = f2["contrasts"]
    for key, tag in (("B0local_PopPK_refit", "refit"), ("M5GP_PopPK", "gp")):
        r = C.get(f"FM vs {key}|bayesian|crps")
        if r:
            M[f"FM_{tag}_pct"], M[f"FM_{tag}_ci"] = pct(r), ci(r)
            if tag == "refit":
                p = r["holm_p_contrasts"]
                M["abs_FM_refit"] = f"{eff(r)}; 95\\% CI {ci(r)}; Holm {pfull(p)})"
# ---------------------------------------------------------------- descriptive (every method vs PopPK-pub) -> tab_main, decomposition
desc = rd("report_descriptive_vs_b0/contrasts.json")
dsum = rd("report_descriptive_vs_b0/metrics_summary.json")
f3 = rd("report_f3_priors/contrasts.json")
if desc and dsum:
    C = desc["contrasts"]

    def grp_of(method):
        m_ = re.match(r"([A-Z0-9]+[a-z]*)_", method)
        for g in ORDER:
            if method == g or method.startswith(g + "_"):
                return g if g in LABEL else None
        return m_.group(1) if m_ else method

    agg = {}
    ALIAS = {"B3NN": "B3", "M1MDN": "M1", "M2DIFF": "M2", "M3NF": "M3", "M4BB": "M4"}     # method-name prefixes written by evaluate/run_blackbox
    for meth, met in dsum.items():
        pre = meth.split("_real_")[0] if "_real_" in meth else meth
        meth = ALIAS.get(pre, pre) + meth[len(pre):]
        g = next((g for g in sorted(ORDER, key=len, reverse=True) if meth == g or meth.startswith(g + "_")), None)
        if g is None:
            continue
        agg.setdefault(g, []).append(met)
    rows = []
    for g in ORDER:
        if g not in agg:
            continue
        mm = agg[g]
        mean = lambda part, k: sum(x[part][k] for x in mm) / len(mm)  # noqa: E731
        r = C.get(f"{g} vs {B0}|bayesian|crps")
        d = "---" if g == B0 else (f"{num(r['diff'], 3)} [{num(r['ci95'][0], 3)}, {num(r['ci95'][1], 3)}]" if r else "")
        sd = f" ({len(mm)})" if len(mm) > 1 else ""
        rows.append(f"\\meth{{{LABEL[g]}}}{sd} & {mean('a_priori', 'CRPS'):.2f} & {mean('bayesian', 'CRPS'):.2f} & {mean('bayesian', 'MAPE'):.1f} & "
                    f"{mean('bayesian', 'cov80'):.2f} & {mean('bayesian', 'cov95'):.2f} & {d}\\\\")
    (OUT / "tab_main.tex").write_text(
        "\\begin{table}[t]\\centering\\small\n\\caption{Every method on the MIMIC-IV test set. CRPS (mg/L) is the row-level mean for "
        "first-level forecasts (before) and follow-up forecasts (after); MAPE (\\%) and 80\\%/95\\% interval coverage are for follow-up "
        "forecasts. Learned priors are averaged over training seeds (number in brackets). The last column is the seed-averaged per-course "
        "follow-up CRPS difference from \\meth{PopPK-pub} with its patient-cluster 95\\% CI (descriptive; claims are made only in the "
        "pre-specified families).}\\label{tab:main}\n\\begin{tabular}{lcccccc}\\toprule\n"
        " & CRPS before & CRPS after & MAPE & cov80 & cov95 & $\\Delta$CRPS vs \\meth{PopPK-pub} [95\\% CI]\\\\\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n", encoding="utf-8")
    rl = C.get(f"B0local_PopPK_refit vs {B0}|bayesian|crps")
    rb = C.get(f"B3 vs {B0}|bayesian|crps")
    if rl:
        M["dec_pub_refit"] = f"{num(rl['diff'], 3)}~mg/L"
    if rl and rb:
        M["dec_refit_gauss"] = f"{num(rb['diff'] - rl['diff'], 3)}~mg/L"
    if f3 and f"FM vs B3|bayesian|crps" in f3["contrasts"]:
        M["dec_gauss_fm"] = f"{num(f3['contrasts']['FM vs B3|bayesian|crps']['diff'], 3)}~mg/L"
# ---------------------------------------------------------------- F3 families -> tab_families
if f3:
    C = f3["contrasts"]
    rows = []
    for g in ("B3", "M1", "M2", "M3", "SDE", "SDE2"):
        r = C.get(f"FM vs {g}|bayesian|crps")
        if not r:
            continue
        p = r["holm_p_contrasts"]
        rows.append(f"\\meth{{FM}} $-$ \\meth{{{LABEL[g]}}} & {num(r['diff'], 3)} & {pct(r)} & [{num(r['ci95'][0], 3)}, {num(r['ci95'][1], 3)}] & "
                    f"{p:.3f} & {verdict(r, p)}\\\\")
    (OUT / "tab_families.tex").write_text(
        "\\begin{table}[t]\\centering\\small\n\\caption{\\meth{FM} against every other prior family trained with the same EM procedure "
        "(family F3): seed-averaged per-course follow-up CRPS difference (mg/L and \\%), patient-cluster 95\\% CI, and Holm-adjusted "
        "permutation $p$ within the family (which also contains first-level forecasts and the APE and squared-error losses).}"
        "\\label{tab:families}\n\\begin{tabular}{lccccl}\\toprule\n & $\\Delta$CRPS & \\% & 95\\% CI & Holm $p$ & reading\\\\\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n", encoding="utf-8")


# ---------------------------------------------------------------- F4 black box and hybrids -> tab_bb
hyb = rd("report_f4_hybrids/hybrids.json")
gm4 = rd("report_guarded_m4/guarded_m4.json") or {}
if hyb:
    C = hyb["contrasts"]
    cov = {}
    for ver, lab in (("unguarded", "M4"), ("guarded", "M4guard")):
        xs = [v for k, v in gm4.items() if k.endswith("|" + ver)]
        if xs:
            cov[lab] = (sum(x["bayesian"]["cov80"] for x in xs) / len(xs), sum(x["big_errors"] for x in xs) / len(xs))
    names = {"M4": "BB", "M4guard": "BB-clip", "M4phys": "BB+FM", "ArmC": "FM$\\times$BB"}
    rows = []
    for A, B in (("M4", "FM"), ("M4guard", "FM"), ("M4phys", "FM"), ("ArmC", "FM"), ("M4phys", "M4"), ("ArmC", "M4guard"),
                 ("ArmC", "M4phys"), ("M4phys", "M4guard")):
        r = C.get(f"{A} vs {B}|after levels")
        if not r:
            continue
        p_ = r["holm_p"]
        c80, big = (f"{cov[A][0]:.2f}", f"{cov[A][1]:.1f}") if (A in cov and B == "FM") else ("", "")
        rows.append(f"\\meth{{{names[A]}}} $-$ \\meth{{{names.get(B, B)}}} & {num(r['diff'], 3)} & {pct(r)} & [{num(r['ci95'][0], 3)}, "
                    f"{num(r['ci95'][1], 3)}] & {p_:.3f} & {verdict(r, p_)} & {c80} & {big}\\\\")
    lam = hyb.get("chosen_lambda", {})
    (OUT / "tab_bb.tex").write_text(
        "\\begin{table}[t]\\centering\\small\n\\caption{The physics-free black box and the hybrids (family F4): seed-averaged per-course "
        "follow-up CRPS difference, patient-cluster 95\\% CI and Holm-adjusted $p$ within F4 (which also contains first-level forecasts "
        "and the APE and squared-error losses). cov80 and the mean number of follow-up forecasts per seed with an error above 100~mg/L "
        "are given for the black box itself. \\meth{FM$\\times$BB} used the guide strength chosen on validation for each seed "
        f"({', '.join(f'{v:g}' for _, v in sorted(lam.items())) or 'n/a'}).}}\\label{{tab:bb}}\n"
        "\\begin{tabular}{lccccccc}\\toprule\n & $\\Delta$CRPS & \\% & 95\\% CI & Holm $p$ & reading & cov80 & errors $>$100\\\\\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n", encoding="utf-8")
# ---------------------------------------------------------------- F6 ablations
abl = rd("report_f6_ablations/hybrids.json")
if abl:
    C = abl["contrasts"]
    r = C.get("abl_knot24 vs FM|after levels")
    if r:
        M["abl_knot24"] = f"a follow-up CRPS change of {pct(r)} (95\\% CI {ci(r)}; Holm {pfull(r['holm_p'])}) relative to 12-h knots"

# ---------------------------------------------------------------- subgroups (descriptive) -> tab_subgroups
sg = rd("report_subgroups/subgroups_crps.json")
if sg:
    rows = []
    for k, r in sg.items():
        meth, sub = k.split("|", 1)
        if meth != "FM":
            continue
        lab = sub.replace(">=", "$\\ge$").replace("<=", "$\\le$").replace("> ", "$>$ ")
        nc, nf = (f"{x:,}".replace(",", "{,}") for x in (r["n_courses"], r["n_forecasts"]))
        rows.append(f"{lab} & {nc} & {nf} & {num(r['diff'], 3)} & [{num(r['ci95'][0], 3)}, {num(r['ci95'][1], 3)}] & {pct(r)}\\\\")
    (OUT / "tab_subgroups.tex").write_text(
        "\\begin{table}[t]\\centering\\small\n\\caption{Pre-specified subgroups (descriptive, not adjusted for multiplicity; no subgroup "
        "claims): seed-averaged \\meth{FM} minus \\meth{PopPK-pub}, per-course follow-up CRPS (mg/L) with patient-cluster 95\\% CI. "
        "``k'' is the position of the forecast level in its course; ``AKI at start'' is admission creatinine $\\ge1.5\\times$ the prior-year "
        "median. Subgroups with fewer than 11 courses or 30 forecasts are suppressed.}\\label{tab:subgroups}\n"
        "\\begin{tabular}{lrrccc}\\toprule\nsubgroup & courses & forecasts & $\\Delta$CRPS & 95\\% CI & \\%\\\\\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n", encoding="utf-8")
# ---------------------------------------------------------------- sensitivity analyses -> tab_sens
sens_rows = []
for rep, lab in (("report_sens_strict", "Strictly known doses only (training and test)"),
                 ("report_sens_exclude_inf", "Excluding levels drawn during or $<$30\\,min after an infusion"),
                 ("report_sens_error_b0", "PopPK-pub's error model for every method")):
    c = rd(f"{rep}/contrasts.json")
    if not c:
        continue
    r = next((v for k, v in c["contrasts"].items() if k.endswith("|bayesian|crps")), None)
    if r:
        sens_rows.append(f"{lab} & \\meth{{FM}} (seed 0) $-$ \\meth{{PopPK-pub}} & {num(r['diff'], 3)} & [{num(r['ci95'][0], 3)}, "
                         f"{num(r['ci95'][1], 3)}] & {pct(r)}\\\\")
for rep, lab in (("report_guided", "\\meth{FM$\\times$BB}, guide sees earlier levels (main)"),
                 ("report_guided_noprev", "\\meth{FM$\\times$BB}, guide ignores earlier levels")):
    g = rd(f"{rep}/guided.json")
    if not g:
        continue
    ds = [v["paired"]["diff"] for v in g.values()]
    pc = [v["paired"]["rel_diff_pct"] for v in g.values()]
    lams = ", ".join(f"{v['lambda']:g}" for _, v in sorted(g.items()))
    sens_rows.append(f"{lab} & guided $-$ \\meth{{FM}}, mean of {len(ds)} seeds ($\\lambda$: {lams}) & {num(sum(ds) / len(ds), 3)} & "
                     f"[{num(min(ds), 3)}, {num(max(ds), 3)}]$^\\dagger$ & {num(sum(pc) / len(pc), 1)}\\%\\\\")
if sens_rows:
    (OUT / "tab_sens.tex").write_text(
        "\\begin{table}[t]\\centering\\small\n\\caption{Sensitivity analyses (descriptive): per-course follow-up CRPS differences (mg/L) "
        "with patient-cluster 95\\% CIs. $^\\dagger$For the guided rows the bracket is the range of the per-seed differences.}\\label{tab:sens}\n"
        "\\begin{tabular}{p{5.2cm}p{4.2cm}ccc}\\toprule\nanalysis & contrast & $\\Delta$CRPS & 95\\% CI & \\%\\\\\\midrule\n"
        + "\n".join(sens_rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n", encoding="utf-8")
# ---------------------------------------------------------------- training diagnostics and calibration -> tab_diag, tab_calib
hl = rd("report_diagnostics/health.json")
if hl:
    import statistics as st_
    fam = {}
    PREFIX = [("real_main", "FM"), ("real_b3", "Gauss-NN"), ("real_m1", "MDN"), ("real_m2", "Diffusion"), ("real_m3", "RealNVP"),
              ("real_sde2", "SDE2"), ("real_sde", "SDE")]
    for run, v in hl["runs"].items():
        lab = next((l for p_, l in PREFIX if run.startswith(p_ + "_s")), None)
        if lab:
            fam.setdefault(lab, []).append(v)

    def msd(xs, d=2):
        xs = [x for x in xs if x is not None]
        if not xs:
            return "--"
        return f"{num(st_.mean(xs), d)}" + (f" $\\pm$ {st_.stdev(xs):.{d}f}" if len(xs) > 1 else "")

    drows, crows = [], []
    for _, lab in PREFIX:
        vs = fam.get(lab)
        if not vs:
            continue
        best = ", ".join("--" if v["best_round"] is None else str(v["best_round"]) for v in vs)
        z0 = msd([v["val_logz"][0] for v in vs if v["val_logz"]])
        zb = msd([max(v["val_logz"][1:]) for v in vs if len(v["val_logz"]) > 1])
        drows.append(f"\\meth{{{lab}}} & {len(vs)} & {best} & {z0} & {zb} & {msd([v['gap'] for v in vs], 3)} & "
                     f"{msd([v['ess_last'] for v in vs], 0)} & {msd([100 * v['frac_kmax_last'] for v in vs if v['frac_kmax_last'] is not None], 1)}\\\\")
        cal = [v["calib"] for v in vs if v.get("calib")]
        if cal:
            crows.append(f"\\meth{{{lab}}} & " + " & ".join(msd([c[k] for c in cal], 2) for k in ("cov50", "cov80", "cov95")) +
                         f" & {msd([c['width80'] for c in cal], 1)} & {msd([c['PIT_KS'] for c in cal], 3)}\\\\")
    for bname, lab in (("B0_PopPK_tvCrCl_IOV", "PopPK-pub"), ("B0local_PopPK_refit", "PopPK-refit"), ("M5GP_PopPK", "PopPK-GP"),
                       ("B2_constCL", "PopPK-const"), ("B1_PopPK_prior_only", "PopPK-pub (no levels)")):
        c = hl["baselines"].get(bname)
        if c:
            crows.append(f"\\meth{{{lab}}} & " + " & ".join(f"{c[k]:.2f}" for k in ("cov50", "cov80", "cov95")) +
                         f" & {c['width80']:.1f} & {c['PIT_KS']:.3f}\\\\")
    if drows:
        (OUT / "tab_diag.tex").write_text(
            "\\begin{table}[t]\\centering\\small\n\\caption{EM training diagnostics (mean $\\pm$ SD over seeds). Validation log $Z$ is the "
            "mean log marginal likelihood of a validation course's levels (higher is better), at round 0 (\\meth{PopPK-pub} proposes) and at "
            "the selected round; the gap is training minus validation log $Z$ at the selected round (positive = overfitting); ESS and the share "
            "of courses whose pool of draws reached $n_{\\max}$ before the ESS target (Algorithm~\\ref{alg:estep}) are from the last E-step.}\\label{tab:diag}\n"
            "\\begin{tabular}{lcccccccc}\\toprule\nprior & seeds & selected round & val.\\ log $Z$ (round 0) & val.\\ log $Z$ (selected) & gap & ESS & \\% at cap\\\\\\midrule\n"
            + "\n".join(drows) + "\n\\bottomrule\\end{tabular}\\end{table}\n", encoding="utf-8")
    if crows:
        (OUT / "tab_calib.tex").write_text(
            "\\begin{table}[t]\\centering\\small\n\\caption{Calibration of follow-up forecasts on the test set: empirical coverage of the "
            "50/80/95\\% predictive intervals, mean width of the 80\\% interval (mg/L) and the Kolmogorov--Smirnov distance of the PIT values "
            "from uniform (0 = perfectly calibrated). Learned priors: mean $\\pm$ SD over seeds.}\\label{tab:calib}\n"
            "\\begin{tabular}{lccccc}\\toprule\n & cov50 & cov80 & cov95 & width80 & PIT KS\\\\\\midrule\n"
            + "\n".join(crows) + "\n\\bottomrule\\end{tabular}\\end{table}\n", encoding="utf-8")
# ---------------------------------------------------------------- OU priors (descriptive parameter summaries)
sp1 = rd("report_sde_params/sde_params.json")
sp2 = rd("report_sde2_params/sde2_params.json")
if sp1 and sp2:
    M["ou_a"] = f"median {sp1['a_median']:.2f} for \\meth{{SDE}} and {sp2['a_median']:.2f} for \\meth{{SDE2}}"
    M["ou_eff_rev"] = (f"median {sp1['a_eff_median']:.2f}, IQR {sp1['a_eff_iqr'][0]:.2f}--{sp1['a_eff_iqr'][1]:.2f} for \\meth{{SDE}}; "
                       f"{sp2['a_eff_median']:.2f}, IQR {sp2['a_eff_iqr'][0]:.2f}--{sp2['a_eff_iqr'][1]:.2f} for \\meth{{SDE2}}")
if sp2:
    M["ou2_frac_u0"] = f"{100 * sp2['frac_u_below_1e3']:.1f}\\%"
if sp1 or sp2:
    def rci(v, c, d=2):
        return f"{v:.{d}f} [{c[0]:.{d}f}, {c[1]:.{d}f}]"
    orows = []
    for nm in sorted(set((sp1 or {}).get("comparisons", {})) | set((sp2 or {}).get("comparisons", {}))):
        a1 = (sp1 or {}).get("comparisons", {}).get(nm)
        a2 = (sp2 or {}).get("comparisons", {}).get(nm)
        n = (a1 or a2)["n"]
        orows.append(f"{nm} & {n[0]:,} / {n[1]:,} & ".replace(",", "{,}") +
                     (f"{rci(a1['sigma_ratio'], a1['sigma_ci'])} & {rci(a1['kappa_ratio'], a1['kappa_ci'])}" if a1 else "-- & --") + " & " +
                     (f"{rci(a2['sigma_s_ratio'], a2['sigma_s_ci'])} & {num(a2['sigma_v_diff'], 4)} [{num(a2['sigma_v_ci'][0], 4)}, "
                      f"{num(a2['sigma_v_ci'][1], 4)}] & {num(a2['share_diff'], 2)} [{num(a2['share_ci'][0], 2)}, {num(a2['share_ci'][1], 2)}]"
                      if a2 else "-- & -- & --") + "\\\\")
    if orows:
        (OUT / "tab_ou_params.tex").write_text(
            "\\begin{table}[t]\\centering\\scriptsize\n\\caption{Fitted mean-reverting prior parameters by pre-specified subgroup on test courses "
            "(descriptive; seeds averaged; bootstrap 95\\% CIs over courses). \\meth{SDE}: ratio of volatility $\\sigma$ and of reversion rate "
            "$\\kappa$ (first group / second). \\meth{SDE2}: ratio of the stable volatility $\\sigma_s$, difference in the variable volatility "
            "$\\sigma_v$, and difference in the variable share of the volatility. Groups with fewer than 11 courses are suppressed.}\\label{tab:ou_params}\n"
            "\\begin{tabular}{lcccccc}\\toprule\n & courses & \\meth{SDE} $\\sigma$ ratio & \\meth{SDE} $\\kappa$ ratio & $\\sigma_s$ ratio & "
            "$\\Delta\\sigma_v$ & $\\Delta$ share\\\\\\midrule\n" + "\n".join(orows) + "\n\\bottomrule\\end{tabular}\\end{table}\n", encoding="utf-8")
# ---------------------------------------------------------------- learning curve -> fig_lc.pdf
lc = rd("report_lc/learning_curve.json")
if lc:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    FULL = 13365
    style = [("fm", "FM", "#0072B2", "o"), ("b3", "Gauss-NN", "#E69F00", "s"), ("m4", "BB", "#CC79A7", "^"), ("sde", "SDE", "#D55E00", "v"), ("sde2", "SDE2", "#56B4E9", "P"),
             ("pp", "PopPK-refit", "#009E73", "D")]
    # two sizes: fig_lc (single-column journal page) and fig_lc_col (one column of a two-column page, CHIL)
    for fname, figsize, fs, ms_, lw_ in (("fig_lc", (5.2, 3.3), 10, 5, 1.8), ("fig_lc_col", (3.3, 2.2), 7.5, 3.5, 1.3)):
        fig, ax = plt.subplots(figsize=figsize)
        for key, lab, col, mk in style:
            pts = sorted(((FULL if int(k.split("|")[1]) == 0 else int(k.split("|")[1])), v["crps"]) for k, v in lc.items()
                         if k.startswith(key + "|") and "crps" in v)
            if not pts:
                continue
            xs = [p[0] for p in pts]
            ms = [float(np.mean(p[1])) for p in pts]
            sds = [float(np.std(p[1], ddof=1)) if len(p[1]) > 1 else 0.0 for p in pts]
            ax.errorbar(xs, ms, yerr=sds, color=col, marker=mk, ms=ms_, lw=lw_, capsize=2, label=lab)
        ax.set_xscale("log")
        ax.set_xlabel("training courses (log scale; rightmost = all)", fontsize=fs)
        ax.set_ylabel("follow-up CRPS (mg/L)", fontsize=fs)
        ax.tick_params(labelsize=fs)
        ax.grid(alpha=0.25, lw=0.6)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        ax.legend(frameon=False, fontsize=fs - 1 if fname == "fig_lc_col" else 8, ncol=2)
        fig.tight_layout()
        fig.savefig(OUT / f"{fname}.pdf"); fig.savefig(OUT / f"{fname}.png", dpi=110)
        plt.close(fig)

(OUT / "results_v3.tex").write_text("% generated by tools/fill_tmlr_results.py from the v3 aggregate reports\n"
                                    + "\n".join(f"\\defres{{{k}}}{{{v}}}" for k, v in M.items()) + "\n", encoding="utf-8")
print(f"{len(M)} macros ->", OUT / "results_v3.tex")
for k, v in M.items():
    print(f"  {k}: {v}")
