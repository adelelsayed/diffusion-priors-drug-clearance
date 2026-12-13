r"""Synthetic results (paper Table 1 and synthetic macros) from runs/v3synth/eval_*/ and runs/oracle_checks/sde2_recovery_null.json.
SYNTHETIC ONLY. Writes docs/paper/tmlr/tab_synth.tex, docs/paper/tmlr/results_synth.tex and docs/paper/tmlr/synth_summary.json."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from scorepk import stats as S  # noqa: E402

OUT = ROOT / "docs/paper/tmlr"
OUT.mkdir(parents=True, exist_ok=True)
WORLDS = [("matched", "Matched"), ("distribution", "Distribution shift"), ("records", "Record errors"), ("structural", "Structural mismatch")]
SEEDS = ["FM_fm_s0", "FM_fm_s1", "FM_fm_s2"]
ROWS = [("ORACLE_FM_true_CL", r"Oracle \meth{FM}"), ("FM", r"\meth{FM} (EM)"), ("B0_PopPK_tvCrCl_IOV", r"\meth{PopPK-pub}"),
        ("B2_constCL", r"\meth{PopPK-const}"), ("B1_PopPK_prior_only", r"\meth{PopPK-pub (no levels)}")]
COLS = [("bayesian", "logCL_RMSE_past", "{:.3f}"), ("bayesian", "AUC24_MAPE", "{:.1f}"), ("a_priori", "CRPS", "{:.2f}"),
        ("bayesian", "CRPS", "{:.2f}"), ("bayesian", "cov80", "{:.2f}")]


def cell(m, key, reg, met, f):
    if key == "FM":
        v = [m[s][reg][met] for s in SEEDS]
        return f.format(np.mean(v)) + r"{\scriptsize$\pm$" + f.format(np.std(v, ddof=1)) + "}", float(np.mean(v))
    return f.format(m[key][reg][met]), float(m[key][reg][met])


def pfmt(p):
    return r"$p<0.001$" if p < 1e-3 else f"$p={p:.3f}$"


res, lines, vals = {}, [], {}
for w, wl in WORLDS:
    d = ROOT / "runs/v3synth" / f"eval_{w}"
    m = json.loads((d / "metrics.json").read_text())
    z = np.load(d / "per_row.npz")
    lines.append(r"\multicolumn{6}{l}{\textit{" + wl + r"}}\\")
    for key, lab in ROWS:
        cs = []
        for reg, met, f in COLS:
            s, v = cell(m, key, reg, met, f)
            cs.append(s)
            vals[(w, key, reg, met)] = v
        lines.append(r"\quad " + lab + " & " + " & ".join(cs) + r"\\")
    lines.append(r"\addlinespace")
    # paired: seed-averaged FM vs PopPK-pub, CRPS of follow-up forecasts; patient-cluster bootstrap CI + sign-flip permutation p
    sel = z["k"] >= 1
    fm = np.mean([z[f"{s}__crps"] for s in SEEDS], 0)
    S.set_groups(z["course"], z["grp"])
    out = {}
    for ref in ("B0_PopPK_tvCrCl_IOV", "ORACLE_FM_true_CL"):
        p = S.paired(fm[sel], z[f"{ref}__crps"][sel], z["course"][sel])
        out[ref] = dict(diff=p["diff"], lo=p["ci95"][0], hi=p["ci95"][1], p=p["p"], pct=p["rel_diff_pct"], n_courses=p["n_courses"],
                        n_clusters=p["n_clusters"])
    res[w] = out
    print(w, json.dumps(out))

hdr = (r"\begin{table}[t]\centering\small" "\n"
       r"\caption{Simulated courses with known clearance (2{,}000 test courses per world). "
       r"\meth{FM} (EM) is the mean $\pm$ SD over three training seeds; the oracle \meth{FM} is trained on the true trajectories. "
       r"Log-clearance RMSE is over the observed window and AUC$_{24}$ error is the mean absolute percentage error of the 24-h exposure, "
       r"both from the posterior given the course's levels; CRPS (mg/L) is for the first-level forecast (before levels) and the follow-up "
       r"forecasts (after levels); cov80 is the coverage of the 80\% interval after levels. All models were trained in the matched world; "
       r"the other worlds change only the test courses.}\label{tab:synth}" "\n"
       r"\begin{tabular}{lccccc}\toprule" "\n"
       r" & logCL RMSE & AUC$_{24}$ err.\ (\%) & CRPS before & CRPS after & cov80 after\\\midrule" "\n")
(OUT / "tab_synth.tex").write_text(hdr + "\n".join(lines) + "\n" + r"\bottomrule\end{tabular}\end{table}" + "\n", encoding="utf-8")

nul = json.loads((ROOT / "runs/oracle_checks/sde2_recovery_null.json").read_text())


def pm(w, ref="B0_PopPK_tvCrCl_IOV"):
    r = res[w][ref]
    return f"{r['diff']:+.3f}~mg/L ({r['pct']:+.1f}\\%; 95\\% CI {r['lo']:+.3f} to {r['hi']:+.3f}; {pfmt(r['p'])})"


def v(w, k, reg, met):
    return vals[(w, k, reg, met)]


FMk, ORk, B0k = "FM", "ORACLE_FM_true_CL", "B0_PopPK_tvCrCl_IOV"
L = "logCL_RMSE_past"
macros = {
    "synth_struct_desc": r"each patient's intercompartmental clearance $Q$ and peripheral volume $V_2$ are log-normal (SD 0.4 each) around the fixed values every model assumes",
    "synth_struct_full": r"each patient's $Q$ and $V_2$ are drawn independently and log-normally (SD 0.4 on the log scale) around the population values, "
                         r"while every fitted model, including the oracle, keeps $Q$ and $V_2$ fixed; all other settings are those of the matched world",
    "ou2_null_share": f"{nul['var_share_fit_median']:.1e}",
    "ou2_null_p90": f"{nul['var_share_fit_p90']:.4f}",
    "ou2_frac_u0_synth": f"{100 * nul['frac_u_below_1e3']:.1f}\\% (simulated courses)",
    "abs_synth": (f"recovers the true clearance trajectories nearly as well as the same architecture trained on them directly "
                  f"(log-clearance RMSE {v('matched', FMk, 'bayesian', L):.3f} vs {v('matched', ORk, 'bayesian', L):.3f}; "
                  f"published-variant PopPK {v('matched', B0k, 'bayesian', L):.3f})"),
}

macros["txt_synth"] = (
    r"In the matched world the EM-trained \meth{FM} recovered clearance nearly as well as the oracle trained on the true trajectories "
    r"and better than \meth{PopPK-pub} (Table~\ref{tab:synth}). Its follow-up forecasts had a lower per-course CRPS than \meth{PopPK-pub} "
    r"(seed-averaged difference \res{synth_diff_matched}) and showed no evidence of a difference from the oracle (\res{synth_diff_oracle_matched}); "
    r"the $p$-values of these simulation comparisons are not adjusted for multiplicity, so the comparisons are descriptive. "
    r"The ordering against \meth{PopPK-pub} held when only the test courses changed: under distribution shift (\res{synth_diff_distribution}), "
    r"record errors (\res{synth_diff_records}) and structural mismatch (\res{synth_diff_structural}). Under distribution shift and record errors "
    r"the EM-trained prior also had a lower CRPS than the oracle (\res{synth_diff_oracle_distribution} and \res{synth_diff_oracle_records}), "
    r"consistent with its wider predictive intervals (higher cov80). Coverage of every model's 80\% interval fell to 0.59--0.79 "
    r"in these two worlds because all models, including their error models, were fitted in the matched world. Letting $Q$ and $V_2$ vary by "
    r"patient while all models fix them changed accuracy little; the worlds use different simulated patients, so cross-world comparisons are "
    r"approximate, but the within-world gaps were similar to the matched world, which suggests that with these sampling times the levels carry "
    r"little information about the peripheral parameters. In the identifiability check for \meth{SDE2} on data simulated without variable "
    r"volatility, the fitted variable share of the volatility had median \res{ou2_null_share} (90th percentile \res{ou2_null_p90}; "
    r"pre-specified pass criterion: median $\le0.10$), so the prior did not invent variable volatility that was absent.")
for w, _ in WORLDS:
    macros[f"synth_diff_{w}"] = pm(w)
    macros[f"synth_diff_oracle_{w}"] = pm(w, ORk)
# ---------------------------------------------------------------- OU specification gates (synthetic) -> tab_ou_gates
OC = ROOT / "runs/oracle_checks"
gate_rows = []
for f, lab in (("sde_v1_locf_anchor", "SDE v1 (anchor: creatinine carried forward)"), ("sde_v2_lead_anchor", "SDE v2 (anchor: 24-h creatinine lead)"),
               ("sde_v3_random_baseline", "SDE v3 (random patient baseline)"), ("sde_v4_t4_shocks", "SDE v4 ($t_4$ shocks)"),
               ("sde", "SDE v5 (corrected; used)"), ("sde2", "SDE2 (used)")):
    p_ = OC / f"{f}.json"
    if not p_.exists():
        continue
    g = json.loads(p_.read_text())
    ok = g["prior_logcl_rmse"] <= 0.28 and g["posterior_logcl_rmse"] <= 0.175 and 0.70 <= g["z_cov80"] <= 0.90
    rec = {"sde": "sde_recovery", "sde2": "sde2_recovery"}.get(f)
    rp = json.loads((OC / f"{rec}.json").read_text())["pass"] if rec and (OC / f"{rec}.json").exists() else None
    gate_rows.append(f"{lab} & {g['prior_logcl_rmse']:.3f} & {g['posterior_logcl_rmse']:.3f} & {g['z_cov80']:.2f} & "
                     f"{'pass' if ok else 'fail'} & {'--' if rp is None else ('pass' if rp else 'fail')}\\\\")
if gate_rows:
    gate_rows.append(f"SDE2, data with $\\sigma_v\\equiv0$ & \\multicolumn{{4}}{{l}}{{fitted variable share: median {nul['var_share_fit_median']:.1e}, "
                     f"90th pct.\\ {nul['var_share_fit_p90']:.4f} (criterion $\\le0.10$)}} & {'pass' if nul['pass'] else 'fail'}\\\\")
    (OUT / "tab_ou_gates.tex").write_text(
        "\\begin{table}[t]\\centering\\small\n\\caption{Synthetic checks of every mean-reverting specification. Check (i), training on true "
        "trajectories: prior and posterior log-clearance RMSE at most 0.28 and 0.175 and 80\\% coverage of $\\zvec$ within 0.70--0.90. "
        "Check (ii): recovery of known per-patient parameters from data generated by an independent implementation (run only for the "
        "specifications that passed (i)). The last row is the identifiability check for \\meth{SDE2}.}\\label{tab:ou_gates}\n"
        "\\begin{tabular}{p{4.8cm}ccccc}\\toprule\nspecification & prior RMSE & posterior RMSE & $\\zvec$ cov80 & check (i) & check (ii)\\\\\\midrule\n"
        + "\n".join(gate_rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n", encoding="utf-8")

OUT.joinpath("results_synth.tex").write_text("% generated by tools/fill_tmlr_synth.py (synthetic only)\n" +
                                              "\n".join(f"\\defres{{{k}}}{{{x}}}" for k, x in macros.items()) + "\n", encoding="utf-8")
json.dump({"paired": res, "vals": {"|".join(k): x for k, x in vals.items()}, "null": nul}, open(OUT / "synth_summary.json", "w"), indent=1)
print(json.dumps(macros, indent=1))
