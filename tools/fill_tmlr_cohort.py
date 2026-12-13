r"""Cohort table (appendix) from the v3 stage-0 build summary that the investigator pasted on 2026-11-20 (aggregate counts only;
cells 1-10 were already suppressed by build_dataset.py). Test-set patients come from the F1 report once it exists.
Writes docs/paper/tmlr/tab_cohort.tex."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/paper/tmlr/tab_cohort.tex"
F1 = Path("<DATA_DIR>/runs_v3/report_f1_primary/contrasts.json")   # aggregate report (allowed)

ELIGIBLE = 20969
S = {  # split: values as printed by build_dataset.py (v3 build, 2026-11-19 22:16)
    "Training": dict(doses="carried forward ($\\le$48\\,h)", minlev=1, courses=13365, patients="10{,}581", unk=1207, few=0, lev=2.17, med=17.0,
                     cens=0.004, inf=0.029, icu=0.398, wt=0.01, ht=0.09, scrp=0.31, scra=0.03, scr_n=13.3, dose_g=8.9, ts=101.0),
    "Validation": dict(doses="carried forward ($\\le$48\\,h)", minlev=1, courses=1910, patients="1{,}469", unk=153, few=0, lev=2.15, med=16.9,
                       cens=0.005, inf=0.030, icu=0.397, wt=0.01, ht=0.09, scrp=0.32, scra=0.03, scr_n=13.5, dose_g=8.7, ts=101.7),
    "Test": dict(doses="all known", minlev=2, courses=1846, patients=None, unk=641, few=1847, lev=3.14, med=18.0,
                 cens=0.003, inf=0.030, icu=0.348, wt=0.01, ht=0.07, scrp=0.31, scra=0.02, scr_n=14.7, dose_g=11.6, ts=109.5),
}
if F1.exists():
    r = json.loads(F1.read_text())["contrasts"]
    k = next((k for k in r if k.endswith("|a_priori|crps")), None)
    if k:
        S["Test"]["patients"] = f"{r[k]['n_clusters']:,}".replace(",", "{,}")


def n(x):
    return f"{x:,}".replace(",", "{,}") if isinstance(x, int) else str(x)


rows = [("Dose mg required", "doses"), ("Minimum levels per course", "minlev"), ("Courses", "courses"), ("Patients", "patients"),
        ("Excluded: a dose of unknown mg", "unk"), ("Excluded: too few levels", "few"), ("Levels per course (mean)", "lev"),
        ("Median level (mg/L)", "med"), ("Censored levels", "cens"), ("Levels drawn during/$<$30\\,min after an infusion", "inf"),
        ("ICU at therapy start", "icu"), ("Missing: weight", "wt"), ("Missing: height", "ht"), ("Missing: prior-year creatinine", "scrp"),
        ("Missing: admission creatinine", "scra"), ("Creatinine values per course (mean)", "scr_n"), ("Vancomycin per course (g, mean)", "dose_g"),
        ("Time-series events per course (mean)", "ts")]
body = []
for lab, key in rows:
    vals = []
    for sp in S.values():
        v = sp[key]
        if v is None:
            vals.append("\\res{n_test_patients}")
        elif key in ("cens", "inf", "icu", "wt", "ht", "scrp", "scra"):
            vals.append(f"{100 * v:.1f}\\%")
        else:
            vals.append(n(v))
    body.append(f"{lab} & " + " & ".join(vals) + "\\\\")
tex = ("\\begin{table}[t]\\centering\\small\n\\caption{Cohort by split (v3 build). " + f"{n(ELIGIBLE)} courses met the eligibility rules "
       "(adult, at least one level, no level above 80~mg/L, no renal replacement therapy from 7 days before to 3 days after the course, no "
       "end-stage renal disease). Patients were split 70/10/20 before these course-level filters, so the exclusion rows count courses of each "
       "split's patients. Outpatient eGFR was missing for every course and cystatin~C was measured in almost none; both are kept as inputs "
       "but carry no information. Counts of 1--10 would have been suppressed; none occurred.}\\label{tab:cohort}\n"
       "\\begin{tabular}{lccc}\\toprule\n & " + " & ".join(S) + "\\\\\\midrule\n" + "\n".join(body) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
OUT.write_text(tex, encoding="utf-8")
print(tex)
