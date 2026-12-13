r"""Make every generated table fit the text width: wrap each tabular in \begin{adjustbox}{max width=\linewidth} (shrinks only
tables that are too wide; narrow tables are left at natural size). Idempotent. Run after the fillers:
    python tools/fill_tmlr_synth.py ; python tools/fill_tmlr_results.py ; python tools/fill_tmlr_cohort.py ; python tools/fit_tables.py
"""
from pathlib import Path

D = Path(__file__).resolve().parents[1] / "docs" / "paper" / "tmlr"
B = "\\"
for f in sorted(D.glob("tab_*.tex")):
    s = f.read_text(encoding="utf-8")
    if "adjustbox" in s:
        continue
    s = s.replace(B + "begin{tabular}", B + "begin{adjustbox}{max width=" + B + "linewidth}" + B + "begin{tabular}")
    s = s.replace(B + "end{tabular}", B + "end{tabular}" + B + "end{adjustbox}")
    f.write_text(s, encoding="utf-8")
    print("fitted", f.name)
