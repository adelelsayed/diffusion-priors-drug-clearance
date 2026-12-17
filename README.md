# Diffusion-family generative priors for drug-clearance trajectories in therapeutic drug monitoring

Code for the paper "Exploring Diffusion-Family Generative Models for Drug-Clearance Trajectories in Therapeutic
Drug Monitoring" by Adel Elsayed Mahmoud Sayed Aly (independent researcher). No patient data, no data derived from patients and no model weights trained on patient data are
included. Everything that touches MIMIC-IV is run by a credentialed user on their own machine; the scripts print aggregate
counts only.

## Contents

| Path | What it is |
|---|---|
| `src/scorepk/` | two-compartment PK solver (`pk.py`), spline clearance basis and every prior family (`model.py`), E-step and M-step (`em.py`), metrics (`metrics.py`), paired statistics (`stats.py`), simulator (`sim.py`), checkpoints (`ckpt.py`) |
| `src/cohort_extract.py` ... `src/build_dataset.py` | the MIMIC-IV cohort pipeline (stages A to A4 and B below; the tensors are built by stage 0 of the real-data plan) |
| `experiments/` | training (`run_em.py`, `run_blackbox.py`, `fit_b0_local.py`), evaluation (`evaluate.py`), statistics and reports (`compare.py`, `report_*.py`), the plan runner (`jobqueue.py`), external cases (`external_cases.py`) |
| `experiments/plan_real_v3.txt`, `experiments/plan_synth_v3.txt` | the exact job plans of the reported runs (local paths replaced by `<DATA_DIR>`) |
| `docs/paper/ANALYSIS_PLAN.md` | the dated analysis plan with all amendments. For anonymity, words that would identify the authors were replaced (for example "owner" by "investigator"); nothing else was changed. It mentions internal files that are not part of this release (a runbook, a design note, a notebook, and a Windows launcher `run_v2.ps1` whose role is taken here by `experiments/jobqueue.py`). |
| `tools/` | plan generator, synthetic-study tools, oracle checks, and the scripts that write the paper's tables and result macros |
| `external_cases/` | the eleven published vancomycin courses (`cases.json`), how they were extracted (`build_cases.py`) and their sources and licences (`SOURCES.md`) |
| `app/` | the dose planner used for the external cases (Appendix N); `models_real.json` lists model folders and must be edited to point at your own runs |
| `tests/` | `test_pk.py` (self-contained); `test_pk_fast.py`, `bench_pk.py` and `test_resume_em.py` need the synthetic data from step 1 below |

Method labels: Appendix A of the paper maps each method to its code names. Prior type (`--prior`) / plan and result keys:
FM = `flow` / `FM`; Gauss-NN = `gauss_nn` / `B3`, `B3NN`; MDN = `mdn` / `M1`, `M1MDN`; Diffusion = `diffusion` / `M2`, `M2DIFF`;
RealNVP = `coupling` / `M3`, `M3NF`; SDE = `sde`; SDE2 = `sde2`; BB = `M4`, `M4BB`; BB-clip = `M4guard` (`M4BB_guard`); BB+FM = `M4phys`;
FM×BB = `guided*` (arm C); PopPK-pub = `B0_PopPK_tvCrCl_IOV`; PopPK-refit = `B0local_PopPK_refit`; PopPK-GP = `M5GP_PopPK`;
PopPK-const = `B2_constCL`; PopPK-pub (no levels) = `B1_PopPK_prior_only`.

## Environment

CPU only. Python 3.12 and the versions in `requirements.txt` (the reported runs used exactly these):
`pip install -r requirements.txt`. The reported runs used 2 to 5 parallel jobs with 3 to 6 threads each.

## 1. Synthetic study (no credentials needed)

Commands are written for a bash shell and run from the release root.

```
python tools/make_synth_data.py                 # train / validation / test / distribution-shift worlds -> data/synth/
python experiments/make_synth_records.py        # record-error world
python tools/make_struct_world.py               # structurally mismatched world
python tools/smoke_em.py 20000 60               # oracle FM trained on the true trajectories (data/synth/oracle_fm_20000_60.pt)
python experiments/jobqueue.py experiments/plan_synth_v3.txt --workers 2 --logs runs/queue_logs
for f in flow diffusion gauss_nn mdn coupling sde sde2; do python tools/oracle_check.py $f 2340 runs/oracle_checks_v3; done   # oracle-check table
python tools/oracle_check.py sde 2340 ; python tools/oracle_check.py sde2 2340   # passing rows of the SDE gate table (runs/oracle_checks)
python tools/sde_recovery_check.py ; python tools/sde2_recovery_check.py
python tools/fill_tmlr_synth.py                 # Table 3 (simulated courses), SDE gate table, synthetic macros
python tools/fill_oracle_table.py               # oracle-check table
python tools/fit_tables.py                      # fit every generated table to the text width
```
The SDE gate table in Appendix D records the checks run while the SDE specification was developed; its rows for the four failed
specifications (v1 to v4) come from earlier code versions that are not part of this release and are skipped when the table is regenerated.

## 2. Real data (credentialed MIMIC-IV access required)

Data: MIMIC-IV v2.2 (https://doi.org/10.13026/6mm1-ek67), its raw `hosp`/`icu` CSV files and `omr`, and MIMIC-IV on FHIR
v2.1 (https://doi.org/10.13026/rrj1-ny66), from PhysioNet after credentialing and signing the data-use agreement. Never
upload these data, or anything derived from them at row level, to third-party services.

Cohort pipeline (each script prints aggregate counts only; `<fhir_dir>` = FHIR NDJSON, `<mimiciv_dir>` = MIMIC-IV CSVs,
`<derived>` = your output folder):
```
python -I src/cohort_extract.py   <fhir_dir> <derived>                  # stage A: vancomycin course building blocks
python -I src/cohort_extract2.py  <fhir_dir> <derived>                  # stage A2: weight/height, ED dispenses
python -I src/extract_omr.py      <fhir_dir> <omr.csv.gz> <derived>     # stage A3: outpatient measurements
python -I src/extract_features.py <mimiciv_dir> <fhir_dir> <derived>    # stage A4: time-stamped record features
python -I src/cohort_counts.py    <derived>                             # stage B: dose resolution and aggregate counts
```
Then generate and run the full v3 plan (stage 0 of the plan builds the tensors with `src/build_dataset.py`):
```
python tools/make_plan_v3.py --derived <derived>        # writes experiments/plan_real_v3.txt
python experiments/jobqueue.py experiments/plan_real_v3.txt --workers 3 --logs <derived>/queue_logs
python experiments/external_cases.py --runs <derived>/runs_v3 --seeds 0,1,2,3,4 --out external_cases/results_v3
```
Every job checkpoints and resumes; re-running the same command continues where it stopped.

## 3. Paper tables and result macros

```
python tools/fill_tmlr_results.py --reports <derived>/runs_v3   # Tables 4-6, appendix tables, result macros, learning-curve figure
python tools/fill_tmlr_cohort.py                                # cohort table
python tools/fit_tables.py
```
Three kinds of numbers are not computed by these scripts: the cohort counts (copied from the aggregate printout of
`src/build_dataset.py` into `fill_tmlr_results.py` and `fill_tmlr_cohort.py`); the result prose (`results_text.tex` in the
paper sources: sentences written after reading the aggregate reports, following the pre-specified reading rule, with every
number copied from those reports); and one coverage range (0.59--0.79) typed into the fixed prose of `fill_tmlr_synth.py`.

## Licence

MIT (see `LICENSE`). `external_cases/cases.json` contains only factual dosing and laboratory values extracted from published case
reports and teaching material, with the source and its licence listed per case (also in `external_cases/SOURCES.md`); the
sources themselves are not redistributed.

## Citation

If you use this code, please cite the preprint:

Adel Elsayed Mahmoud Sayed Aly (2026). Exploring Diffusion-Family Generative Models for Drug-Clearance Trajectories in Therapeutic Drug
Monitoring: Flow Matching, Score Diffusion and Stochastic Priors against Classical Population Pharmacokinetics. Zenodo.
https://doi.org/10.5281/zenodo.25331763

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25331763.svg)](https://doi.org/10.5281/zenodo.25331763)

The paper PDF is in `paper/`. The DOI above always resolves to the latest version; version 1.0.0 is
https://doi.org/10.5281/zenodo.25331764
