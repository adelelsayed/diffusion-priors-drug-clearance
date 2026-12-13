# Score-PK statistical analysis plan (pre-specified)

Version 1.0, fixed 2026-11-09 **before any real-MIMIC model was trained or evaluated.**
Changes after this date are listed in the change log at the bottom, each with a reason.

## 1. Data and splits

- **Source.** MIMIC-IV-FHIR v2.1, built from MIMIC-IV v2.2 and MIMIC-IV-ED v2.2. The outpatient table `omr` comes from MIMIC-IV v2.2.
- **Cohort.** Adult IV vancomycin courses: a new course starts after a dosing gap of more than 72 h; levels are assigned to a course up to 72 h after its last dose.
- **Exclusions.**
  - any level above 80 mg/L;
  - renal replacement therapy from 7 days before to 3 days after the course;
  - an ESRD diagnosis at any time.
- **Splits.** By **patient**, using a hash of the patient id: 70% train, 10% validation, 20% test.
  - Train and validation: courses with ≥1 level.
  - Test: courses with ≥2 levels.
- **Doses.**
  - Train and validation: tiered mg resolution plus 48 h carry-forward.
  - Test: tiered resolution only. Courses with any dose of unknown mg are excluded from the split concerned.
- **Test-set discipline.** The test set is used **once**, after every design choice is locked:
  - EM round selection uses validation log marginal likelihood (levels only);
  - no hyperparameter is tuned on test data.

## 2. Forecasting task

For every test course and every level k, the cut-off is the draw time of level k. The model may use:
- the prompt (covariates and the SCr series) up to the cut-off;
- the course's levels drawn before level k.

It forecasts level k. Forecasts with k = 1 are **a priori**; forecasts with k ≥ 2 are **Bayesian**. The predictive distribution is formed from 128 posterior particles pushed through the PK model plus the fitted residual-error model.

## 3. Methods compared

| Code | Method |
|---|---|
| B2 | PopPK, constant CL (Cockcroft–Gault at admission), Bayesian on levels |
| B1 | PopPK with time-varying CrCl + IOV, no levels (prior only) |
| B0 | PopPK with time-varying CrCl + IOV, Bayesian on levels (**reference**) |
| B3 | Neural NLME: the same prompt encoder, Gaussian prior with a patient-specific mean and full covariance; same EM |
| FM | Ours: conditional flow-matching prior; same encoder and EM |

All methods share the same PK model, likelihood family, E-step sampler, data and forecast rows. The error model of B0, B1 and B2 is the one fitted under B0 in EM round 0.

## 4. Endpoints

**Unit of analysis = course.** Per-forecast losses are first averaged within each course.

- **Primary endpoint:** per-course mean **CRPS** of the **Bayesian** forecasts, **FM vs B0**.
  - FM's per-course CRPS is averaged over its 5 training seeds.
  - Test: two-sided Wilcoxon signed-rank on the per-course differences, α = 0.05.
  - Effect estimate: mean difference with a paired bootstrap 95% CI (2,000 resamples of courses).
- **Key secondary endpoints** (Holm-adjusted as one family):
  - S1: Bayesian CRPS, **FM vs B3**. This is the test of the flow component.
  - S2: a-priori CRPS, FM vs B0.
  - S3: Bayesian CRPS, B3 vs B0.
  - S4: Bayesian level MAPE, FM vs B0.
  - S5: Bayesian squared error (RMSE), FM vs B0.
- **Calibration (descriptive, with seed sd):**
  - |coverage − nominal| at 80% and 95%;
  - PIT Kolmogorov–Smirnov distance;
  - PIT histograms.
- **Literature-comparable metrics (descriptive):** MAPE, RMSE, R² (reported with sign) and % of forecasts within ±20%.
- **Seeds:** mean ± sd over 5 seeds, plus an exact sign test of seed-level wins.

## 4b. Prior-family comparison ("model zoo"), pre-specified 2026-11-09 09:40, before any zoo model was trained

Investigator-approved candidates. Each one replaces only the prior. Physics, likelihood, E-step sampler (IS), EM schedule, data, seeds and test rows are identical.

| Code | Prior family | Question |
|---|---|---|
| B3 | neural Gaussian (patient-specific mean + full covariance) | Is one Gaussian per patient enough? |
| M1 | mixture of Gaussians (4 components, low-rank + diagonal covariance) | Is the flow's gain just multi-modality? |
| M2 | score/diffusion model (ε-prediction, VP cosine schedule, deterministic DDIM sampling) | Flow matching vs diffusion |
| M3 | conditional affine-coupling normalizing flow (exact likelihood) | Flexible density in general, or flow matching specifically? |
| M4 | black-box sequence model (no PK physics; quantile forecasts of the next level) | Does the mechanistic PK structure help? (DeepTDM/JointMLP family) |
| M5 | Gaussian-process PopPK (smooth random clearance drift; parameters by maximum marginal likelihood) | The strongest classical statistical baseline |
| M6 | universal differential equation | Deferred: largely overlaps B3 (a neural covariate model inside the PK ODE); revisit if time permits |

**Fairness protocol.**
- Shared prompt encoder (d_h = 64).
- Total parameters within ~130–260k.
- The same M-step budget (3,000 steps in round 0, then 1,500 per round, learning rate decay 0.7).
- 5 seeds at N = 11k (synthetic) and 5 seeds on real data.
- Every family gets an oracle check (fit to true z) before its EM runs, to catch training pathologies like the one found for B3.

**Statistics.**
- Seed-averaged per-course Bayesian CRPS.
- Contrasts: FM vs each family, and each family vs B0.
- All contrasts in this family are Holm-adjusted together; the primary endpoint (section 4) is unchanged.
- M4 has no CL trajectory, so its AUC24 and log-CL metrics are not available; it is compared on level forecasts only.

**Health.** Every family gets a training-health / overfitting / uncertainty / evaluation-health report (`experiments/diagnostics.py`).

## 5. Ablations (real data, 3 seeds each; reference FM)

The ablations are no SCr series, informed source, no prompt augmentation, fixed error model, and 24 h knots. The effect is the Bayesian CRPS difference, Holm-adjusted within the ablation family. **No mechanism is named in the title or abstract unless its ablation is significant on real data.** Learning curve: training size 2k, 5k and 10k, plus all courses (3 seeds each).

## 6. Pre-specified subgroups (descriptive; no subgroup claims without a Holm-adjusted test)

- ICU vs ward course.
- Number of prior levels: k = 2, 3, ≥4.
- Prior-year SCr available or not.
- AKI at course start (outpatient stable-median baseline rule) vs not.
- Number of SCr values before the cut-off: tertiles.

## 7. Sensitivity analyses

1. Strict-tier doses for training as well.
2. Levels drawn during an infusion or within 30 min after it: excluded vs kept.
3. Error model fixed at its round-0 (B0) estimate for all methods.

## 8. Semi-synthetic study (separate section; truth known)

- Recovery of CL(t) (log-CL RMSE) and AUC24 error, against an oracle trained on the true CL.
- Data sufficiency: N = 2k, 5k, 11k and 20k.
- Sampler: IS vs SMC-pCN vs fixed-K.
- Robustness: a simulator-mismatch test world.

These results support design choices; they are not presented as clinical evidence.

## 9. Pitfalls we explicitly avoid (from prior MIMIC vancomycin papers and an earlier peer review of related work)

- **Circular reference standards.**
  - Chen 2025 scored models against Bayesian-estimated AUCs.
  - Wang 2026 trained on Bayesian (NUTS) posterior means.
  - We score real-data forecasts only against **measured** levels, and never train on estimated targets.
- **Tiny test sets** (n = 53 in Chen 2025). We report the test n, and confidence intervals for every comparison.
- **Transcription errors in tables** (an RMSE column error in Chen 2025). Every number in the paper is generated from the JSON outputs by `experiments/compare.py` and the notebook; none is typed by hand.
- **Unreported calibration.** None of the MIMIC vancomycin ML papers we reviewed reports coverage or PIT; we report both.
- **Negative R² hidden or unexplained.** DeepTDM zero-shot R² −0.18; Kim 2024: every model negative on MIMIC-IV (−0.02 to −5.93). We report R² with its sign, plus the always-predict-the-mean reference.
- **Lessons from an earlier peer review of related work:**
  - put limitations in the submitted paper, not only in the rebuttal;
  - measure a mechanism before naming it in the title.
  - Here: the flow is credited only if S1 (FM vs B3) is significant, and SCr-trend reading only if the no-SCr ablation is significant on real data.

## 10. Known limitations (to appear in the paper)

- Single centre (BIDMC); dates are shifted; there is no external validation unless eICU is added.
- eMAR coverage gaps.
- Dose-amount resolution: about 95–99.6% accurate on eMAR doses where the true mg is known, and lower for uncharted ICU doses.
- The semi-synthetic simulator was designed by the authors. The mismatch test shows that calibration depends on fitting the error model to the deployment data.
- Q and V2 are fixed at population values.
- Levels have no draw-site information, so contaminated or mistimed draws are handled only by heavy-tailed errors.

## Change log
- 2026-11-09 21:40: **Fairness fix for M2 diffusion.** The shared wrapper gave every family 8 sampler steps. The flow's midpoint rule uses 2 network evaluations per step (16 NFE) while DDIM uses 1 (8 NFE), so diffusion had half the compute. M2 now samples with 16 DDIM steps (16 NFE). Real M2 seed 0 (trained at 8 NFE, bayes CRPS 3.425) is superseded by a re-run (real_m2_s0b) and kept only as a recorded sensitivity point. Synthetic M2 runs had not started.
- 2026-11-09 10:10 (oracle checks, before any zoo EM run):
  - **M2 diffusion.** The deterministic sampler produced NaNs at the noise end. Fixed with the standard clean-curve (x0) clipping to ±6 and t_max 0.98.
  - **M3 coupling flow.** It under-fit badly (prior log-CL RMSE 0.450 vs B0 0.307). Fixed by adding a final conditional affine layer (actnorm-style mean/scale from the prompt), the standard flow-model design.
  - Both re-checked before their EM runs.
  - **M3** re-check passed (0.259 / 0.160).
  - **M2** with ε-prediction stayed under-fit even with 128 sampling steps (spread 0.91 vs ~0.6). Switched to the **v-parameterisation** [salimans2022], the standard remedy, giving 0.258 / 0.160 (pass).
  - Over-confidence of deterministic few-step samplers (z 80% coverage: flow 0.76, M3 0.76, M2 0.71 vs B3 0.81) is noted for the health comparison.
- 2026-11-09 09:40: section 4b (prior-family comparison) added at the investigator's request, before any of its models was trained. B0-local (PopPK re-fitted by maximum marginal likelihood on training data) added as an additional baseline; contrasts FM vs B0-local and B3 vs B0-local added to the secondary family.

- 2026-11-09 08:30 (before any real-data run). **B3 training changed from joint Gaussian NLL to decoupled training:** the mean by MSE, the covariance by NLL around the detached mean. Reason: an oracle check (B3 fitted to the true curves) showed joint NLL under-fits the mean (prior log-CL RMSE 0.362, worse than B0's 0.307). That is the known heteroscedastic-NLL pitfall (Seitzer et al. 2022). Decoupled B3: 0.258 (flow oracle 0.268). The change makes the baseline stronger, not weaker; all B3 runs were restarted with it. The synthetic oracle result also says the flow-vs-B3 contrast (S1) may be null; the title/abstract rule in section 9 applies.

- 2026-11-10 15:55: **Post-hoc, hypothesis-generating analyses added after the real-data M4 result was seen** (M4 seed 0 Bayesian CRPS 2.541 vs FM 3.03). These are labelled exploratory in the paper; they do not alter the primary endpoint or the pre-specified families.
  - (E1) Stratified M4-vs-FM diagnostic (`experiments/diag_m4.py`): level index, time since infusion end, levels drawn during infusions, regimen stability, previous level, doses before the draw, ICU/ward.
  - (E2) Naive bedside rules as forecasters (`experiments/naive_rules.py`): persistence; dose-scaled persistence.
  - (E3) "Imperfect records" synthetic world (`experiments/make_synth_records.py`; SimConfig record-error fields): FM, B0 and M4 retrained and re-evaluated. Hypothesis: record errors alone reproduce the real-data advantage of M4.
  - (E4) M4 + physics feature (investigator-approved): M4 given FM predictive quantiles, 2-fold cross-fitted on training patients (FM trained on each half predicts the other); validation/test features from FM trained on all training data. Contrast M4+phys vs M4 (paired per-course CRPS, Wilcoxon), reported as exploratory.
  - Step 2 (record-error latents inside EM) is proposed in DESIGN_record_latents.md and awaits investigator approval; if approved, its contrasts are added here before it is run.
  - (E5, 2026-11-10 16:15, after M4 seed 1 showed rare extreme forecasts) Robustness summaries for every method: median per-forecast CRPS, mean CRPS excluding the worst 1% of rows, and counts of forecasts with absolute percentage error > 100%, > 300%, > 1000%, and absolute error > 100 and > 1000 mg/L (small cells suppressed; percentage errors are inflated at low measured levels, so absolute error is the safety measure). Exploratory; the primary endpoint is unchanged.
  - (E6, 2026-11-11 06:10, investigator-proposed, before any result) **Black-box-guided physics arm.** M4's level forecast is used to guide FM while keeping the physics.
    - Variants:
      - (B) pooling of the FM and M4 predictive distributions, weight tuned on validation;
      - (C) guided importance sampling: candidate curves weighted by M4's predictive density of their simulated target level, raised to lambda (tuned on validation); a KL-regularised policy toward M4;
      - (A) FM prompt encoder given cross-fitted M4 quantiles from an M4 variant trained without previous levels (avoids double counting the evidence).
    - Developed and tested on the synthetic imperfect-records world first; real-data runs are investigator-executed.
    - Exploratory contrasts: each variant vs FM and vs M4 (paired per-course CRPS, Wilcoxon); safety summaries (E5); synthetic clearance/AUC error.

- 2026-11-11 07:50 (investigator decisions, before any v2 result):
  - **v2 clean restart.** Every real-data result is regenerated in `runs_v2` by one code version. It has a numerically equivalent fused PK kernel and full checkpoint/resume (see RUNBOOK.md). The old `runs` are archived, not used.
  - **Arm A** (black box inside FM's prompt): **dropped**. FM trains with random cut-offs, so the black box would have to be re-queried at every training cut-off. Arm C covers the same idea.
  - **Step 2** (record-error latents inside EM): **not run**. DESIGN_record_latents.md stays as discussion material.
  - **(E7) Data-efficiency learning curve, replacing the earlier first-N FM-only curve.**
    - **Hypothesis (investigator):** the physics-based prior degrades towards PopPK as training data shrink, while the black box degrades faster. So FM's advantage over M4 grows as the training set gets smaller, and the curves may cross.
    - **Design:** stratified, nested training subsets of 500 / 1,000 / 2,000 / 5,000 courses plus the full set.
      - Strata: ICU/ward × levels per course (1, 2–3, 4+) × admission-SCr tertile (+ missing); largest-remainder proportional allocation.
      - 3 repeats, each with its own subset draw and training seed.
      - Models: FM, B3, M4. PopPK baselines serve as size-independent reference lines.
      - Same full validation set (model selection) and same full test set for every point.
    - **Analysis:** per size, mean ± sd over repeats of CRPS after levels and before any level, R², and the count of forecasts off by >100 mg/L.
      - Paired per-course comparisons FM vs M4 and FM vs B3 at each size, with per-row losses averaged over repeats.
      - Wilcoxon test, Holm-adjusted across the size × contrast family.
      - The primary contrast of this experiment is FM vs M4 at each size.
- 2026-11-11 20:40 (investigator-approved, before any guarded result): **(E8) Guarded black box.**
  - **Method:** M4's predictive draws are rebuilt from its saved test quantiles (same inverse-CDF rule) and clipped to [0.1, 80] mg/L, the cohort's own level range. Both versions are re-scored. Exploratory.
  - **Paired comparison:** guarded M4 vs seed-matched FM, per-course CRPS after levels, with a Wilcoxon test.
  - **Purpose:** to test whether a simple physiological guard removes the black box's impossible forecasts, and what remains of its average advantage.
  - **Paper wording (investigator):** in its standard form the black box is unsuitable for clinical dosing (impossible forecasts, seed instability, over-confidence, no exposure estimate or regimen simulation).
- 2026-11-17 (investigator-approved, before any SDE code was run on any data): **(E9) Neural SDE prior ("physics + measured physiological noise").**
  - **Model (option a).** Same prompt encoder, data, E-step, error model, EM schedule and evaluation as FM; only the prior changes. Log-clearance spline weights evolve in clock time on the 12-h knot grid as a discretised mean-reverting SDE:
    w[0] = m[0] + δ(h) + s0(h)·ε0; w[j+1] = w[j] + a(h)·(m[j] + δ(h) − w[j]) + f(w[j] − m[j], t_j, h) + σ(h)·ε[j+1]; log V1 = μV(h) + sV(h)·ε31.
    m[j] = B0 PopPK log-CL at knot j from Cockcroft–Gault on causal LOCF SCr (only SCr measured before the forecast cut-off); a = 1 − exp(−12κ) ∈ (0,1); κ, σ, s0, δ constant over time per patient (option a); f is a small network initialised at zero. ε → z is deterministic, so the E-step is unchanged. M-step: exact Gaussian transition negative log-likelihood of the particles (teacher forcing on the particle path).
  - **Oracle gates (synthetic only; must pass before any real run).** (i) `tools/oracle_check.py sde` with the zoo protocol: prior log-CL RMSE ≤ 0.28 (B0 0.307; zoo 0.254–0.263), posterior ≤ 0.175, z 80% coverage in [0.70, 0.90]. (ii) Parameter recovery: data generated from this SDE with known per-patient κ and σ (depending on covariates); fitted on the true z; recovered population-mean κ and σ within 20% of truth and per-patient correlation with truth ≥ 0.7 for σ. (iii) A short synthetic EM run (2 rounds) without NaNs and with validation log-evidence improving over B0.
  - **Real data:** 5 seeds (`real_sde_s0..s4`), identical EM settings to FM; evaluated on the test set like every prior.
  - **Hypotheses and tests (exploratory family E9, Holm-adjusted within E9):** H1 SDE vs M5 GP-PopPK; H2 SDE vs FM; plus SDE vs B0 for reference. Seed-averaged paired per-course CRPS after levels (and before any level, reported separately), bootstrap 95% CI, Wilcoxon, seed sign test. A tie or loss vs FM is reported as such ("flexibility beats structure").
  - **H3 (descriptive, no p-values):** per-course κ and σ from the prior at the full prompt on test courses, averaged over seeds; mean log σ and log κ compared between ICU vs ward, AKI at start vs not, sepsis vs not, with bootstrap 95% CIs over courses. Aggregate-only output.
  - **Final E9 specification (2026-11-18, before any real-data SDE run; supersedes the model formula above).** η = δ(h) + s0(h)·ε0 is a *hidden* patient offset, integrated out of the M-step likelihood exactly on a 121-point grid (never read from a single knot). The chain starts at knot 1 (first knot inside the window): w[1] = m[1] + η + sd1(h)·ε1; w[j+1] = m[j+1] + η + (1 − a)·(w[j] − m[j] − η) + f(w[j] − m[j], t_j, m[j], m[j+1] − m[j], h) + σ(h)·t4(ε[j+1]) (Ornstein–Uhlenbeck on the deviation, pulled toward the anchor at the new time); w[0] = m[0] + (w[1] − m[1]) (boundary knot centred at −12 h). Anchor m: B0 PopPK with causal SCr read 24 h ahead (SCr lags GFR, chen2013). Shocks: Student-t(4) via the closed-form quantile of Φ(ε), so the E-step is unchanged. κ = −log(1 − a)/12; reported σ is the continuous-time OU volatility (exact OU step variance; t4 SD = √2 × scale). Gates i–iii, thresholds, real-data plan, hypotheses and H3 unchanged; gate ii now generates data with an independent implementation of this process.
  - **Gates for the final specification, 2026-11-18 (synthetic only):** (i) PASS: prior log-CL RMSE 0.244 (gate 0.28; FM 0.263, B0 0.307), posterior 0.145 (gate 0.175; FM 0.162), z 80% coverage 0.746, z_sd 0.61 (`runs/oracle_checks/sde.json`). (ii) PASS: σ 0.242 vs true 0.248 (corr 0.97), a 0.207 vs 0.209 (corr 0.86), s0 0.59 vs 0.60, ICU σ ratio 1.77 vs 1.77 (`sde_recovery.json`). (iii) PASS: 3,000-course 2-round synthetic EM, val log-evidence −8.03 vs B0 −8.16, posterior RMSE 0.167 vs 0.182 (`runs/sde_v5_smoke_synth`). Real-data runs `real_sde_s0..s4` launched 06:56 via `run_v2.ps1 -Plan plan_sde`.
  - *Superseded development versions (internal record only; not part of the reported study).* Four earlier implementations were iterated on synthetic data only, never on real data. An independent code review (2026-11-18) found that they read η from the boundary knot w[0] − m[0] and pulled toward the lagged anchor m[j]; the entries below document them.
  - **Amendment 2026-11-17 22:05 (oracle gate i failed, before any real-data run):** prior log-CL RMSE 0.289 (gate 0.28), posterior 0.185 (gate 0.175), z 80% coverage 0.814 (pass); gate ii passed (sigma mean 0.247 vs true 0.248, corr 0.99; a 0.222 vs 0.209, corr 0.92; ICU sigma ratio 1.78 vs 1.77). Diagnosis on synthetic test courses: the LOCF creatinine anchor lags clearance; reading CL(t) from SCr at t + 24 h (still only SCr measured before the cut-off, LOCF beyond) lowers the anchor's within-course log-CL error from 0.120 to 0.084 (12 h 0.093, 36 h 0.095, 48 h 0.114). Fix: the SDE anchor m uses a 24-h creatinine lead (physiology: SCr lags GFR changes by about a day). B0 and all other models are unchanged. Caveat: the semi-synthetic simulator generates SCr by creatinine kinetics, so it encodes such a lag by design; the real-data justification is physiological (kinetic-GFR literature, chen2013), not this synthetic gain. Gate i is re-run with the fix; the gate thresholds are unchanged.
  - **Amendment 2, 2026-11-17 22:15 (gates i and iii failed again, before any real-data run):** with the lead, gate i gave prior 0.334 / posterior 0.197 (worse), and the synthetic EM gate (3,000 courses, 2 rounds) gave validation log-evidence −8.26 vs B0 −8.16 and posterior log-CL RMSE 0.208 vs B0 0.182. Diagnosis: the process reverted to a covariate-only target (m + δ(h)), so each patient's unexplained baseline (PopPK's between-subject effect, ~35% CV) decayed within a few steps; the model had to trade a persistent offset against following creatinine. Fix (standard random-effects structure): a patient baseline η = δ(h) + s_η·ε0 that the process reverts to, w[0] = m[0] + η, w[j+1] = w[j] − a·(w[j] − m[j] − η) + f(·) + σ·ε[j+1]. Same parameter count; exact likelihood unchanged in form (η is read from w[0] − m[0]). Gates i–iii are re-run; thresholds unchanged. The 24-h creatinine lead is kept.
  - **Amendment 3, 2026-11-17 22:35 (gates failed a third time, before any real-data run):** with the random baseline, gate i gave prior 0.413 / posterior 0.212 with prior spread z_sd 1.28 (FM 0.58), and synthetic EM again fell below B0 (val log-evidence −8.77 vs −8.16). Diagnosis: true clearance increments are mostly small with rare large jumps (AKI onset/recovery); a Gaussian transition can only fit them with a large σ everywhere, so sampled paths wander. Fix: Student-t(4) shocks (same tail as the level error model), generated from the Gaussian ε by the closed-form t4 quantile, so the E-step is unchanged; M-step uses the exact t4 transition likelihood. The recovery check now uses the model's own anchor (24-h lead) and t4 shocks (the previous run generated data without the lead, which confounded its κ result).
  - **Stopping rule (written before this run):** this is the last design iteration. If any of gates i–iii fails, E9 is reported as "a structured neural-SDE prior failed its pre-registered synthetic gates and was not run on real data", together with all four gate results, and no real-data SDE run is made.
  - **Outcome, 2026-11-17 23:00: E9 stopped under the stopping rule; no real-data SDE run.** Final gates (t4 shocks): ii PASS (σ mean 0.246 vs true 0.248, corr 0.97; a 0.231 vs 0.209, corr 0.91; ICU σ ratio 1.78 vs 1.77); i FAIL (prior 0.389, posterior 0.203, z 80% coverage 0.948, z_sd 1.23); iii FAIL (val log-evidence −8.97 → −8.73 vs B0 −8.16; posterior RMSE 0.262 vs 0.182). All four attempts (gate i prior/posterior RMSE): v1 LOCF anchor 0.289/0.185; v2 24-h lead 0.334/0.197; v3 random baseline 0.413/0.212; v4 t4 shocks 0.389/0.203 (zoo 0.254–0.263, B0 0.307). Interpretation: the inference and training machinery is correct (parameters are recovered when data follow the SDE), but a Markov mean-reverting SDE anchored to causal creatinine cannot represent the trajectory distribution under the causal-prompt protocol as well as PopPK, let alone FM. Gate files: runs/oracle_checks/sde_v*.json, sde_recovery*.json. Reported in the supplement as a negative result.
- 2026-11-18 09:10 (investigator-proposed, before any E10 code was run on any data): **(E10) Two-component volatility SDE ("stable + variable physiological volatility").**
  - **Model.** Identical to the final E9 SDE (same anchor, hidden offset η integrated out, OU on the deviation, f, t4 shocks, E-step, EM schedule, evaluation), except the 12-h shock scale: scale[j] = √(σ_s(h)² + σ_v[j]²). σ_s is the stable volatility (constant per patient over the course). σ_v[j] = u[j]·g(h, t_j, m[j], u[j]) ≥ 0 is the variable volatility, where u[j] = Σ_{k≤j} |m[k+1] − m[k]|·e^{−12(j−k)/48} is recent kidney instability: anchor movement from causal creatinine, decayed with a 48-h memory. σ_v = 0 while creatinine is stable, so the split is identifiable. prior_type `sde2` (`NeuralSDE2Prior`), 194k parameters.
  - **Gates (synthetic only; all must pass before any real run).** (i) `tools/oracle_check.py sde2`, same thresholds as E9 (prior ≤ 0.28, posterior ≤ 0.175, cov80 0.70–0.90). (ii) `tools/sde2_recovery_check.py`: known σ_s (ICU/age-dependent) and σ_v = c·u (sepsis-dependent c), generated by an independent implementation. Mean σ_s and mean σ_v (steps with u > 0.05) within 20% of truth; corr(σ_s) ≥ 0.7; corr(σ_v) over course × step ≥ 0.7. (iii) Short synthetic EM (3,000 courses, 2 rounds) with validation log-evidence above B0.
  - **Real data:** 5 seeds `real_sde2_s0..s4`, run in parallel with E9 (`experiments/plan_sde2.txt`).
  - **Hypotheses (exploratory family E10, Holm within E10):** H1 SDE2 vs SDE (E9), i.e. does splitting volatility improve forecasts? H2 SDE2 vs FM. Paired per-course CRPS after levels (and before any level, reported separately), bootstrap CI, Wilcoxon, seed sign test.
  - **H3 (descriptive):** σ_s and course-mean σ_v, and the variable share σ_v²/(σ_s² + σ_v²), by ICU, sepsis and AKI at start, with bootstrap CIs; aggregate only.
  - **E10 gates, 2026-11-18 (synthetic only):** (i) PASS: prior log-CL RMSE 0.241, posterior 0.148, z cov80 0.769, z_sd 0.65 (`runs/oracle_checks/sde2.json`; E9 0.244/0.145/0.746; FM 0.263/0.162/0.762). (ii) PASS: σ_s 0.193 vs true 0.205 (corr 0.89); σ_v 0.303 vs 0.308 (corr 0.94); sepsis σ_v ratio 2.02 vs 2.05; ICU σ_s ratio 1.63 vs 1.65; a 0.217 vs 0.209 (`sde2_recovery.json`). (iii) PASS: final validation log-evidence −7.99 vs B0 −8.16, posterior RMSE 0.163 vs 0.182 (`runs/sde2_smoke_synth`, 2 rounds). Real runs `real_sde2_s0..s4` launched 10:16 via `run_v2.ps1 -Plan plan_sde2`, in parallel with E9.
- 2026-11-18 14:25 (E9 H3 deviation, before any H3 output existed): the real covariates contain no sepsis flag (synthetic data do), so `sde_params.py` / `sde2_params.py` crashed on it. Sepsis is reported as "not available"; chronic kidney disease (dx_ckd) vs not was added as a descriptive comparison. Also fixed: `run_v2.ps1` matched plan names as prefixes (plan_sde also matched plan_sde2); it now matches the exact plan file. E9 real results: report_sde (5 seeds).
- **E10 outcome, 2026-11-18 16:47 (report_sde2, 5 seeds):** SDE2 vs SDE Bayesian CRPS −1.3% [−0.066, −0.016], Holm 0.059; APE −2.1%, Holm 0.036; 5/5 seeds better. SDE2 vs FM: CRPS +0.5%, Holm 0.33; APE −3.4%, Holm 0.0055. H3: variable share median 0.71; AKI at start raises σ_v (+0.032) not σ_s (0.97); CKD lowers σ_s (0.92), σ_v unchanged; ICU raises both.

## R3. v3 re-run after independent pre-submission review (pre-specified 2026-11-19, before any v3 job was run)

**Why.** Two independent pre-submission reviews (methods/code audit; claims/writing review), run without access to any credentialed data, found design problems that cannot be fixed by rewording. The investigator decided to fix them in code and re-run the whole real-data study from rebuilt tensors (`tensors_v3`) into `runs_v3`. v2 outputs are kept unchanged. **v3 results replace v2 results in the paper whatever their direction.** The test split is the same patient-hash split as v2 (no untouched MIMIC patients remain), so the paper states that the test set was evaluated before, in v2.

**Code fixes (identical for every method):**
1. *ICU covariate made causal.* v2: "any ICU-charted vancomycin dose during the course", which used information after the forecast time. v3: an ICU-charted vancomycin administration within ±1 h of the course's first dose ("ICU at therapy start"; raw ICU administration table, before de-duplication against eMAR).
2. *Bedside time-series thinning made causal.* v2 thinned courses with >256 events uniformly over the whole course, so which early events were kept depended on later events. v3: per series, keep the first event in each 6-h bin, then the earliest 512 events; whether an event is kept never depends on later events.
3. *Patient grouping stored* (integer index within split) for patient-cluster inference; raw identifiers are not stored.
4. *Predictive error sampling matches the likelihood:* y = c + s·t4 with s = √((σ_p c)² + σ_a²) (v2 drew c(1 + σ_p t4) + σ_a t4′).
5. *PopPK refits (B0-local, M5) on all training courses* with a level (v2: 600), 128 common random draws per course, Nelder–Mead up to 600 iterations (v2: 250).
6. *Learning-curve fallback* uses a PopPK refitted on the same training subset (v2 used the full-data refit at every size).

**Models (all fixed now; nothing is added after v3 results exist):** B0, B1, B2, B0-local, M5; FM (primary); B3, M1, M2 (16-step DDIM, v-prediction, as in the v2 code), M3; SDE (the final E9 specification of 2026-11-18) and SDE2 (E10) — both now pre-specified members of the prior-family comparison; M4 black box; guarded M4 (quantiles clipped to [0.1, 80] mg/L; stated in the paper to coincide with the cohort's >80 mg/L exclusion); M4+phys (cross-fitted, 5 seeds); arm C with λ ∈ {0, 0.25, 0.5, 1, 2, 3, 5, 10} chosen per seed on validation; ablations (no SCr series, no bedside series, informed source, no augmentation, fixed error model, 24-h knots; 3 seeds); learning curve (FM, B3, M4; 500/1,000/2,000/5,000 courses × 3 repeats) with per-subset PopPK fallback; sensitivity analyses (strict-tier doses; excluding levels drawn during or <30 min after an infusion; B0's error model for every method). EM, evaluation and network settings are unchanged from v2 (paper Methods 2.2–2.10). Seeds 0–4 (ablations 0–2).

**Primary endpoint (unchanged):** per-course mean CRPS of forecasts after ≥1 level, FM vs B0, test set.

**Statistics (changed for all analyses):** unit = course (per-course mean loss); CIs by **patient-cluster bootstrap** (2,000 resamples of patients, all their courses together); p-values by a two-sided **patient-level sign-flip permutation test of the mean course difference** (10,000 permutations; the same quantity as the CI). Wilcoxon signed-rank p (typical course) reported as secondary only. Seed level: mean ± SD and exact sign test (one-sided, H1: method better in more seeds). Calibration: 80%/95% coverage, PIT histogram and PIT KS distance reported for every method.

**Holm families (each adjusted separately; one `compare.py`/report call per family):**
- F1 primary: FM vs B0 (single test).
- F2 FM vs refitted PopPK: FM vs B0-local, FM vs M5.
- F3 prior families: FM vs B3, M1, M2, M3, SDE, SDE2.
- F4 black box and hybrids: M4, guarded M4, M4+phys, arm C vs FM, plus M4+phys vs M4, arm C vs guarded M4, arm C vs M4+phys, M4+phys vs guarded M4.
- F5 structured priors: SDE2 vs SDE.
- F6 ablations: each ablation vs FM on the same seeds.
- Descriptive (no claims): every method vs B0; subgroups; SDE/SDE2 parameter summaries; learning curve; fallback; sensitivity analyses.
Each family includes both forecast parts (after ≥1 level; before any level) and all reported losses (CRPS, APE, squared error); claims are made on CRPS after ≥1 level.

**Interpretation rules (fixed now):** a difference is called a difference when the patient-cluster 95% CI excludes 0 and the Holm-adjusted permutation p < 0.05; otherwise "no evidence of a difference" (never "matched"/"equivalent" without an equivalence margin). No subgroup claims.

**Job plan:** `tools/make_plan_v3.py` → `experiments/plan_real_v3.txt` (218 jobs), run by the investigator with `tools/run_v2.ps1 -Plan plan_real_v3`. Only aggregate `report*` outputs are shared.

**R3.1 addendum (2026-11-19 22:16, still before any v3 training job; the runner had only begun the stage-0 tensor rebuild and was stopped and restarted):** further fixes from the methods review, identical for every method:
7. Creatinine series cap raised from 40 to 64 values per course (only the earliest were kept, so late cut-offs in courses with twice-daily creatinine could lose the most recent values).
8. CRPS estimator: unbiased ("fair") form, divisor S(S−1) for the ½E|X−X′| term (v2: S², which slightly penalised wider predictive distributions).
9. A-priori forecasts (no conditioning level): the n_keep particles are distinct prior draws (v2 resampled equal-weight draws with replacement).
10. Additional pre-specified sensitivity analysis (descriptive): arm C guided by a black box trained without earlier levels (`--no_prev_levels`, 5 seeds; same λ grid and validation selection), because the main arm C uses the earlier levels twice (in the FM posterior and in M4's forecast).
Confirmed causal, no change: diagnosis flags carry the discharge time of a previous admission and are filtered to before course start.
Disclosed in the paper, not changed: cohort exclusions use information after the course start (any level >80 mg/L; RRT up to 3 days after the course; ESRD at any time); guarded M4's 80 mg/L bound coincides with the >80 mg/L exclusion; ward infusion durations are imputed as 1 h per gram (minimum 1 h) when not charted; level times are snapped to the 15-min grid; M4+phys validation/test features come from the full-data FM seed 0.
Plan: 234 jobs.

**R3.2 synthetic study for the paper (2026-11-19 22:40, before running):** `experiments/plan_synth_v3.txt`. EM-trained FM (v3 code; 11,000 training courses; seeds 0–2), oracle FM (trained on true trajectories), PopPK-pub/const/no-levels, evaluated in four test worlds: matched (test2k_s202), distribution mismatch (more AKI, larger and heavier-tailed level error; test2k_mismatch_s404), record errors (test2k_rec_s212), and a new structural mismatch (per-patient log-normal Q and V2, SD 0.4 each, while all models keep them fixed; test2k_struct_s505, `tools/make_struct_world.py`). Reported: log-clearance RMSE, AUC24 error, CRPS, 80% coverage, per world. OU-2vol identifiability: the recovery check re-run with data generated with σ_v ≡ 0; criterion: fitted median variable share ≤ 0.10.

**R3.3 code alignment (2026-11-20 11:40, before any stage-4 report exists; v3 run at 10/234 jobs, stage 1):** `experiments/report_hybrids.py` (families F4 hybrids and F6 ablations) computed CRPS only, whereas R3 states that each family includes all reported losses (CRPS, APE, squared error). The script now computes all three, Holm-adjusted together within each family; claims remain on CRPS after ≥1 level. Tested on a synthetic mock of the report folders. No analysis or model change.

**R3.4 report completeness (2026-11-20 18:28, before any stage-4 report exists; run at 17/234 jobs, stage 1):** the learning-curve report now also reads the PopPK refits on each training subset (`--pp_lc`, jobs already in the plan since R3) so the pre-specified comparison "PopPK refitted on the same subsets" appears in the aggregate report and figure; it adds the FM vs subset-PopPK contrast at each size to the descriptive learning-curve family. Only the stage-4 report command changed (plan regenerated; all other lines identical). Tested on a synthetic mock.

**R3.5 learning curve extended to the mean-reverting priors (2026-11-21 09:27, investigator request, before any learning-curve or stage-2 result; run at 32/234 jobs, stage 1):** OU and OU-2vol are trained on the same stratified nested subsets (500/1,000/2,000/5,000 courses × 3 repeats, repeat r = subset r + seed r) as FM, Gauss-NN and BB, evaluated on the full test set and scored on validation for the fallback analysis (48 added jobs; plan 282 jobs). Rationale (investigator): the physics-anchored mean-reverting priors may need less data than FM. The learning-curve report adds, at each size, OU vs FM, OU-2vol vs FM, OU vs subset-PopPK and OU-2vol vs subset-PopPK; like the rest of the learning curve these are descriptive (Holm within the learning-curve family; no claims beyond the pre-specified families). Plan regenerated; existing lines unchanged except the learning-curve and fallback report commands.
