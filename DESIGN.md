# Analysis design (pre-registration)

Written **before any model was fitted on real HAL data** (2026-10-12). The only fits so far are the
timing study on simulated data (`R/00_timing_dummy.R`, `logs/timing_dummy.log`). Any change made after
real-data fitting is logged in the "Post-fit design changes" section at the bottom, with its reason.

## User decisions (clarification round, 2026-10-12)
| Question | Decision |
|---|---|
| Data scope | Fit on the **paper snapshot** (the 186 runs in arXiv 2510.11977); runs uploaded after the paper are an **out-of-time test set**. |
| Holdout | Drop whole (model × scaffold × benchmark × config) **cells**, at 10 / 25 / 50 %, 20 random repetitions each. |
| Error metric | Headline: run-level **accuracy MAE** (predicted vs observed accuracy of the held-out cell). Also task-level **Brier**, 0/1 error at 0.5, and log-loss. |
| Partial credit | glmmTMB allowed, subject to the runtime budget (Part 1 must run in < 2 h). |

## Data
* Source: HF `agent-evals/hal_traces` (380 encrypted zips, 113 GB). Each zip is streamed, decrypted with
  the public hal-harness password, and reduced to config / results / raw_eval_results / usage
  (`scripts/extract_hal_traces.py` → `data/raw/hal_slim/`, gitignored, ~0.3 GB).
* Run → paper mapping: `data/meta/hf_runs.csv` (`scripts/meta/*`). It matches paper appendix tables
  (arXiv LaTeX source) to the leaderboard rows that link each zip. 185 runs match exactly. For the 2 UNSURE CORE-Bench
  DeepSeek-R1 zips, keep the one whose decrypted accuracy equals the paper's reported 2.2 % (if both or neither do,
  keep the earlier one and note it).
* **Unit of observation**: one run × one task. **Outcome**: HAL's own per-task success flag
  (`results.successful_tasks` / `failed_tasks`), which is exactly what HAL's headline accuracy is
  computed from on 8 of the 9 paper benchmarks.
* **AssistantBench is excluded from the main analysis** (prompt item 7). Its HAL headline metric is the
  *average partial-credit score*. hal-harness (`hal/benchmarks/assistantbench.py`) stores the per-task
  partial scores as an unlabeled list in the agent-output iteration order. The successful/failed id
  lists are split out separately, so the scores cannot be aligned to task ids. The only id-aligned binary outcome is exact match,
  and that is not HAL's reported metric. Every other paper benchmark has a binary per-task outcome that equals its
  headline metric (SciCode: main-problem success; USACO: all tests pass; CORE-Bench Hard: all questions
  of a capsule correct; ScienceAgentBench: success_rate; Online Mind2Web: WebJudge success;
  SWE-bench Verified Mini: resolved; TAU-bench Airline: reward = 1; GAIA: exact match). So no partial-credit
  model class is needed and **glmmTMB is not used**. Mixing families (binary + beta) in one model is
  not possible in lme4 or glmmTMB anyway. The timing study showed glmmTMB ordbeta would have fit in the budget (~45 s/fit), but
  there is no task-aligned partial-credit data to use it on.
* TAU-bench few-shot scaffold runs are excluded, as in the paper (test-set leakage). They are not in the paper snapshot.
* Out-of-time test set: zips with `in_paper == FALSE` uploaded after the paper's HF cutoff commit
  (2025-10-08), on the 8 modelled benchmarks, with a non-`unknown` model, excluding few-shot and ColBench.
  The paper-time versions of re-uploaded SWE-bench zips are the ones used; we verify that decrypted accuracy equals
  the paper accuracy for every paper run (if not, the paper-revision zip is fetched).

## Predictors
Chosen from related work (refs/RELATED_WORK_PREDICTORS.md) and limited to what can be collected
programmatically for all runs.

| Level | Predictor | Coding | Source / rationale |
|---|---|---|---|
| model | `model` | random intercept (IRT ability θ_LLM) | HAL leaderboard label; Agent Psychometrics additive θ_LLM |
| model | `provider` | fixed, 4 levels (OpenAI, Anthropic, Google, DeepSeek) | Epoch `organization`; CPP's top factor was model family |
| model | `reasoning_model` | fixed, logical (trained reasoner) | post-training method proxy; hf_runs `reasoning_capable` (LiteLLM/OpenRouter/vendor docs) |
| model | `release_date` | fixed, numeric years since 2024-01-01 (candidate transforms: linear or log of days since the earliest model in the data + 30) | Epoch `model_metadata.csv` (Messier and ECI use release date) |
| config | `effort` | fixed, levels none / default / low / high (unknown → default, prompt item 8; OpenAI "medium" → default) | HAL config |
| scaffold | `scaffold` | random intercept (θ_scaffold) | Agent Psychometrics: additive LLM + scaffold ability |
| scaffold | `generalist` | fixed, logical (HAL Generalist Agent vs benchmark-specific scaffold) | HAL paper's main scaffold contrast |
| benchmark | `benchmark` | fixed, 8 levels (too few levels for a random effect, per the TMS rule) | benchmark difficulty |
| task | `task` (benchmark:task_id) | random intercept (IRT difficulty β) | IRT |

* **Excluded on purpose**: model **size / training compute** (size unknown for 10 of 15 paper models, all closed weights; Epoch compute missing for 8; Agent Psychometrics
  excluded compute for the same reason, and CPP's zero-fill of missing values would inject false information);
  **benchmark domain** (with only 8 benchmarks each benchmark is its own domain, apart from coding: SWE, USACO, and science: CORE-Bench, SAB, SciCode. Domain is a coarsening of the
  `benchmark` fixed effect and so is collinear with it. It enters only as an alternative to `benchmark` in the candidate set below);
  run cost (only known after a run, so not usable for interpolation).

## Candidate formulas (TMS-style enumeration, much smaller class, "keep it maximal")
Response `success ~ ...`, `family = binomial(link = "logit")`.

* **Fixed part** (always included; maximal with respect to the predictors above):
  `provider + reasoning_model + RD + effort + generalist + BENCH`, where
  * `RD` ∈ {`release_date` (linear), `log_release_age` (log days since earliest release + 30)}: the log-transform choice;
  * `BENCH` ∈ {`benchmark`, `benchmark + domain:release`}: does capability growth differ by domain?
    (domain: coding = SWE-bench Verified Mini, USACO; science = CORE-Bench Hard, ScienceAgentBench, SciCode;
    web = GAIA, Online Mind2Web; customer-service = TAU-bench Airline; interaction of domain with RD)
    *Amended 2026-12-06:* SciCode moved from coding to science to follow the HAL paper's Table 3 domains
    (the HAL leaderboard also groups it under "Scientific Programming"); results fitted before this date used SciCode = coding.
* **Random part** (always included: `(1|task) + (1|model) + (1|scaffold)`, the IRT core), plus every subset of
  {`(1|model:benchmark)`, `(1|scaffold:benchmark)`, `(1|model:scaffold)`, `(1|model:effort)`} → 16 random structures.
* Total: 2 × 2 × 16 = **64 candidates**.

### Validity filter (applied before fitting; PT-style)
A candidate is dropped before fitting if any of these hold (computed on the actual data):
1. A random-effect grouping factor has < 3 levels, or every level is observed in only one run
   (variance not identifiable apart from residual run noise).
2. A random-effect grouping factor yields the **same partition** of the data as another random term
   already in the formula, or as a fixed-effect factor (e.g. `scaffold:benchmark` ≡ `scaffold` when every
   scaffold is used on one benchmark only).
3. The fixed-effect model matrix is rank-deficient (`qr(X)$rank < ncol(X)`). That means some fixed effect is
   aliased (e.g. `effort == none` for every non-reasoning model).
   If this happens for the base fixed part, the aliased column's predictor is dropped **for all candidates**,
   and the drop is logged.
4. Duplicate formula after the drops above.

### Fitting and selection
* `lme4::glmer`, Laplace (`nAGQ = 1`), `glmerControl(optimizer = "nloptwrap", calc.derivs = TRUE)`,
  run in parallel (PT used nloptwrap; Laplace instead of PT's nAGQ = 0 so that AIC is comparable; the timing study gives ~40 s per fit).
* Continuous predictors are centred and scaled (2 SD, Gelman) for convergence. Factor coding is treatment coding with
  reference levels OpenAI / none / non-generalist / GAIA, as in TMS (default treatment coding).
* **Selection: lowest AIC** (TMS), among fits with no convergence warning and **not singular**. A singular fit
  means a variance component is estimated at the boundary. The same model without that component is
  in the candidate set, so excluding singular fits is the "keep it maximal, simplify only when the data cannot
  support it" rule (Barr et al. 2013; Matuschek et al. 2017). BIC is reported alongside, plus the terms present in all top-10
  models (as TMS does).
* All fits are saved as `.Rds` under `fits/` (gitignored, reproducible from scripts).

### Quality-of-fit report (Part 1)
For the selected model: Nakagawa marginal/conditional R²; in-sample AUC, Brier and log-loss; run-level
calibration (predicted vs observed run accuracy: MAE, correlation); DHARMa simulated residuals; LRT
(`anova`) for each fixed-effect term (TMS drop-one approach); random-effect SDs with profile CIs where tractable
(otherwise Wald, noted); variance shares (σ²_term / (Σσ² + π²/3)); the predicted accuracy of each paper cell vs the paper value.

## Part 2: holdout
* Cell = model × scaffold × benchmark × effort (replicate runs of a cell are dropped together).
* Fractions 10 / 25 / 50 % of cells, 20 repetitions each, seeds 1..60 (stratified only by the RNG).
* The selected formula is refit unchanged on the remaining cells. Held-out tasks are predicted with
  `predict(type = "response", re.form = NULL, allow.new.levels = TRUE)`: random effects of levels seen in training
  are used, unseen levels (e.g. a model:benchmark pair whose cells were all dropped) contribute 0.
* Metrics per holdout set, all on held-out cells: run-accuracy MAE (pp), task Brier, task 0/1 error, task log-loss.
  **Baselines on the same held-out cells**: (a) the full-data selected model (in-sample, a lower bound);
  (b) naive: training mean accuracy of the same benchmark; (c) naive additive: logit(acc) = benchmark mean +
  model mean (fit by least squares on training cells).
* Also reported: the fitted model's predictions for every out-of-time run (new models get the fixed-effect-only ability).

## Extensions (pre-registered plans)
1. **Agent Psychometrics task features** (SWE-bench Verified Mini only; inherited from their release, no new
   annotation). Evaluated on a **held-out-task** split, because features can only help where the task random effect is unknown:
   5-fold CV over the 50 SWE tasks, comparing the selected model against the selected model plus the first principal
   component of the 15 standardized features (interacted with an is-SWE indicator, 0 elsewhere). Metric: held-out-task Brier / AUC.
   Second variant (also inherited, no annotation): their published 1PL difficulty `b` for each SWE-bench Verified task
   (fit on 134 SWE-bench leaderboard agents, so external to HAL), standardized, in place of PC1.
   Run regardless of Part 1/2 outcome, as a check of whether the original predictors fall short.
2. **Runtime of successful traces** (TMS analysis outcome): `lmer(log(latency_s) ~ ..., REML = FALSE)` on
   successful tasks with a latency recorded. Same predictor set and the same 64-candidate enumeration and validity filter;
   AIC selection; log vs raw outcome checked by residual skewness (TMS used `moments::skewness`).
3. **LLM-judge corrections**: HAL's own per-task Docent judgments were not released (see
   `data/external/judge/README.md`). The only public per-task LLM-judge labels for HAL benchmarks are for TAU-bench
   Airline (Kirgis et al. 2026: GPT-5 and Claude Sonnet 4.5 judges flag tasks as broken). Correction: TAU-bench tasks
   flagged by **both** LLM judges are removed (they cannot be passed fairly); the union of flags and the manual-review labels are sensitivity analyses.
   The selected formula is refit and compared with the uncorrected model on (i) in-sample fit for TAU-bench runs and (ii)
   holdout MAE / Brier with the same holdout seeds.
4. `summary.md`: takeaways and the latent factor coefficients (fixed effects + random-effect BLUPs: model ability,
   scaffold ability, task difficulty distribution), with interpretation.

## Post-fit design changes
### PF-1 (2026-10-12, after the 64-candidate fit, `results/candidate_metrics.csv`): singular-fit rule
*Observation.* 50/64 candidates were singular; in every inspected case the zero component is the **core**
`(1|model)` term (SD ~1e-5), because the model-level fixed effects (provider, reasoning, release date,
domain x release) plus `model:scaffold` / `model:benchmark` / `model:effort` absorb all between-model variance
(15 models). The pre-registered justification for excluding singular fits ("the same model without that
component is in the candidate set") is therefore false for these fits: the core terms were never optional.
*Decision.* The **pre-registered rule is kept as the primary analysis** (selected: `c027`, lowest-AIC non-singular,
dAIC = +48 vs the best singular fit). Because the rule's stated intent was "simplify only the components the data
cannot support", a **sensitivity analysis** implements that intent literally: every singular candidate is refit
with its zero-variance components (SD < 1e-3) removed, the reduced fits join the pool, and the lowest-AIC
non-singular fit of the pool is selected (`R/02b_reduce_singular.R`, `results/reduced/`). Both designs go through
Part 2 with the same holdout seeds; results for both are reported, the primary is not swapped after seeing holdout results.
*Compute note (not a design change).* The first launch was killed after 10 min with no completed fits: OpenBLAS
was spawning 96 threads in each of 64 workers (load ~1300). All R scripts are now run via `run_R.sh`, which
sets single-threaded BLAS. Part 1 candidate fitting then took 4.2 min.

## Added analysis (2026-10-12, requested after the cell-holdout results): task-level holdout (Part 2b)
This analysis was added on request after Part 2 results were seen. It is specified here before it is run, and the formula and everything else are unchanged.
* **Unit held out.** An individual task score: one row = one task × one run, i.e. a model × scaffold × benchmark × effort
  combination on a single task. Rows are sampled by simple random sampling of all rows in the paper data; the
  benchmark, run and task are not stratified.
* **Grid.** Fractions 10 / 25 / 50 % of rows, 20 repetitions each, seeds 1001..1060. The primary design `c027` is refit
  unchanged on the remaining rows. The sensitivity design `r032` gets the same grid with the same seeds.
* **Prediction.** `predict(type = "response", allow.new.levels = TRUE)`. Almost every run, task, model and scaffold
  level is still present in training, so held-out rows are predicted with their BLUPs. This setting is therefore
  *matrix completion* (filling in missing task scores of runs that were partly observed), not prediction for unseen agents.
* **Metrics, on held-out rows.**
  * Task-level Brier, log-loss, 0/1 error and AUC.
  * Run-level accuracy error on the held-out subset: |mean predicted p − observed accuracy| over each run's held-out tasks.
  * Run-level accuracy error of the *completed* run: observed training rows plus predicted held-out rows,
    compared with the run's full observed accuracy.
  * Sampling-noise floor of the subset metric: E|mean p − mean y| with y ~ Bernoulli(p_full), using 200 draws.
    It shows how much of the subset error is unavoidable when only a few tasks per run are held out.
* **Baselines on the same rows.**
  * (a) The full-data model (in-sample).
  * (b) Benchmark mean in training.
  * (c) The run's own training accuracy. This is the "run only a subsample of the tasks" estimator.
  * (d) The task's training solve rate.
  * (e) Additive logit: logit(run acc) + logit(task rate) − logit(benchmark mean), with rates clamped to [0.005, 0.995].

## Added analysis (2026-10-12, requested after E1 was reported): E1b task-feature × agent interactions (SWE-bench)
Requested after E1, Part 2 and Part 2b results were seen. Everything below is fixed before any E1b model is fit.
*Motivation.* E1 added task features only as main effects. For seen tasks, those are largely redundant with `(1|task)`.
`(1|task)` is additive, so every agent ranks tasks identically. Feature × agent interactions let the ranking depend on
the kind of task, and can inform held-out combinations. Agent Psychometrics (AP) uses an additive 1PL and never tests
such interactions, so the interaction specification is ours. The feature encoding follows AP.
* **Features (inherited, no annotation).**
  * AP's fixed default 15 LLM-judge features, z-scored over all 500 SWE-bench Verified tasks (AP standardizes per dataset).
  * **Task-type scores** `sw_pc1` and `sw_pc2`: the first two principal components of the 15 z-scored features. PCA is
    fit on all 500 Verified tasks (external to HAL outcomes, so identical in every holdout fold). Signs are set so
    each PC correlates positively with AP's 1PL `b`. Each is then centered and scaled to SD 1 over the 50 Mini tasks.
  * **AP difficulty score** `sw_dhat`: AP's two-stage recipe (their eq. 2). A ridge regression of their frozen 1PL `b`
    on the 15 z-features is fit on the **450 Verified tasks not in Mini**, with λ chosen by 5-fold CV MSE on a log grid.
    It is then predicted for the 50 Mini tasks and centered and scaled to SD 1 over them.
  * All three are 0 on non-SWE rows.
* **Models.** Each is `c027` plus the terms shown, where A = `provider + reasoning_model + release_years_z + effort + generalist`,
  i.e. all agent-side fixed effects of `c027`.
  | id | added terms |
  |---|---|
  | M0 | none (`c027`) |
  | M1 | `sw_pc1 + sw_pc2` (main effects, as in E1) |
  | M2 | M1 + `(sw_pc1 + sw_pc2):(A)` (fixed feature × agent interactions) |
  | M3 | M1 + `(0 + sw_pc1 + sw_pc2 \| model)` (model-specific slopes on task type) |
  | M4 | M2 + `(0 + sw_pc1 + sw_pc2 \| model)` (maximal; **primary**) |
  | D1 | `sw_dhat` |
  | D4 | D1 + `sw_dhat:(A)` + `(0 + sw_dhat \| model)` (1-D "discrimination" analog of M4) |
  If the full-data M4 fit is singular, the PF-1 reduction is applied: components with SD < 1e-3 are dropped, and the
  reduced formula becomes the primary for the holdouts. Rank-deficient fixed columns are dropped by lme4 as usual.
* **Evaluation.**
  * (a) Full-data fits: AIC, an LRT of the interaction block (M2/M3/M4 vs M1, D4 vs D1), and the coefficients.
  * (b) **Cell holdout** with Part 2's grid and seeds (1..60). All 7 models are refit on identical training sets.
    Primary metrics are on held-out **SWE** cells: task log-loss, Brier, AUC and run MAE (pp). The same metrics are also
    computed over all held-out cells.
  * (c) **Task-level holdout** with Part 2b's grid and seeds (1001..1060), on held-out SWE rows: task log-loss and
    Brier, held-out-subset run MAE and completed-run MAE.
  * **Prediction intervals** (b and c): the 90 % interval of each held-out SWE run's observed accuracy (on its held-out
    tasks), from 1,000 draws. Each draw takes β ~ N(β̂, V̂). Seen random-effect levels are drawn from their conditional
    modes and variances (`condVar`), and unseen levels from N(0, Σ̂). Bernoulli outcomes are then drawn per task.
    The interval ignores β–b covariance and the uncertainty in Σ̂, the same for every model. Reported: mean width and coverage.
  * Paired comparison per seed, model − M0, summarized as a mean with a bootstrap 95 % CI over seeds (AP's
    seed-bootstrap; 10,000 resamples).
* **"Promising" gate** (decides whether the other benchmarks get annotated and the features enter Parts 1–2). The
  primary model (M4, or its PF-1 reduction) must reduce held-out-SWE task log-loss vs M0, with the paired 95 % CI
  excluding 0, pooled over the three fractions, in the cell holdout **or** the task holdout. In that same holdout,
  its run-MAE point estimate must not be worse than M0 and its 90 % PI coverage must be ≥ 0.80. Otherwise the
  extension stops at SWE-bench and is reported as such.
*E1b outcome (recorded after the holdouts).*
* The full M4 was singular: its model slopes collapsed once the fixed interactions were present. The PF-1 reduction
  (`M4r`, which drops the PC2 slope) was used as the primary, as pre-registered.
* The primary raised held-out SWE log-loss in both holdouts, so **the gate is not met**. The other benchmarks were not
  annotated, and Parts 1–2 are unchanged.
* M3 (model slopes only) improved every holdout metric slightly. It is reported as a secondary result, not swapped in.

## Post-fit design changes from the statistical audit (2026-10-12; AUDIT.md H1–H3, M2)
Written after the audit and before any PF-2 result was inspected. The PF-2 Part 1 run had started but none of its output had been read. These changes respond to problems the audit found in the design. They were not chosen by looking at which variant predicts better.

### PF-2: observation-cluster term, one zero-variance threshold, and reduction as part of selection
*Problems.*
* **H1.** No candidate contains a run-level random effect. Task outcomes within a run share run-specific conditions, and the run-aggregated DHARMa test flags misfit (p = 0.024). The audit's diagnostic fit `c027 + (1|run)` lowers AIC by 116.
* **H3.** The primary rule calls a fit singular via `isSingular()`, whose tolerance is θ < 1e-4. PF-1 instead treats SD < 1e-3 as zero. The selected `c027` has a model SD of 5.5e-4: it counts as non-singular under one threshold and zero under the other.
* **H2.** Because the selected model contained no `model:benchmark` term, the domain × release LRTs were tested without the model × benchmark variance that is their natural error term.

*Changes.*
1. **`(1|run)` joins the core random part**, giving `(1|task) + (1|run) + (1|model) + (1|scaffold)`. The validity rule "every level is a single run" exempts `run`, since that is the term's purpose. The candidate class is otherwise unchanged at 64 candidates.
2. **One threshold.** A variance component is zero when its SD < 1e-3. A fit is singular when `isSingular()` is TRUE or any component is zero (`R/candidates.R: is_singular2`). The same rule is applied to holdout refits when singular fits are counted.
3. **Reduction is part of the primary selection.** Every singular fit is refit without its zero components. This repeats for up to 5 rounds, until no zero component remains. Originals and reductions form one pool. The selected model is the lowest-AIC fit in the pool that converged and has no zero component (`R/02_fit_candidates.R`).
   * This is PF-1's sensitivity procedure, now made primary and iterated.
   * The separate `reduced` variant (`R/02b_reduce_singular.R`, `r032`) is retired.
   * The pre-registered `c027` results stay in git history at commit `e4812fe`. REPORT.md compares them with the PF-2 results.
4. **Inference (H2).** All p-values, LRTs and CIs in REPORT.md and summary.md come from the PF-2 selected model.
   * If that model has no model × benchmark component, the domain × release test is also reported with `(1|model:benchmark)` added, and the more conservative result is the one interpreted.
   * Predictions use the selected model as before.
5. **Everything downstream reruns with the PF-2 model**, with the same seeds and grids: Part 1 report, Part 2 cell holdout, Part 2b task holdout, out-of-time test, E1, E1b, E3 refits and holdouts, and latent factors.
   * E2 uses the same PF-2 selection rule on its own candidate set, which now also includes `(1|run)`.

### DC-1: Extension 2 outcome (AUDIT.md M2)
* **The problem.** `latency_s` was HAL's `results.latencies[task].total_time`. That is the time from the first LLM call's *start* to the last call's *start*, so single-call tasks read about 0 s. SAB Self-Debug had 79 successful traces at exactly 0 s and 109 more under 1 s.
* **The new outcome, `span_s`.** It runs from the first LLM call's start to the last LLM call's end, by task, computed from HAL's per-call Weave logs (`raw_logging_results`). `scripts/extract_call_timing.py` re-streams the 175 modelled paper zips, using the paper-revision copies for the 15 SWE-bench files, and writes `data/processed/task_timing.csv.gz`. That file also holds the call count and summed call time.
* **What it measures.** It is the span of the agent's LLM activity. It still excludes environment setup and evaluation, and it includes API queueing under HAL's concurrent task execution. REPORT.md describes it that way rather than as wall time.
* **Unchanged.** The design otherwise stays the same: successful traces, a log outcome, the same predictors and the same candidate class.

### PF-2 / DC-1 outcome (recorded after the runs)
* **Selection.**
  * All 64 originals are singular under the single 1e-3 threshold. `(1|model)`, `(1|scaffold)` and `(1|model:effort)` are zero wherever they appear.
  * There are 32 distinct reductions, 29 of them eligible. Three reductions had a further zero component, and each of their second-round reductions was already in the pool.
  * Selected: `c028_r1` = full fixed part + `release_years_z:domain` + `(1|task) + (1|run) + (1|model:benchmark) + (1|scaffold:benchmark) + (1|model:scaffold)`, AIC 18,726.4. It contains `model:benchmark`, so the conditional rule in PF-2 item 4 was not needed.
* **Unplanned diagnostic finding.** The run-aggregated DHARMa tests cannot be interpreted for this crossed design. Unconditional simulation redraws the shared task effects, and conditional simulation is circular. They are reported with that caveat, and run-level dependence is assessed by random-term LRTs, a new output of `R/03_report_selected.R`. This is a change in interpretation only; no model was changed because of it.
* **Pipeline fix.** E2's first run under PF-2 crashed on a data.table type error in a descriptive table. It was fixed with `as.numeric()` and rerun; nothing about the design changed.
* **E1b base model.** E1b (pre-registered on `c027`) uses the selected formula as M0. Its rerun therefore uses `c028_r1`, and its gate is re-evaluated on the rerun. Its PF-1 reduction rule in `R/11_ap_interactions.R` is unchanged.

## PF-3 (2026-10-12, user decision after the PF-2 results): heredity, and zero-variance components kept
*Decision (by the user).* Random-effect formulas must respect **heredity**, the inheritance principle: a random interaction term may appear only if each of its factors is in the model as a fixed-effect factor or as its own random intercept.
* PF-2 chose `c028_r1`, which keeps `(1|model:benchmark)`, `(1|scaffold:benchmark)` and `(1|model:scaffold)` but drops `(1|model)` and `(1|scaffold)`. That is not hereditary.
* The user also directed that the "keep it maximal" result be followed: including a random effect that turns out to be unnecessary is not, by that result, a reason to remove it.

*Where heredity comes from.*
* TMS states heredity for fixed effects ("the principle of heredity in mixed modeling states that in general, main effects should be included when the fixed effects are").
* PT's hand-written formulas include each interaction's parent random intercepts, e.g. `(1|annotator) + (1|annotator:code)`.
* TMS's random-term enumeration does *not* enforce heredity: its subsets include `(1|id:domain)` without `(1|id)`. PF-3 therefore adopts PT's practice for random terms.

*The "keep it maximal" result, in its own words.* Barr, Levy, Scheepers & Tily (2013), "Random effects structure for confirmatory hypothesis testing: Keep it maximal", *J. Memory and Language* 68:255–278; author manuscript PMC3881361.
* Abstract: "LMEMs generalize best when they include the maximal random effects structure justified by the design."
* General Discussion: "overfitting the data with a maximal model has only minimal consequences for Type I error and power".
* Results, for the worst case of a zero random-slope variance: maximal LMEMs "incurred a negligible cost relative to random-intercepts-only LMEMs" in between-items designs. In within-items designs the cost was small and shrank as the number of items grew. The authors conclude "good performance of the estimation algorithm when random slope variances are zero."
* *Scope.* The evidence is from simulations of Gaussian LMMs with two crossed factors, and is mostly about random slopes. It says "minimal" or "negligible" cost, not "no" cost. Singular fits are not discussed.
* Matuschek et al. (2017, JML 94:305–315) argue that overparameterized models can cost power. Here that is moot, because a component estimated at zero changes neither the estimates nor the predictions; see the check below.

*Rules (replacing PF-2 items 2–3 for Part 1 and E2).*
1. **Validity rule 5 (heredity).** Each factor of a random interaction term must be a fixed-effect factor (`benchmark`, `effort`, `provider`) or have its own random intercept in the formula. `run` and `task` are not interactions. All 64 pre-registered candidates satisfy it, because the core part contains `(1|model)` and `(1|scaffold)`.
2. **No reduction, and singularity does not disqualify.** Zero-variance components (SD < 1e-3) are kept at the boundary, following keep-it-maximal. A fit is eligible when it converged without warnings. Selection is the lowest AIC among eligible, valid candidates. The PF-2 reduction step is removed, and the `singular` and `zero` columns are still reported.
3. **`(1|run)` stays in the core (PF-2 item 1).** Unchanged: it is the observation cluster and is not an interaction.

*Expected consequence (stated before the rerun).*
* Among the PF-2 originals, the lowest-AIC candidate is `c028`, the hereditary parent of `c028_r1`: AIC 18,730.4 vs 18,726.4, with zero `(1|model)` and `(1|scaffold)`.
* The two are the same fit. Their log-likelihoods agree to 0.001, fixed effects differ by at most 0.007, SEs by at most 0.013, and fitted probabilities by at most 5e-4.
* `c032` (all four optional terms) is the same fit again, plus a zero `(1|model:effort)`, at ΔAIC +2.0. That difference is purely the parameter penalty.
* Everything downstream reruns with the PF-3 selection (`run_pf2.sh`).
* E1b uses the selected formula as M0, so its zero `(1|model)` is kept. Its own PF-1 slope-reduction step therefore does not fire, which matches PF-3's rule that zero components are kept.

### PF-3 outcome (recorded after the runs)
* **Selection.** `c028`, AIC 18,730.4, as predicted. All 64 candidates are valid under the heredity rule and all are singular.
  * `(1|model)` is zero in 60 of 64.
  * `(1|scaffold)` is zero in 18 of the 32 that contain `scaffold:benchmark`.
  * `(1|model:effort)` is zero in all 32 that contain it.
  * *Correction:* the PF-2 outcome note above said these three are zero "wherever they appear", which overstated it for `model` and `scaffold`.
* **Same fit as PF-2.** Estimates, SEs and predictions match `c028_r1`.
  * Cell-holdout MAE is 7.10 / 7.07 / 8.36 pp, against 7.14 / 7.06 / 8.31.
  * The task holdout and the out-of-time test match to within 0.05 pp.
* **What PF-3 changed.** The drop-one fixed-effect LRTs changed, because their null models keep the hereditary `(1|model)` and `(1|scaffold)`:
  * release × domain p = 0.009, against 0.038 under PF-2;
  * generalist p = 0.019, against 0.002;
  * effort p = 0.16, against 0.54.
* **Unplanned fix.** `performance::r2_nakagawa` returns NA (and an inflated marginal R²) when a component is exactly zero. R² is now computed from Nakagawa's definition (`R/common.R: r2_nakagawa_def`). On the non-singular `c028_r1` it reproduces the package value, 0.219 / 0.702.
* **E2.** Selects `t018` (hereditary; `(1|model)` zero), the same fit as PF-2's `t018_r1`.
* **E1b, correction to the PF-3 note above.** E1b's own pre-registered PF-1 slope reduction **did** fire for M4 and D4.
  * lme4 names the second `model` grouping `model.1`, so the script's check for a zero core intercept never matches it.
  * M4 therefore reduced to M4r (identical to M2), as in the developer's original E1b run.
  * D4 was **not** reduced. Its zero `(1|scaffold)` intercept (SD 1.5e-4) is on the script's list of core intercepts, which blocks the reduction, so D4 stays primary for the 1-D analog with its zero `dhat` slope.
  * PF-3 does not override E1b's own pre-registered rule. M4 and M4r are the same fit numerically, because the dropped slopes are at SD ≈ 5e-5.
* **E1b outcome on the PF-3 base `c028`** (the gate is re-evaluated, as stated in the PF-2 outcome).
  * The gate is still **not met**. The primary M4r raises held-out SWE log-loss in both holdouts: cell +0.058 [+0.022, +0.121], task +0.010 [+0.007, +0.014].
  * The secondary M3 now improves only the cell holdout: run MAE −0.27 pp [−0.40, −0.17]. In the task holdout its run-MAE gain is gone (+0.00). The E1b outcome recorded above, "improved every holdout metric slightly", held on the `c027` base only.
  * In-sample, the interaction blocks are no longer significant: M2 vs M1 p = 0.24, M3 vs M1 p = 0.10, D4 vs D1 p = 0.12.

## Added analysis (2026-10-14, requested after Parts 1–2b and the related-methods comparison): holdout-fraction curve (Part 2c)
Requested by the user after all Part 2 results were seen. It is specified here before any of its fits are run. The formula (`c028`),
the cell definition, the prediction rule and the metrics are Part 2's, unchanged.
* **Grid.** Cell-holdout fractions 5 / 10 / 20 / 25 / 40 / 50 / 60 / 75 / 80 / 90 % of the 172 cells.
  * **Repetitions** grow as the fraction shrinks, because with few held-out cells the per-split MAE is noisy: the Part 2
    SD across splits is 1.97 pp at 10 % (17 cells) and ~1.1 pp at 25–50 %. Target: SE of the mean MAE ≈ 0.25 pp at every fraction.
    | Fraction | 5 % | 10 % | 20 % | 25 % | 40 % | 50 % | 60 % | 75 % | 80 % | 90 % |
    |---|---|---|---|---|---|---|---|---|---|---|
    | Repetitions | 120 | 60 | 30 | 30 | 20 | 20 | 20 | 20 | 20 | 20 |
  * **Top-up rule (fixed now).** If a fraction's SE after the run exceeds 0.35 pp, its repetitions are doubled once with
    further seeds. Nothing else is adapted.
  * **Seeds.** The 60 Part 2 splits (10 / 25 / 50 %, reps 1–20, seeds 1–60) are re-drawn with their original seeds, so
    they reproduce Part 2 exactly (checked). All other splits use seeds 3001, 3002, … in grid order.
* **Fixed-effect level coverage (new; matters only at high fractions).** A GLMM cannot predict a held-out cell whose
  benchmark, provider or effort level is absent from training, and neither can the benchmark-mean baseline. A held-out set is therefore
  redrawn, continuing the same RNG stream, until the training cells contain every level of `benchmark`, `provider`,
  `effort`, `reasoning_model` and `generalist`. The first draw is kept whenever it passes, so the Part 2 seeds are unaffected.
  The number of redraws is recorded. At high fractions, this conditions the splits on full level coverage, and the report says so.
* **Predictors compared on the same held-out cells** (run-accuracy MAE, pp; task Brier / log-loss / 0/1 error / AUC as in Part 2):
  * the GLMM refit (as Part 2);
  * the full-data model, in-sample (as Part 2);
  * the training benchmark mean, and the additive logit model (benchmark + model), as in Part 2;
  * **grand mean** (new): the mean training cell accuracy over all benchmarks;
  * **same model, same benchmark** (new): the mean accuracy of training cells with the held-out cell's model and benchmark
    (other scaffolds or efforts). Where there is none, it falls back to the additive baseline, and the share of fallbacks is recorded.
* **Run-to-run noise floor** (fraction-independent reference lines).
  * *Empirical.* Only 2 of the 172 cells have two runs. Their |acc₁ − acc₂| is reported, but 2 pairs are too few for a reference line.
  * *Model-based (the plotted floor).* This is the expected MAE of an oracle that knows every parameter of the full-data model except the run's own
    `(1|run)` draw. For each of the 174 runs: η = the full-model linear predictor without the run term; u ~ N(0, σ̂_run²);
    y_t ~ Bernoulli(plogis(η_t + u)). The oracle predicts E[accuracy], and the floor is E|mean y − E[accuracy]|, by 4,000 draws per run, averaged over runs.
  * *Binomial-only component.* The same with u fixed at the run's BLUP (task-level coin flips only), reported alongside.
  * Both ignore uncertainty in the estimated parameters.
* **Summary and figure.** For each fraction and predictor: mean MAE over splits, SD, SE and a t-based 95 % CI of the mean.
  The figure plots MAE against holdout % with 95 % CI error bars for every predictor, and shows the full-data model and the noise floor as references.
* **Amendment after the pipeline test (2026-10-14, before the full run).** The script was first tested on 4 splits (5 / 10 / 20 / 90 %), then on
  24 splits at 75 / 80 / 90 % (seeds 3241–3248, 3261–3268, 3281–3288). The tests were run to check the code, but their results were seen.
  * One 90 % refit errored ("Downdated VtV is not positive definite"). With about 17 training cells, PIRLS can fail.
    Dropping such splits would bias the high-fraction means toward easy splits. A **fixed fallback chain** was therefore added:
    the default `CTRL` (nloptwrap), then `glmerControl(optimizer = "bobyqa")`, then `nAGQ = 0`. The method used and any errors
    are recorded per split. A split that fails all three is reported as failed, and is not redrawn.
  * In the second test, 2 of the 8 splits at 90 % needed bobyqa; none at 75 / 80 % did.
  * The test outputs are discarded, and the full run refits those seeds.
  * Nothing else changed: the grid, the repetitions, the top-up rule, the baselines and the floor are as specified above.
    The 90 % test MAEs were large and variable (12–50 pp). The top-up rule is left as written (double once) and not tuned to this.
* *Part 2c outcome (recorded after the runs).*
  * 360 splits, then the top-up rule fired at 60 / 80 / 90 % (SE 0.351 / 0.93 / 2.76 pp), adding 20 splits each (seeds 3301–3360). That makes 420 splits, with no failed splits.
  * After the one top-up, the SE is still above 0.35 pp at 80 % (0.52) and 90 % (1.61). The rule allows only one doubling, so nothing more was added.
  * The fallback fit was needed in 14 of the 40 splits at 90 % (all bobyqa) and nowhere else.
  * The 60 Part 2 splits reproduce Section 4 exactly (max difference 5e-14 pp).
  * The noise floor is 4.90 pp (run effect + binomial) and 2.80 pp binomial only, with σ̂_run = 0.427. The two replicate pairs differ by 4.4 and 1.5 pp.
  * The GLMM refit beats every baseline up to 60 %, is level at 75 %, and is worse than the benchmark mean at 80 / 90 %. The results are in REPORT.md §4d.
* **Added fraction (2026-12-12, requested after the Part 2c results were seen): 1 %.** Specified before any 1 % fit is run.
  1 % of 172 cells is round(1.72) = **2 cells** per split. Everything else is Part 2c's: the formula `c028`, the coverage rule, the fit fallback chain, the predictors, the metrics and the noise floor (unchanged, not recomputed).
  * **Repetitions: 240.** The 5 % SD (1.86 pp, 9 cells), scaled by √(9/2), predicts an SD of ≈ 4 pp at 2 cells. That needs ≈ 250 splits for the
    0.25 pp SE target, so 240 is used, double the 5 % count. The top-up rule applies as written: if the SE exceeds 0.35 pp, the repetitions are doubled once.
  * **Seeds** 3361–3600, which continue after the largest Part 2c seed. The splits are appended to `results/part2_curve/` through the script's append mode:
    `./run_R.sh R/12_holdout_curve.R 64 "0.01:240"`. The existing 420 splits are not refit.
  * **Figure.** The 1 % point is added, and the horizontal x-offsets between predictors are removed: points are plotted at their true holdout %.
  * *Outcome (recorded after the run).* 240/240 refits converged with default `CTRL`, all singular as before. There were no redraws and no failed splits.
    The 2,520 existing rows are unchanged. The refit MAE at 1 % is 6.62 pp [6.11, 7.13], with SD 4.02 and SE 0.26, so no top-up. That compares with 6.55 at 5 %.
    The baselines are: additive 9.84, benchmark mean 10.83, model × benchmark mean 10.49 and grand mean 14.82. Results are in REPORT §4d.

## Expanded dataset (added on request, 2026-12-07; written while the candidate fits ran, before any expanded result was seen)
The user added `expanded_dataset/runs.csv` (236 runs from 8 source groups A–H) and `tasks_generation_instructions.md`,
and asked for the Part 1 analysis on the original HAL data plus these runs, then a comparison with the original fit.
No holdout / interpolation (Part 2) is run on the expanded data. (Superseded 2026-12-11: see "Part 2 cell holdout on the expanded dataset" below.)

* **Collection.** One collector per source in `scripts/expanded/collect_*.py` (A: `extract_hal_section_a.py`), each writing
  `data/expanded/parts/<section>.csv.gz` in the instructions' schema; `scripts/expanded/build_expanded.py` merges them with the
  174 modelled HAL paper runs into `data/expanded/tasks.csv.gz` and the analysis tables. Every download is in its own folder
  under `data/expanded/raw/` (gitignored); JSON/zip contents are read with `python -I`; no downloaded code is run.
* **Same model class and selection as Part 1 (PF-3).** The 64 candidates of `R/candidates.R`, the same validity filter
  (incl. heredity), lowest AIC among converged fits, zero-variance components kept. Release-date scaling (Gelman 2 SD over
  models, and the log transform's origin) is recomputed on the expanded fitting data, as Part 1 computed it on its own; the
  comparison reports release slopes per year so the two scalings do not matter.
* **Outcome.** Binary success per attempt. Where a source gives a fraction (OSWorld `result.txt`, Browser Use judge/100),
  success = score ≥ 0.5 (≈1 % of OSWorld tasks are fractional). Repeated trials (Terminal-Bench ×5, tau2 ×4, MLE-bench seeds,
  CORE v1.1 reps, tau-bench ≥4) are binomial counts per run × task: `cbind(k, n − k)`. With n = 1 this is the Part 1 likelihood.
* **Unit labels.**
  * One run per `runs.csv` row (MLE-bench seeds and tau2 trials are trials within the run, as `runs.csv` lists them).
  * Tasks shared across sources share a task level: SWE-bench Verified Mini ⊂ SWE-bench Verified (task set "SWE-bench Verified"),
    GAIA, Online-Mind2Web and TAU-bench Airline ids are the same instances across sources. CORE-Bench v1.1 (revised capsules) and
    tau2 domains are separate benchmarks and task sets.
  * Models: one canonical id per model (`build_expanded.py: canon_model`); HAL zips keep HAL's labels exactly. Runs whose
    backbone is several models or unstated are excluded (no model-level covariates).
  * Scaffolds: canonical names merge spelling variants (e.g. "Browser Use" = "Browser-Use", mini-SWE-agent v2.0.0 = v2);
    OSWorld "submitter's agent" rows get one scaffold per submitter.
  * `generalist` = general-purpose, multi-domain scaffold (HAL Generalist as before; also Claude Code, Codex CLI, OpenCode,
    Terminus 2, mini-SWE-agent, computer-use reference agents and the general GAIA agents); explicit list in the build script.
  * `effort`: as Part 1 (medium / unknown → default); xhigh / max / a thinking budget → high; adaptive → default.
  * `domain` keeps the four Part 1 levels: Terminal-Bench, SWE-bench Verified, MLE-bench → coding; OSWorld → web (GUI agents);
    tau2 / tau3 → customer_service. A new level would change the release × domain test's df and its comparison with Part 1.
  * `provider`: providers with ≥ 2 fitted models are levels; the rest are pooled as "Other".
  * Release dates: HAL models keep `model_meta.csv`; others from Epoch `all_ai_models.csv`, with six documented proxies.
* **Exclusions from the fit** (all kept in `tasks.csv`): AssistantBench (as Part 1); multi-model / unstated backbones;
  benchmarks with < 3 runs or < 2 models among eligible runs (tau3 banking: 1 run); runs whose per-task data could not be found.
* **Comparison (REPORT §6.2).** Original `c028` vs (a) the expanded selected model and (b) `c028`'s formula refit on the expanded
  data. Side-by-side fixed effects (release per year), variance components, agreement of the BLUPs of shared levels, and how each
  fit reproduces the 174 HAL runs (conditional and fixed-only). `R/13_expanded_fit.R`, `R/14_expanded_report.R`, `R/15_expanded_compare.R`.
* **H1 (GAIA official leaderboard, 26 runs) is deferred (user decision, 2026-12-07).** `gaia-benchmark/submissions_public` is
  gated and no HF token was available. The collector `scripts/expanded/collect_H1_gaia.py` is written but not run. To add H1:
  accept the dataset terms on HF, `hf auth login`, run the collector, then rerun `build_expanded.py` and `R/13`–`R/15`
  (≈15 min). About 11 of the 26 runs have multi-model or unstated backbones and would be excluded from the fit anyway.
  The GAIA `Level` and Online-Mind2Web metadata annotations are gated too and are not collected (they are not model inputs).
  H1 is also the only source of *other generalist harnesses on GAIA* (Magentic-One, OWL, Alita, AWorld, Langfun, InfantAgent,
  h2oGPTe, TapeAgents, AutoGen, FRIDAY, …), i.e. the only head-to-head with HAL Generalist outside CORE-Bench (Claude Code).
  In the fit without H1, the non-HAL generalists are coding agents (Codex CLI, Claude Code, OpenCode, Terminus 2,
  mini-SWE-agent) on coding / science-coding benchmarks plus 3 computer-use reference agents on Online-Mind2Web.
* *Selection outcome (recorded after the fits).* 64/64 valid and converged (52 min on 64 cores); 48 singular. Selected `c023`
  (Part 1's `c028` minus `(1|scaffold:benchmark)`), non-singular; `c028` is +1.5 AIC, `c032` +3.5, best log-release candidate +21.

## Expanded dataset, all sources (EXP_VARIANT="", added 2026-12-12; written before any all-sources fit)
`expanded_dataset/incidental_sources/runs.csv` = the 236 dedicated rows + section I (46 paper-sourced runs). Built into
`data/expanded/`; the dedicated build (`EXP_VARIANT=dedicated`) is unchanged and reproduces `data/expanded_dedicated` exactly
(every change below is gated on the variant).
* **Collectors.** `collect_I_mswe.py` (I1 Multi-SWE-bench Python, 36 runs: HF trajectory zips for steps; resolution from the
  official `multi-swe-bench/experiments` `results.json`, since the zips carry no resolved flags), `collect_I_swebench_repl.py`
  (I2, 6 SWE-bench/experiments folders + their S3 trajectories), `collect_I_openhands.py` (I3, OpenHands v1.9 on SWE-bench Lite).
  I4 TRAIL is deferred like H1: the dataset is gated and needs gated GAIA gold answers; no HF token. D and F are reproduced
  offline with `--from-dedicated` (the dedicated part, source_url re-keyed by run_id).
* **Multi-SWE-bench Python = SWE-bench Verified.** Its 500 `all_ids` equal princeton-nlp/SWE-bench_Verified exactly, and its
  easy / medium / hard labels are Verified's difficulty buckets (<15 min / 15 min–1 h / ≥1 h).
* **Task sharing.** One task-set namespace "SWE-bench" for SWE-bench Verified, Verified Mini and Lite: the same instance_id is the
  same task instance (93 of Lite's 300 ids are Verified instances; the other 207 are Lite-only levels).
* **Models.** Section I uses the checkpoint column / source metadata: Claude 3.5 Sonnet 20240620 vs 20241022; GPT-4o 2024-11-20
  (= HAL's gpt-4o) vs 2024-05-13 (new id `gpt-4o-2024-05-13`); Gemini 2.5 Pro evaluated by 2025-04-26 = the March preview (HAL's
  `gemini-2.5-pro-preview`). New ids and dates from Epoch `all_ai_models.csv` (doubao-1.5-pro, qwen2.5-72b, llama-4-maverick,
  gpt-4o-mini); proxy: doubao-1.5-thinking = Seed-Thinking-v1.5 report (arXiv 2504.13914, 2025-04-10), not in Epoch.
* **Scaffolds.** Kept separate, as versions are kept separate elsewhere (mini-SWE-agent v1 / v2): MagentLess, MopenHands,
  MSWE-agent (Multi-SWE-bench's modified agents), "SWE-agent v0 (2024)" (not merged with HAL's 2025 SWE-Agent), OpenHands
  CodeAct v2.1 / v1.9 (not merged with Terminal-Bench's 2025 OpenHands), Agentless 1.5, AutoCodeRover v2.0. All generalist = FALSE
  (coding agents; the explicit GENERALIST list is unchanged). SWE-bench Lite: domain coding.
* **Audit corrections** (runs.csv is the user's file and is not edited): `build_expanded.CORRECTIONS` (effort from τ² submission.json,
  gpt-4o checkpoints, CORE v1.1 effort, section-I evaluation dates), written to `data/expanded/corrections_applied.csv`; release-date
  fixes (qwen3.6-plus / -max-preview, autoglm, holo3); τ² stale grading: Gemini 3 Flash and Qwen3-Max airline attempts on the 13
  tasks with pre-v1.0 definitions get score NA (annotated), the Qwen3-Max retail run (v0.1.3 reward basis) is excluded;
  Terminal-Bench row 97 duplicate trials dropped in the collector; ABP "impossible" annotation = human_eval "2".
* **Duplicates.** `scripts/expanded/check_duplicates.py` (run by the build) flags identity overlaps (same source file / folder)
  and content overlaps (same model and ≥ 95 % identical outcomes on ≥ 20 shared tasks; or identical outcomes and identical
  tokens / latency / steps); report in `data/expanded/duplicate_check.csv`. True duplicates go in `build_expanded.DUPLICATES`
  and are excluded as "duplicate of <run_key>". First run: no identity overlaps; 42 content flags, all with differing per-task
  traces (separate runs at floor / ceiling accuracy), so none excluded.
  An independent check (chance-corrected agreement, Cohen's κ on shared tasks, all pairs with ≥ 20 shared tasks) found the same:
  every κ ≈ 1 pair is a floor or ceiling pair (e.g. 1 / 65 SciCode tasks solved, 38 / 39 CORE v1.1 tasks solved), never a same-model pair with interior accuracy.
* **Final fit set:** 401 runs, **96,711 attempts** (73,277 run × task rows), 62 models, 44 scaffolds, 17 benchmarks, 2,629 tasks
  (dedicated only: 357 runs, 75,833 attempts; HAL paper only: 174 runs, 21,333 attempts).
* **Analysis plan (written before any all-sources fit; no design change).** The whole expanded pipeline is rerun unchanged with
  `EXP_VARIANT=""` and written to `results/expanded/` and `fits/expanded/`. That covers R/13 (64-candidate selection, PF-3 rule;
  the selected formula may differ from the dedicated `c023`, and all downstream steps use whatever is selected), R/14, R/15
  (comparison with Part 1 `c028`), R/16, R/21 (domain slopes), R/17 (Ruan PCA), R/18 (cell holdout, seeds 1–60), R/19 and
  R/20 (the full holdout-fraction curve: same grid, reps and seeds; held-out counts are round(fraction × the new cell count)).
  The dedicated-only results stay in `results/expanded_dedicated/` (REPORT §6) and are compared with these in REPORT §7.
* *Outcome, full-data part (recorded after the runs; no design change).* Selection: 64/64 valid and converged (65 min), 48 singular. `c023` was selected
  again (non-singular); `c020` is +0.5 and `c028` +2.0. R/14 needed two fixes that do not change any estimate. emmeans' reference-grid limit was raised (10,880 rows
  > 10,000 with the new provider levels). And `REUSE_LRT=1` re-reads the LRT tables already written by the crashed run. An integer overflow in `R/metrics.R: auc`
  (n1 × n0 > 2³¹ at 96,711 attempts) gave NA, fixed with doubles; dedicated and HAL inputs are below the limit, so earlier AUCs are unaffected.
  Results are in REPORT §7.1–7.3: provider LRT p = 0.007 (dedicated 0.54), model × benchmark p = 0.057, coding slope 3.16 logits per year (3.90), and PCA PC1–3 97.7 %.
* *Outcome, cell holdout (R/18, R/19; recorded after the run).* 389 cells / 401 runs; 60/60 refits converged with default `CTRL`; 0 / 3 / 9 singular; redraws 0 / 3 / 15.
  Refit run MAE 7.32 / 7.98 / 8.68 pp (dedicated 6.89 / 7.31 / 8.53), against additive 9.91 / 10.21 / 10.92 (9.21 / 9.42 / 10.22). On the HAL runs: 6.49 / 6.86 / 7.86
  against Part 2's 7.10 / 7.07 / 8.36 (differences −0.61 / −0.21 / −0.50, all CIs contain 0). REPORT §7.4.
* *Outcome, holdout-fraction curve (R/20; recorded after the run).* 600 splits plus the top-up rule at 90 % (SE 1.41 → 0.85 pp after one doubling; seeds from 3601). No other fraction exceeded 0.35 pp.
  All 620 refits succeeded; 4 used the bobyqa fallback (all at 90 %). R/18's 60 fits were reused and reproduced exactly.
  Coverage redraws: 24 / 70 / about 43,000 on average at 75 / 80 / 90 %, so the 90 % splits are strongly conditioned.
  Refit 6.59 (1 %) → 9.12 (60 %) → 12.65 (80 %) → 23.24 (90 %) pp. It beats every baseline through 80 % (§4d: through 60 %).
  On HAL runs it is below §4d at every fraction (−0.08 to −2.23 pp through 80 %). Noise floor 4.5 pp; 19 replicate pairs, 3.3 pp apart. REPORT §7.5.

## Added analysis (2026-12-11, requested): Ruan et al. PCA on a GLMER-simulated, noiseless agent-eval matrix (REPORT §6.3)
**Request.** Use the fitted GLMER to simulate a noiseless agent-eval dataset. Then apply the PCA of Ruan, Maddison and Hashimoto
(2024, "Observational Scaling Laws", arXiv 2405.10938) and report the variance explained by the top PCs, comparable to their
"top 3 PCs explain ~97 %". Written before any result of this analysis was computed.

**What Ruan et al. measured (checked against the paper, not the request's paraphrase).**
* Their PCA matrix is **pretrained base LMs (77 models, 21 families) × 8 standard, non-agentic benchmarks**: MMLU, ARC-C,
  HellaSwag, Winogrande, GSM8K, HumanEval, TruthfulQA, XWinograd. The PC1-3 share is ~97 % and PC1 alone ≈ 80 % (§3.2).
  For instruction-tuned models (§C.1, ≈ 27 models) the PC1-3 share is 98.6 %.
* Agentic benchmarks (AgentBench, AgentBoard) are **only prediction targets** regressed on those PCs. They are never part of a PCA
  matrix. So the comparison made here is "is the model × agent-benchmark matrix as low-dimensional as Ruan's model × LM-benchmark
  matrix?", not a replication of a number Ruan reported for agent benchmarks.
* Preprocessing (§B.3): accuracy in [0, 1]; mean-centred **without scaling**; < 1 % missing cells imputed by PCA imputation
  (mean fill, then iterate a PC-1 reconstruction). `related_methods/07_observational_scaling/fit.R: pca_impute` already
  implements this from the authors' code, and it is reused verbatim.

**Simulated (noiseless) matrix.** Rows = models, columns = benchmarks, as in Ruan (one row per LM, one column per benchmark).
The cell value is the model-implied expected headline accuracy of a fresh run:

  p_mb = mean over tasks t of benchmark b of ∫ plogis(x_mb'β + u_m + u_mb + u_t + σ_run z) φ(z) dz

* x_mb: the model's provider, reasoning flag and release date, benchmark b (and its domain × release slope); effort = `default`
  (the modal level; effort is n.s. in both fits); generalist = FALSE.
* **Scaffold terms at zero** (u_scaffold = u_model:scaffold = u_scaffold:benchmark = 0): a "median scaffold", the analogue of
  Ruan's fixed evaluation harness. u_model:scaffold is constant across benchmarks, so in logit space it would only shift rows.
* The run effect is integrated out (20-node Gauss-Hermite). The run effect is the per-run noise the GLMER separates out, so
  integrating it gives the expected accuracy over repeated runs. Setting it to 0 would give the median run instead.
* The tasks are each benchmark's observed task set, with equal weight (= headline accuracy).
* **Fits.** Expanded `c023` (52 models × 16 benchmarks; primary, more models, closest in spirit to Ruan's 77) and Part 1 `c028`
  (15 × 8; the same column count as Ruan).

**Variants (fixed in advance).**
1. **Plug-in**: the β̂ and conditional modes. Unobserved model × benchmark cells get u_mb = 0.
2. **Posterior draws (primary)**: 500 draws. β ~ MVN(β̂, vcov). u_m, u_mb and u_t ~ N(conditional mode, conditional variance),
   independently (arm::sim-style; ignores θ uncertainty and the β/u covariance). **Unobserved u_mb ~ N(0, σ̂²_mb)**. The plug-in
   matrix is a conditional mean: it sets every unobserved interaction to exactly 0, and shrinks the observed ones, so its PCA
   overstates low-rankness. E[share(matrix)] ≠ share(E[matrix]). The median and the 2.5-97.5 % range over draws are reported.
3. **Noisy counterpart**: from each posterior draw, one simulated run per cell (run effect ~ N(0, σ̂²_run), one Bernoulli
   attempt per task of the benchmark's task set). This shows how much per-run noise changes the PC shares the request is about.
4. **Masked + Ruan imputation**: the plug-in matrix with the unobserved cells removed and re-imputed by `pca_impute`. Compared
   with (1), it isolates the effect of the fill method. **Empirical**: the observed model × benchmark accuracy (attempts pooled
   over the model's runs, scaffolds and efforts) with `pca_impute`. Compared with the masked plug-in, it isolates noise plus the
   scaffold / effort mix. Missing shares: 78 % (expanded) and the Part 1 share. Ruan had < 1 %, so the empirical number is reported only as context.
5. **Permutation null**: each column of the plug-in matrix permuted independently across rows (1,000 permutations). This gives the
   PC shares of a matrix with the same column variances and no shared structure. With 8 (16) columns, PC1-3 explain
   ≥ 3/8 (3/16) even for unrelated columns.
* **Sensitivities**: (a) standardised columns (correlation-matrix PCA). Unscaled PCA gives near-floor columns, e.g. SciCode,
  almost no weight. (b) Scaffold terms integrated over their fitted distribution instead of set to 0 (population-average scaffold).
  (c) Rows restricted to models observed on ≥ 3 benchmarks. This removes rows that are almost pure covariate extrapolation (e.g.
  GUI-specialised models seen only on web benchmarks).

**Interpretation constraint (stated before the results).** The GLMER's logit-scale model × benchmark structure is
row effect + column effect + release × domain (one extra dimension, 4 slope values) + i.i.d. u_mb. No candidate in the class
had a free low-rank model × benchmark term. A high PC1-3 share in the simulated matrix is therefore largely **implied by the
model class**, and is evidence about agent evals only insofar as the GLMER fits. The informative comparisons are the posterior
draws vs the plug-in (how much the estimated interaction variance matters), and the noisy vs noiseless matrices. The task-level
nonlinearity (plogis, averaged over tasks of very different difficulty) adds apparent dimensions beyond the logit-scale rank;
the logit-scale rank is not a feature of Ruan's raw-accuracy PCA.
* Code: `R/17_ruan_pca_simulated.R`; outputs `results/ruan_pca/{expanded,part1}/`; figure `scripts/make_ruan_pca_figure.py`.
* *Outcome (recorded after the run; no design change).* Ran as specified, with 500 draws (1.7 min). Expanded, Ruan preprocessing: PC1–3 = 99.6 % plug-in,
  96.4 % [94.6–97.4] posterior draws, 89.3 % noisy, 45.6 % null. Part 1: 97.3 / 91.8 / 85.2 / 74.8 %. PC2 loadings follow the
  release × domain slopes (r = 0.95), but a PC2 of similar share appears with equal slopes (nonlinearity); see REPORT §6.3.
* *Change after the first run (2026-12-11, user request).* The plug-in cell is now built from `predict()` on the long-form model × task grid with
  `re.form = ~ (1|task) + (1|model) + (1|model:benchmark)`, i.e. the run effect at 0 (the simulated data has no runs), instead of integrating
  the run effect by Gauss-Hermite (the expected accuracy over runs). Posterior draws take their fixed part from `predict(re.form = NA, newparams)`
  and add the drawn effects. The script checks that this construction reproduces `predict()` at the plug-in values (< 1e-8). The scaffold-integrated
  sensitivity now integrates only the scaffold terms. Every PC share moved by ≤ 0.2 pp; REPORT §6.3 has the new values.

## Added analysis (2026-12-11, requested): Part 2 cell holdout on the expanded dataset (REPORT §6.4)
The user asked for the Part 2 holdout analysis on the expanded data. This reverses the line "No holdout / interpolation (Part 2) is run
on the expanded data" in the expanded-dataset section above. It is specified here before any refit is run. `R/18_expanded_holdout.R`.
* **Model.** The expanded selected formula `c023` is refit unchanged, with binomial counts `cbind(k, n − k)` and the expanded
  release-date scaling (`results/expanded/scaling.Rds`). The fits use the 357 runs of the expanded fit set.
* **Cells, fractions and seeds as in Part 2.** Cell = model × scaffold × benchmark × effort, and replicate runs of a cell are dropped together.
  10 / 25 / 50 % of the cells, 20 repetitions each, seeds 1–60. The prediction rule is Part 2's: `allow.new.levels = TRUE`, so unseen levels contribute 0.
* **Fixed-effect level coverage (the Part 2c rule).** The expanded data has thinly covered levels (benchmarks with 3–5 runs, the
  "Other" provider and others), and a held-out set can remove every cell of a fixed-effect level. If it does, the draw is repeated with the same RNG stream until
  `benchmark`, `provider`, `effort`, `reasoning_model`, `generalist` and `domain` all keep at least one training cell. The number of redraws
  is recorded. Part 2 did not need this rule, so the expanded splits are not random over all cell subsets: cells that are the only one of their level are never held out.
* **Fit fallback (the Part 2c chain).** If a fit errors, it is retried with default `CTRL`, then `bobyqa`, then `nAGQ = 0`. The method used is recorded.
* **Predictors on the same held-out cells.** The refit; the full-data `c023` (in sample, a floor); and the Part 2 baselines, which are the training
  benchmark-mean accuracy and the additive logit (benchmark + model) on training cell accuracies. Part 2c's extra baselines are also included:
  the grand mean, and the same model × same benchmark mean with the additive model as fallback. Cell accuracy = Σk / Σn.
* **Metrics.** The headline is run-accuracy MAE (pp; run accuracy = Σk / Σn over the run's tasks, predicted = attempt-weighted mean p). Brier,
  log-loss, 0/1 error at 0.5 and AUC are computed on attempts (each run × task row expanded into its n Bernoulli outcomes, as in §6.1).
  Each is averaged over the 20 repetitions per fraction. Run MAE is also reported **by origin** (HAL paper runs vs the other sources) and by benchmark,
  pooled over the held-out runs of every split.
* **Comparison with Part 2.** Part 2's numbers (`c028`, 172 HAL cells) are shown next to these. The two are not the same test,
  because the cell pool, the fraction denominators and the training data differ. The HAL-origin breakdown is the closest like-for-like comparison.
* *Outcome (recorded after the run).* 60/60 refits converged with default `CTRL`, so no fallback was used. Coverage redraws: 0 / 1 / 5 over the
  20 splits at 10 / 25 / 50 %. 0 / 1 / 11 refits are singular. Refit run MAE is 6.89 / 7.31 / 8.53 pp, against additive 9.21 / 9.42 / 10.22 and
  model × benchmark mean 10.03 / 10.16 / 10.79. On HAL-origin held-out runs it is 6.54 / 7.14 / 8.06, against Part 2's 7.10 / 7.07 / 8.36. Results are in REPORT §6.4.
* *Post-hoc addition (2026-12-12, user request): head-to-head on the HAL runs.* The pooled by-origin numbers are not Part 2's statistic. The
  user asked for the expanded refits to be scored only on the HAL settings, for a direct comparison. `R/19_expanded_holdout_hal_subset.R` reads the saved per-run
  predictions (no refits). Per split it averages 100·|p̂ − y| over the held-out runs with `origin == "HAL"` (exactly Part 2's 174 runs and 172 cells).
  It then averages over the 20 splits per fraction, with a t CI, and compares with Part 2's per-split run MAE by Welch t interval. This
  was specified after the R/18 results were seen. Outcome: 6.50 / 7.12 / 8.06 against 7.10 / 7.07 / 8.36, with differences −0.59 / +0.05 / −0.30 pp
  (every CI contains 0). REPORT §6.4.

## Added analysis (2026-12-12, requested): Part 2c holdout-fraction curve on the expanded dataset (REPORT §6.5)
The user asked for the Part 2c holdout curve on the expanded data. All Part 2c, Part 2 (expanded, §6.4) and HAL-subset (R/19)
results were seen before this was written. It is specified here before any of its fits are run. `R/20_expanded_holdout_curve.R`;
outputs in `results/expanded/part2_curve/`, fits in `fits/expanded/holdout_curve/`.
* **Model, cells, prediction rule, baselines, metrics: as in the expanded Part 2 (§6.4).** Formula `c023`, binomial counts, 345 cells /
  357 runs, `allow.new.levels = TRUE`, the six predictors, attempt-level task metrics, run accuracy Σk / Σn.
  Also the coverage rule over `benchmark`, `provider`, `effort`, `reasoning_model`, `generalist`, `domain`, and the fit fallback chain (default `CTRL` → bobyqa → `nAGQ = 0`).
* **Grid: Part 2c's base grid including the 1 % fraction.** The rep counts are kept identical to the HAL curve so the two read the same way:
  | Fraction | 1 % | 5 % | 10 % | 20 % | 25 % | 40 % | 50 % | 60 % | 75 % | 80 % | 90 % |
  |---|---|---|---|---|---|---|---|---|---|---|---|
  | Held-out cells (of 345) | 3 | 17 | 34 | 69 | 86 | 138 | 172 | 207 | 259 | 276 | 310 |
  | Repetitions | 240 | 120 | 60 | 30 | 30 | 20 | 20 | 20 | 20 | 20 | 20 |
  * **Seeds.** Each (fraction, rep) takes the seed the HAL Part 2c curve used for its base split. So the 60 splits at 10 / 25 / 50 % reps 1–20
    use seeds 1–60, i.e. R/18's splits. For those 60 the saved R/18 fits (`fits/expanded/holdout/`) are reused, not refit.
    The script re-derives each split from its seed and checks that it reproduces R/18's metrics exactly.
  * **Top-up rule: Part 2c's.** If a fraction's refit SE exceeds 0.35 pp after the run, its repetitions are doubled once. The extra seeds start at 3601.
* **Coverage conditioning is much stronger than on HAL data.** Simulated before writing this: the probability that a random draw keeps every level is 1.00 up to 5 %,
  0.98 at 20–25 %, 0.91 / 0.78 / 0.62 at 40 / 50 / 60 %, 0.19 at 75 %, 0.08 at 80 % and **0.0015 at 90 %** (≈ 700 redraws per split).
  At 75–90 % the splits are therefore far from random over cell subsets: the 35–86 training cells must still span all 16 benchmarks and 8 providers.
  The report says so and does not compare these fractions with the HAL curve as like-for-like.
* **Noise floor (model-based, as Part 2c, with binomial counts).** For each run: η = the full `c023` linear predictor without the run term; u ~ N(0, σ̂_run²);
  k_t ~ Binomial(n_t, plogis(η_t + u)). The floor is E|Σk / Σn − E[Σk / Σn]|, from 4,000 draws per run, averaged over runs.
  The binomial-only floor uses u fixed at the BLUP. Both are reported overall and over HAL-origin runs. Empirical replicate pairs: |acc₁ − acc₂| for cells with ≥ 2 runs.
* **HAL-run head-to-head (the R/19 statistic per fraction).** For split *s*: MAE_s = the mean of 100·|p̂_r − y_r| over the HAL-origin runs held out in *s*.
  Splits with no HAL run held out are excluded, and their number is reported; this matters at 1 %, where P(no HAL cell among 3) ≈ 0.13.
  The table gives the mean over splits with a t CI, against the HAL Part 2c curve with Welch intervals. The fraction denominators differ (345 against 172 cells),
  so at a given fraction about the same share of HAL cells is held out, but the expanded refit also trains on the other sources.
* **Figure.** The same layout as `holdout_curve_mae.png`, with no horizontal offsets: `results/expanded/figures/holdout_curve_mae.png`, plus a table
  `results/expanded/tables/holdout_curve.md`. A second panel or figure shows the HAL-run refit MAE (expanded) against the HAL Part 2c refit curve.
* **Pipeline test (2026-12-12, before the full run).** The script was run on 3 splits: 10 % rep 1, which reuses R/18's fit, and 90 % reps 1–2, with outputs to a scratch folder that was then discarded.
  It found one post-processing bug: the Welch interval needs ≥ 2 splits, which only the test hit. It was fixed with a guard. The reused split reproduced R/18 exactly (4e-14 pp).
  The test's results were seen: 90 % refit 20.4 pp, against the benchmark mean 13.6 pp; noise floor 4.44 pp overall and 4.73 on HAL runs; σ̂_run = 0.399; 19 replicate pairs in 8 cells.
  Nothing in the design was changed. The full run refits those seeds.

## Added analysis (2026-12-12, requested): Ruan et al. PCA of the empirical HAL data, no GLMER (REPORT E4)
* *Why.* `R/17` gives the empirical observed-cell PCA only as one row of the simulated-matrix table, so the request was for a standalone, lightweight analysis.
* *Matrix.* Part 1 data (paper split, AssistantBench excluded): 15 models × 8 benchmarks; cell = successes ÷ attempts pooled over runs, scaffolds and efforts.
  Missing cells get `pca_impute` (Ruan); PCA centred and unscaled. Sensitivities: best run per cell; standardised columns; complete-case models (no imputation); leave one model out.
  A row bootstrap was tried first and dropped, because duplicated rows inflate the top PCs (median 97.5 % against the point estimate of 94.2 %).
* *Null.* Observed values are permuted within each column before imputation (500 draws). This is the analogue of R/17's null, which permutes complete simulated columns.
  On the complete-case block the null permutes the columns directly.
* *Outcome.* PC1 69.4 %, PC1–3 94.2 %. This lies inside the null's range (91.1 [81.6–96.4]), because imputation and the 8 columns make even a permuted matrix low rank.
  The complete-case block is above the null at PC1 only.
* *Figures.* `scripts/make_ruan_pca_bar_figures.py` makes a per-PC share bar plot (as in Ruan) for every Ruan-style PCA: E4, R/17 part1 / expanded_dedicated / expanded (posterior draws) and method 07's external scores.
* *Follow-up (requested): Ruan-style held-out validation, R/23 (REPORT E4b).* Ruan put the PC shares in context with prediction, not with a null, so the HAL PCs are tested on held-out expanded data.
  Test 1, new benchmark: the sigmoid on PC1, leave one model out and a backtest. The HAL PC1 is also computed without SWE-bench Verified Mini, a subset of the target.
  Test 2, new models: PC-1 reconstruction of each held-out cell. Outcome: HAL PC1 predicts SWE-bench Verified for 7 models (3.7 pp, better than the external PCs' 14.2), but for 3 new models it is no better than the benchmark mean (10.5 vs 10.7).
  Both tests are too small to settle the question.
