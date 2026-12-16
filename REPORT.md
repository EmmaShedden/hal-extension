# HAL interpolation analysis: binomial GLMER over task-level agent results

**Question.** The HAL paper (Kapoor et al., arXiv 2510.11977) paid for fresh runs of every
(model × scaffold × benchmark × configuration) combination it reports. How well could those
results be recovered by an IRT-style mixed-effects logistic regression fit on only a subset of runs?

**Short answer.**
* Fit on all 174 paper runs (21,333 task outcomes), the selected model has task-level AUC 0.91 and conditional R² 0.70.
  * In-sample run-accuracy MAE is **1.3 pp**. That is a loose floor, because the model has a run-level random effect that absorbs most of each run's deviation.
* With 10–50 % of the combinations removed and the model refit, held-out run accuracy is predicted to
  **7.1–8.4 pp MAE**. The naive baselines reach 8.9–10.8 pp. Held-out task-level AUC is 0.84–0.86.
* Holding out individual task scores instead (§4c), the refit fills in a run's full accuracy to **0.9 / 1.6 / 2.7 pp** with 10 / 25 / 50 % of its tasks missing. Reporting the accuracy on the observed tasks alone gives 1.1 / 1.9 / 3.3 pp, so the refit is 0.2–0.7 pp (about 20 %) better.
* For runs added after the paper, MAE is **7.0 pp** for runs whose model is already known and **10.7 pp** for runs on brand-new models.

Design decisions, including the changes made after fitting (PF-1, and PF-2 / DC-1 from the statistical audit in [`AUDIT.md`](AUDIT.md)), are in [`DESIGN.md`](DESIGN.md).
Takeaways and the latent factors are in [`summary.md`](summary.md).

---

## 1. Data

| Item | Value |
|---|---|
| Source | HF `agent-evals/hal_traces`: 380 encrypted trace zips, 113 GB. They were streamed and decrypted with the public hal-harness password, keeping only config, per-task scores, latencies and usage (`scripts/extract_hal_traces.py`). The 175 modelled paper zips were streamed a second time to summarise the per-call Weave logs into per-task LLM-activity timing for E2 (`scripts/extract_call_timing.py`). |
| Paper runs | 186 runs, matched to zips from the paper's LaTeX appendix tables and the leaderboard links (`data/meta/hf_runs.csv`, `data/meta/README.md`). |
| Modelled | **174 runs**: the 186 minus 12 AssistantBench runs (see below). They cover 172 cells, 8 benchmarks, 15 models, 10 scaffolds, 4 effort levels and 1,084 tasks, for **21,333 task-level binary outcomes**. |
| Out-of-time test | 48 runs uploaded after the paper's HF snapshot (2025-10-08): new models (Claude Sonnet/Haiku/Opus 4.5, Gemini 3 Pro) and new scaffolds (Claude Code, TAU-bench Tool Calling). |
| Outcome | HAL's own per-task success flag, i.e. the quantity HAL's headline accuracy is computed from. |

**Data integrity.**
* Every modelled paper run reproduces the paper's reported accuracy exactly. Four pairs were averaged over two runs in the paper, and their means match.
* Getting there needed three fixes, all documented in the scripts:
  1. **15 SWE-bench zips were re-uploaded to HF in Nov 2025 with different task results.** For example, Claude 3.7 Sonnet with the HAL Generalist scaffold is 24 % in the paper but 38 % in the current file. The paper-time versions were taken from HF commit `1bf4166d`.
  2. ScienceAgentBench stores per-task success only inside `raw_eval_results`.
  3. HAL counts tasks missing from a run (agent crashes) as failures, e.g. 13/50 rather than 13/31.

**Partial credit (prompt item 7).** Only AssistantBench reports a partial-credit headline metric. hal-harness stores its per-task partial scores as an unlabeled list that cannot be aligned to task ids, and its only task-aligned binary outcome (exact match) is not HAL's metric. AssistantBench is therefore left out.
* All other benchmarks have a binary per-task outcome that equals their headline metric.
* So glmmTMB (beta / ordered beta) was not needed. A timing study on simulated data found it affordable (~45 s per fit), but there were no aligned partial scores to fit it to. Neither lme4 nor glmmTMB can mix a binary and a beta family in one model.

## 2. Methods (mirroring the TMS and PT analyses)

Full details are in `DESIGN.md`. The TMS/PT method summary is in `refs/METHODS_SUMMARY.md`, and the predictor rationale from related work is in `refs/RELATED_WORK_PREDICTORS.md`.

* **Model.** `lme4::glmer(success ~ …, family = binomial)`, Laplace approximation, `nloptwrap` optimizer (the optimizer PT used). The unit of observation is task × run, not benchmark × run (TMS and PT likewise work at the question level).
* **Predictors**, all collected programmatically:

  | Level | Predictor | Source |
  |---|---|---|
  | Model | provider | Epoch |
  | Model | reasoning model (post-training proxy) | LiteLLM / OpenRouter / leaderboard |
  | Model | release date | Epoch `model_metadata.csv` |
  | Configuration | reasoning effort (none / default / low / high; unknown and OpenAI "medium" → default) | HAL config |
  | Scaffold | generalist vs benchmark-specific scaffold | HAL agent name |
  | Benchmark | benchmark (fixed effect; only 8 levels) | HAL config |
  | Benchmark | domain (coding / science / web / customer service), entered only as a release-date slope | — |

  Core random intercepts are task (IRT difficulty), run (the observation cluster, added by PF-2), model (ability) and scaffold (Agent Psychometrics' additive scaffold ability).
* **Model size and training compute were excluded.** Size is unknown for 10 of the 15 models, all closed-weight, and Epoch training compute is missing for 8. Agent Psychometrics excluded compute for the same reason, and CPP's zero-fill of missing values would inject false information.
* **Candidate class.** Much smaller than TMS's 819 formulas: **64 candidates**.
  * Two release-date transforms: linear or log.
  * With or without domain-specific release slopes.
  * Every subset of four optional random terms (`model:benchmark`, `scaffold:benchmark`, `model:scaffold`, `model:effort`) on top of the maximal fixed part and the core random effects.
* **Validity filter (PT-style), applied before fitting:**
  * grouping factors with fewer than 3 levels;
  * groups observed in only one run (except `run` itself);
  * random terms whose partition duplicates another random term or a fixed factor;
  * random interactions whose factors have no main term, fixed or random (heredity, PF-3);
  * a rank-deficient fixed-effect matrix;
  * duplicate formulas.

  All 64 passed.
* **Selection (PF-3):** lowest AIC (as in TMS) among converged fits.
  * Zero-variance components (SD < 1e-3) are kept rather than removed, following "keep it maximal" (Barr et al. 2013).
  * Singular fits are therefore eligible.
* **Runtime.** Part 1 totals about 20 minutes, well within the 2 h budget:
  * 64 candidate fits: 6.8 min on 70 cores;
  * report with drop-one LRTs for fixed and random terms, plus DHARMa: ~10 min.

### Post-fit design changes (logged in DESIGN.md)
**PF-1 (superseded).**
* 50 of the original 64 fits were singular, and in every one the zero component was the *core* `(1|model)` term.
* The pre-registered rule kept the lowest-AIC non-singular fit, `c027`. A sensitivity analysis refit the singular fits without their zero components and selected `r032`.

**PF-2, after the statistical audit ([`AUDIT.md`](AUDIT.md) H1–H3).**
1. **Run-level random effect.** No candidate had one, so task outcomes within a run were treated as conditionally independent. This made the fixed-effect SEs and LRTs anticonservative. `(1|run)` is now a core term.
2. **One zero-variance threshold.** The primary `c027` was "non-singular" only under lme4's θ < 1e-4 tolerance, while PF-1 treated SD < 1e-3 as zero. A single 1e-3 threshold now applies everywhere.
3. **Model × benchmark term.** The selected `c027` lacked `model:benchmark`, the natural error term for the release × domain slopes.

PF-2 removed zero components by iterative reduction and selected `c028_r1`.

**PF-3, a user decision after PF-2.**
* **Heredity.** Random effects must respect heredity, the inheritance principle followed by PT's formulas: an interaction such as `(1|model:benchmark)` requires `model` as a fixed factor or as `(1|model)`. `c028_r1` had dropped `(1|model)` and `(1|scaffold)` while keeping their interactions, so it violates this.
* **Keep it maximal.** Following Barr et al. (2013), zero-variance components are **kept, not reduced**, and singularity no longer disqualifies a fit. Their simulations found that "overfitting the data with a maximal model has only minimal consequences for Type I error and power"; DESIGN.md PF-3 quotes the passage and states its scope.
* **Selection.** The lowest-AIC converged candidate is `c028`, the hereditary parent of `c028_r1`. It is numerically the same fit:
  * the zero `(1|model)` and `(1|scaffold)` sit at SD ≈ 3e-5;
  * fixed effects differ by at most 0.007 and fitted probabilities by at most 5e-4.
* **What PF-3 changes is the drop-one LRTs.** Their null models now keep the hereditary `(1|model)` and `(1|scaffold)`, and these can absorb variance once a covariate is removed.

**Effect on the conclusions.** Predictions barely change (§4). The inferential claims do. The pre-registered `c027` results are at commit `e4812fe`.

| Quantity | `c027` (pre-registered) | `c028_r1` (PF-2) | `c028` (PF-3, current) |
|---|---|---|---|
| AIC | 18,854.0 | 18,726.4 | 18,730.4 |
| release × domain LRT | χ²(3) = 25.6, p = 1e-5 | χ²(3) = 8.4, p = 0.038 | χ²(3) = 11.5, **p = 0.009** |
| generalist scaffold LRT | χ²(1) = 2.9, p = 0.09 | χ²(1) = 9.7, p = 0.002 | χ²(1) = 5.5, **p = 0.019** |
| benchmark LRT | χ²(7) = 136.6 | χ²(7) = 40.4 | χ²(7) = 40.4 |
| Cell-holdout run MAE, 10 / 25 / 50 % | 7.52 / 7.20 / 8.22 pp | 7.14 / 7.06 / 8.31 pp | 7.10 / 7.07 / 8.36 pp |
| Out-of-time MAE: known model / new model | 5.8 / 11.8 pp | 7.0 / 10.7 pp | 7.0 / 10.7 pp |

## 3. Part 1: full-data fit and quality of fit

**Selected formula (`c028`).**

```
success ~ provider + reasoning_model + release_years_z + effort + generalist + benchmark
          + release_years_z:domain
          + (1|task) + (1|run) + (1|model) + (1|scaffold)
          + (1|model:benchmark) + (1|scaffold:benchmark) + (1|model:scaffold)
```

* All 64 candidates pass the validity filter, including the heredity rule.
* All 64 are singular:
  * `(1|model)` is zero in 60 of 64 candidates;
  * `(1|scaffold)` is zero in 18 of the 32 that also contain `scaffold:benchmark`;
  * `(1|model:effort)` is zero in all 32 that contain it.
  * Model ability beyond the covariates is carried by `model:benchmark` and `model:scaffold`.
  * Model × effort variation is absorbed by `(1|run)`.
  * Under PF-3 these zero components are kept, and all 64 are eligible.
* Runners-up:
  * `c023` (ΔAIC +1.0) drops `scaffold:benchmark`. Its `(1|scaffold)` then takes that variance.
  * `c032` (ΔAIC +2.0) is `c028` plus a zero `(1|model:effort)`: the same fit, and the 2.0 is the parameter penalty.
  * The best candidate without domain slopes (`c007`) is 3.5 AIC behind.
* All 64 fits are in `results/candidate_metrics.csv`, and the top 20 in `results/tables/candidates_top20.md`.

**Quality of fit**

| Metric | Conditional (all random effects) | Fixed effects only |
|---|---|---|
| Task Brier | 0.113 | 0.215 |
| Task log-loss | 0.353 | 0.633 |
| Task 0/1 error at 0.5 | 16.3 % | 32.4 % |
| Task AUC | 0.910 | 0.646 |
| Run-accuracy MAE (pp) | **1.28** | 12.40 |
| Run accuracy, corr(pred, obs) | 0.995 | 0.710 |
| Nakagawa R², marginal / conditional | 0.219 / 0.702 | |

* **The conditional run-level fit is close to perfect by construction.** Each run has its own fitted effect, so the in-sample run MAE (1.3 pp) measures little; use the holdouts (§4) to judge interpolation.
  * By benchmark (MAE / max, pp): CORE 1.8 / 6.5, GAIA 0.8 / 3.4, Mind2Web 0.2 / 0.5, SWE 2.5 / 6.7, SciCode 0.9 / 3.0, SAB 0.9 / 2.1, TAU 2.1 / 4.5, USACO 0.5 / 1.5 (`results/part1/run_level_fit.csv`).
* **R² is computed from Nakagawa's definition** (`R/common.R: r2_nakagawa_def`, π²/3 residual). `performance::r2_nakagawa` returns NA when a variance component is exactly zero.
* **DHARMa simulated residuals.** Task-level uniformity p = 0.06, dispersion 1.00 (p = 0.64). For 0/1 outcomes the task-level dispersion test is not informative.
  * The run-aggregated tests are reported in `results/part1/dharma_tests.csv` (uniformity p = 2e-6, dispersion 1.03, p = 0.51), but **they are not interpretable for this crossed design**:
    * DHARMa's default simulation redraws the task effects that all runs share, so the simulated run totals are too spread. The observed residuals pile up near 0.5 (94 of 174 runs fall in 0.4–0.6).
    * Simulating conditional on the fitted effects is circular, since those effects were fit to the same runs, and the residuals come out strongly under-dispersed.
  * The pre-PF-2 report read the run-level p = 0.024 as mild misfit, which was not justified (AUDIT.md H1). Evidence on run-level dependence comes from the random-term LRTs below.
* **Variance components** (latent scale; π²/3 residual):
  * A term is tested by dropping it **together with every interaction that contains its factors** (heredity), e.g. `model` with `model:benchmark` and `model:scaffold`.
  * Single-variance tests use the boundary-corrected p (halved). Block tests use the plain χ² p, which is conservative.

  | Term | SD | Share | Dropped in the LRT | χ² (df) | p |
  |---|---|---|---|---|---|
  | task | 2.16 | 53.9 % | task | 5,821 (1) | < 1e-300 |
  | model × scaffold | 0.44 | 2.2 % | itself | 13.7 (1) | 1e-4 |
  | run | 0.43 | 2.1 % | itself | 86.3 (1) | 8e-21 |
  | model × benchmark | 0.40 | 1.9 % | itself | 9.7 (1) | 9e-4 |
  | scaffold × benchmark | 0.39 | 1.8 % | itself | 3.0 (1) | 0.04 |
  | model | ≈ 0 (4e-5) | 0 % | model + model × benchmark + model × scaffold | 23.1 (3) | 4e-5 |
  | scaffold | ≈ 0 (3e-5) | 0 % | scaffold + scaffold × benchmark + model × scaffold | 33.2 (3) | 3e-7 |

  * Task difficulty dominates.
  * Model-specific and scaffold-specific variation exists as blocks (p = 4e-5 and 3e-7), but none of it is a constant model or scaffold offset beyond the covariates. It is all benchmark- or pairing-specific.
  * `results/part1/lrt_random_terms.csv`.
* **Drop-one likelihood-ratio tests** for the fixed effects (TMS-style). A main effect is tested together with the interactions that contain it. The null models keep the full hereditary random structure:

  | Term | χ² | df | p | ΔAIC when dropped |
  |---|---|---|---|---|
  | benchmark | 40.4 | 7 | 1e-6 | +26.4 |
  | provider | 17.4 | 3 | 6e-4 | +11.4 |
  | release date (+ domain slopes) | 14.0 | 4 | 0.007 | +6.0 |
  | release × domain | 11.5 | 3 | 0.009 | +5.5 |
  | generalist scaffold | 5.5 | 1 | 0.019 | +3.5 |
  | effort | 5.2 | 3 | 0.16 | −0.8 |
  | reasoning model | 0.1 | 1 | 0.72 | −1.9 |

  * Wald tests from the same fit (`results/part1/fixed_effects.csv`): generalist p = 6e-4, web slope p = 0.005, customer-service slope p = 0.09, science slope p = 0.05.
  * The generalist LRT is weaker than its Wald test because the flag marks a single scaffold. When the flag is dropped, that scaffold's own `(1|scaffold)` intercept can take up the difference. The LRT is the more appropriate test.
  * With only 15 models, the χ² reference distributions for model-level terms (provider, release) are optimistic, so treat p-values near 0.01–0.05 as modest evidence.
  * The interpretation is in `summary.md`.

## 4. Part 2: holdout

**Procedure.** A cell is a model × scaffold × benchmark × effort combination; replicate runs of a cell are dropped together.
* For each holdout fraction (10 / 25 / 50 % of the 172 cells) there are 20 random repetitions with seeds 1–60.
* The fixed formula is refit on the remaining cells, and the held-out tasks are predicted from the training random effects. Levels never seen in training get 0; this always includes the held-out run's own `(1|run)` effect.
* **Baselines on the same held-out cells:**
  - the full-data model, which is in-sample and so a floor;
  - the training mean accuracy of the same benchmark;
  - an additive logit model (benchmark + model) fit to training cell accuracies.

**Averages over the 20 repetitions (primary design `c028`; ± is the SD across repetitions)**

| Held out | Refit run MAE (pp) | Full-model run MAE | Benchmark-mean MAE | Additive MAE | Refit task Brier | Refit 0/1 error | Refit AUC |
|---|---|---|---|---|---|---|---|
| 10 % (17 cells) | **7.10** ± 1.97 | 1.48 | 10.81 | 9.62 | 0.141 | 20.8 % | 0.857 |
| 25 % (43 cells) | **7.07** ± 1.05 | 1.26 | 10.35 | 8.93 | 0.140 | 20.5 % | 0.857 |
| 50 % (86 cells) | **8.36** ± 1.08 | 1.30 | 10.74 | 9.66 | 0.150 | 22.0 % | 0.838 |

* The **per-holdout-set** error rates the prompt asked for (each refit next to the full-data baseline) are in
  `results/tables/holdout_per_set_main.md` (60 rows) and `results/part2/main/holdout_metrics.csv`.
  Per-run predictions are in `results/part2/main/holdout_per_run.csv`.
* Earlier designs gave nearly identical results, with nearly identical Brier and AUC: the pre-registered `c027` 7.52 / 7.20 / 8.22 pp and the retired PF-1 design `r032` 7.28 / 7.11 / 8.03 pp (commit `e4812fe`), and PF-2's `c028_r1` 7.14 / 7.06 / 8.31 pp. Changing the random structure barely changes interpolation accuracy.
* All refits are singular, as expected: the hereditary `(1|model)` stays at zero (PF-3).
* **Reading the results:**
  - Dropping half the combinations costs only about 1 pp of run-level accuracy error compared with dropping 10 %.
  - The refit is consistently better than both naive baselines, by 1.3–3.7 pp on run accuracy and on every task-level metric.
  - The gap to the in-sample fit (~6–7 pp) is the cost of not running a combination at all. Part of it is the run's own effect (SD 0.43 logits), which cannot be known without running it.
* **Out-of-time test** (fit on paper data, predict the 48 later runs; `results/post_paper/`):

  | Case | Runs | Run MAE (pp) | Task AUC |
  |---|---|---|---|
  | Known model, new scaffold | 14 | 7.0 | 0.68 |
  | New model, known scaffold | 30 | 10.7 | 0.81 |
  | Known model, known scaffold, new cell | 2 | 12.1 | 0.88 |
  | New model and new scaffold | 2 | 35.1 | 0.88 |

  New models get ability only from their covariates (provider, reasoning, release date). Extrapolating release date past the training range (Claude 4.5 series, Gemini 3) is the main error source.

## 4b. Putting the pp errors in context
Figures are generated by `scripts/make_figures.py` and saved under `results/figures/`. Numbers are in `results/context_stats.md`.

**How scores are distributed.** The 174 modelled paper runs have accuracies from 0 % to 70 %: mean 26.9 %, median 26.9 %, IQR 11–38 %, SD 17.1 pp.
* Benchmarks differ greatly in level and in spread: SciCode median 5 % (SD 3 pp) through USACO median 39 % (SD 14 pp).
* Within a benchmark, runs typically sit **10.2 pp** from their benchmark's mean. That is the error of the trivial guess "this run will score the benchmark average".

![Run accuracy by benchmark](results/figures/run_accuracy_by_benchmark.png)

**Comparing error levels.** Each benchmark gets three numbers:
* in-sample fit (1.3 pp overall; a loose floor, because each run has its own fitted effect);
* held-out refit (7.8 pp overall, pooled over all holdouts);
* the naive benchmark-mean guess (10.2 pp).

The refit removes about a quarter of the naive error overall, but the gain is uneven:

| Benchmark | Naive | Held-out refit | Ratio |
|---|---|---|---|
| SWE-bench Verified Mini | 18.0 | 9.8 | 0.54 |
| CORE-Bench Hard | 10.4 | 6.6 | 0.64 |
| ScienceAgentBench | 7.3 | 5.3 | 0.73 |
| SciCode | 2.5 | 1.9 | 0.78 |
| TAU-bench Airline | 12.8 | 10.3 | 0.80 |
| GAIA | 13.2 | 12.4 | 0.94 |
| USACO | 11.0 | 12.1 | 1.10 |
| Online Mind2Web | 5.1 | 6.7 | 1.31 |

* **Where it helps:** benchmarks where runs differ a lot by model or scaffold (SWE-bench, CORE-Bench, ScienceAgentBench, SciCode, and now TAU-bench, which was at 0.97 under `c027`).
* **Where it does not beat a benchmark-average guess:**
  - GAIA and USACO, whose runs differ in ways the covariates don't capture;
  - Online Mind2Web, where every run is close to the mean anyway (SD 6 pp).
* The naive number is computed in-sample, so it is slightly optimistic for the naive guess.

![Error in context](results/figures/error_in_context.png)

**Size of individual errors.** Across all 2,958 held-out run predictions, 45 % fall within ±5 pp, 60 % within ±7.5 pp and 71 % within ±10 pp. Errors grow modestly with the fraction held out.
For reference, HAL's own paired repeat runs differ by up to about 4.5 pp (e.g. CORE-Agent with DeepSeek-R1: 8.9 % vs 4.4 %), so part of the error is irreducible run-to-run noise.

![Predicted vs observed](results/figures/holdout_pred_vs_obs.png)

**Why task-level modelling helps here.** Task solve rates are highly skewed.
* Share of tasks no paper run solved: 83 % on SciCode, 36 % on ScienceAgentBench, 22 % on CORE-Bench, SWE-bench and USACO.
* Tasks solved by every run: none on most benchmarks (at most 5 %, on USACO).
* So the task random effect (SD 2.2 logits) captures structure that benchmark-level averages cannot.

![Task solve rates](results/figures/task_solve_rates.png)

## 4c. Part 2b: task-level holdout (added on request; design in DESIGN.md)
**Setup.**
* The holdout unit is now a single task score: one task × one run, i.e. one model × scaffold × benchmark × effort combination on one task. Section 4 held out whole combinations instead.
* 10 / 25 / 50 % of the 21,333 rows are held out at random (20 repetitions each, seeds 1001–1060), and the selected formula `c028` is refit on the rest.
* Every run and task keeps most of its observations, so this tests *filling in* missing task scores of partly observed runs, not predicting unseen agents.
* Every refit keeps the zero hereditary `(1|model)`, so all are singular by design (PF-3). Results match PF-2's `c028_r1` to within 0.01 pp.
* The held-out row's own run effect is estimated from that run's training rows, which is where the run term helps most.

**Results** (`c028`; `results/part2_task/main/`):

| Held out | Held-out tasks per run | Subset MAE: GLMER model refit | Subset MAE: run's own accuracy | Subset MAE: additive run+task logit | Noise floor | Full-run MAE: observed + GLMER-model-filled | Full-run MAE: subsample only | Cell holdout (§4) | Task Brier / AUC |
|---|---|---|---|---|---|---|---|---|---|
| 10 % | 12 | **9.7** | 12.1 | 10.2 | 9.2 | **0.91** | 1.13 | 7.1 | 0.130 / 0.876 |
| 25 % | 31 | **6.4** | 7.8 | 7.0 | 5.7 | **1.57** | 1.91 | 7.1 | 0.130 / 0.876 |
| 50 % | 61 | **5.3** | 6.7 | 6.1 | 4.0 | **2.65** | 3.32 | 8.3 | 0.135 / 0.866 |

All values are in pp unless labelled otherwise.
* **Subset MAE** is |mean predicted p − observed accuracy| over a run's held-out tasks.
* **Noise floor** is the error a perfect p would still incur on so few tasks: E|mean p − mean y| with y ~ Bernoulli(p_full), using 200 draws.
* **Full-run MAE** is error in the run's accuracy over all its tasks. "Subsample only" means the run's accuracy on its observed tasks.
* Other baselines: the benchmark mean gives 15.5 / 11.9 / 10.8 pp; the task's solve rate gives 14.2 / 11.8 / 11.1 pp; the in-sample full model gives 8.5 / 4.9 / 3.0 pp.
* The pre-registered `c027` gave 10.2 / 7.0 / 5.9 pp subset MAE and 0.96 / 1.72 / 2.94 pp full-run MAE. The run effect (PF-2) is what improved this setting.

![Task-level holdout](results/figures/task_holdout_error.png)

**Interpretation.**
1. **Most of the held-out-subset error is sampling noise.** With 12 held-out tasks per run, even the true probabilities would miss the observed subset accuracy by about 9.2 pp. Removing the floor in quadrature (a rough approximation) leaves a systematic error of about **3–3.5 pp at every fraction** (3.1 / 3.0 / 3.5). So losing up to half the rows barely degrades the model.
2. **Filling in a run is far easier than predicting it outright.**
   * A run whose remaining tasks are observed and the rest filled in by the GLMER model has full-benchmark accuracy within 0.9 / 1.6 / 2.7 pp.
   * Predicting a whole run, as in the cell holdout, gives 7.1–8.4 pp.
   * So the run's own observed tasks carry most of the information about that run.
3. **The GLMER model's advantage over subsampling is real but moderate.**
   * Simply running a random subset of tasks and reporting that accuracy gives 1.1 / 1.9 / 3.3 pp. The GLMER model saves 0.2–0.7 pp, about 20 %.
   * A covariate-free additive logit (run accuracy + task solve rate) gives 0.96 / 1.72 / 3.06 pp, and 10.2 / 7.0 / 6.1 pp on the held-out subset.
     * The GLMER model now beats it at every fraction, on subset MAE, full-run MAE, Brier (0.130–0.135 vs 0.132–0.140) and log-loss.
     * Under the pre-registered `c027`, which had no run effect, the two were tied. The gain comes from partially pooled run effects combined with the rest of the structure.
4. **Task-level discrimination is the same as in the cell holdout** (AUC 0.87–0.88 vs 0.84–0.86; Brier 0.13 vs 0.14–0.15). Task difficulty dominates individual outcomes, and in both settings the task is seen in training.
5. **The gain varies by benchmark** (25 % holdout, subset MAE; `per_benchmark.md`).
   * The GLMER model now beats subsampling on every benchmark. The gain is largest on CORE-Bench (8.3 vs 10.9 pp), SWE-bench (8.4 vs 10.4), Online Mind2Web (4.1 vs 5.2), USACO (4.0 vs 5.0) and SciCode (3.0 vs 3.9).
   * It is only level on **TAU-bench** (11.0 vs 11.1). Under `c027` it was worse on TAU-bench (13.5 vs 11.1) and USACO (5.3 vs 5.0).
   * TAU-bench remains the hardest benchmark to fill in, and its broken tasks (E3) add noise.

## 4d. Part 2c: cell-holdout error vs holdout fraction (added on request; design in DESIGN.md)
**Setup.** This is Section 4's cell holdout, extended to 11 fractions: 1 / 5 / 10 / 20 / 25 / 40 / 50 / 60 / 75 / 80 / 90 % of the 172 cells. The 1 % fraction was added later on request (2026-12-12; DESIGN.md).
* The formula (`c028`), cell definition, prediction rule and metrics are unchanged.
* **Repetitions** scale with 1 / fraction, so that every mean has an SE of about 0.25 pp:
  * 240 at 1 % (2 cells per split; added later), 120 at 5 %, 60 at 10 %, 30 at 20 and 25 %, 20 from 40 % up.
  * The pre-registered top-up rule (SE > 0.35 pp doubles the repetitions once) fired at 60, 80 and 90 %, so each of those has 40.
  * At 1 % the SE is 0.26 pp, so the top-up rule did not fire.
  * 660 refits in all. The 60 Part 2 splits (seeds 1–60) are re-drawn and reproduce Section 4 exactly; the rest use seeds 3001–3600 (3361–3600 for 1 %). Adding 1 % left every other split unchanged.
* **Two rules that matter only at high fractions** (DESIGN.md Part 2c):
  * A held-out set is redrawn until the training cells cover every level of benchmark, provider, effort, reasoning and generalist. This took 0.1 / 0.2 / 4.1 redraws on average at 75 / 80 / 90 %, and none below that.
  * A refit that errors falls back to bobyqa, then to `nAGQ = 0`. Only 14 of the 40 splits at 90 % needed this; all of them succeeded with bobyqa, and none failed outright.
* **Two baselines were added to Part 2's.**
  * The grand mean of training cell accuracies.
  * The mean of training cells with the same model on the same benchmark (other scaffolds or efforts). When there is none, it falls back to the additive model: for 11–15 % of held-out cells at 1–5 %, rising to 84 % at 90 %.
* **Run-to-run noise floor.** Only 2 of the 172 cells were run twice. Their two runs differ by 4.4 pp (DeepSeek-R1 on CORE-Bench) and 1.5 pp (Claude Opus 4.1 on SciCode). Two pairs are too few for a reference line, so the plotted floor is model-based:
  * It is the MAE of an oracle that knows every full-data parameter except the run's own `(1|run)` draw (SD 0.43 logits), with Bernoulli task outcomes.
  * The floor is **4.9 pp**. Of this, **2.8 pp** is task-level coin flips alone, with the run effect known.
  * By benchmark it ranges from 1.7 pp (SciCode) to 6.9 pp (TAU-bench).
  * It ignores parameter uncertainty, so it is a floor for this model class rather than a hard bound.

**Results** (run-accuracy MAE in pp, mean over splits [95 % CI of the mean]; `results/tables/holdout_curve.md`, `results/part2_curve/`):

| Held out | Splits | GLMER model refit | Additive (benchmark + model) | Benchmark mean | Same model × benchmark | Grand mean | Full-data, in-sample |
|---|---|---|---|---|---|---|---|
| 1 % (2 cells) | 240 | **6.62** [6.11, 7.13] | 9.84 | 10.83 | 10.49 | 14.82 | 1.26 |
| 5 % (9) | 120 | **6.55** [6.21, 6.88] | 9.32 | 10.36 | 9.65 | 14.19 | 1.28 |
| 10 % (17) | 60 | **6.67** [6.25, 7.08] | 9.21 | 10.53 | 9.81 | 13.96 | 1.34 |
| 20 % (34) | 30 | **6.92** [6.65, 7.18] | 9.08 | 10.37 | 9.79 | 14.11 | 1.21 |
| 25 % (43) | 30 | **7.23** [6.78, 7.67] | 9.28 | 10.60 | 9.76 | 13.68 | 1.28 |
| 40 % (69) | 20 | **7.61** [7.27, 7.95] | 9.86 | 10.83 | 9.90 | 14.04 | 1.31 |
| 50 % (86) | 20 | **8.36** [7.86, 8.87] | 9.66 | 10.74 | 9.92 | 13.83 | 1.30 |
| 60 % (103) | 40 | **9.39** [8.91, 9.87] | 10.54 | 10.95 | 10.68 | 14.17 | 1.28 |
| 75 % (129) | 20 | 11.81 [11.10, 12.52] | 11.64 | **11.13** | 11.87 | 14.32 | 1.28 |
| 80 % (138) | 40 | 13.90 [12.85, 14.95] | 12.88 | **11.43** | 12.83 | 14.37 | 1.28 |
| 90 % (155) | 40 | 30.18 [26.92, 33.45] | 15.78 | **12.63** | 15.77 | 14.41 | 1.28 |

The 10 / 25 / 50 % rows contain Section 4's 20 splits each, plus 40 / 10 / 0 new ones. That is why 10 % reads 6.67 here against 7.10 in Section 4, and 25 % reads 7.23 against 7.07. Both differences are within Section 4's CIs, and 50 % is identical.

![Cell-holdout error vs holdout fraction](results/figures/holdout_curve_mae.png)

**Interpretation.**
1. **The GLMER model degrades smoothly up to about 60 % held out**, from 6.6 pp at 1–5 % to 9.4 pp at 60 %. Going from 5 % to 1 % does not help: 6.62 [6.11, 7.13] against 6.55 [6.21, 6.88]. With 2 cells per split the per-split MAE is noisy (SD 4.0 pp, against 1.9 at 5 %), but the mean is flat. The refit beats the additive baseline by 3.2 pp on average at 1 %, and in 75 % of splits. It beats every baseline up to 60 %, with non-overlapping CIs (at 60 %: 9.4 [8.9, 9.9] vs 10.5 [10.1, 11.0] for the best baseline).
2. **At low fractions it is within about 1.7 pp of the run-to-run noise floor** (6.6 vs 4.9 pp). Removing the floor in quadrature (a rough approximation, as in §4c) leaves about 4.3 pp of systematic error at 5 %, rising to about 6.8 pp at 50 %. More training cells help, but most of the remaining error at 5 % is the run's own unpredictable effect plus task coin flips.
3. **The GLMER model's advantage disappears at 70–75 % and reverses beyond.**
   * At 75 % it is level with the naive baselines.
   * At 80 % it is worse than the benchmark mean (13.9 vs 11.4 pp).
   * At 90 % it fails badly (30.2 pp; it beats the benchmark mean in 1 of 40 splits).
   * The fixed part has 20 coefficients, and at 90 % only 17 training cells remain. The model-level slopes (provider, release date and its domain interaction, effort) are then barely identified and extrapolate wildly.
   * The fits that needed the bobyqa fallback are the worst (median 35 pp, against 25 pp for the default fits).
   * Below about 40 cells the selected formula is too rich; a smaller formula would be needed in that regime. This regime is far from Part 2's design question, and no smaller formula was fitted.
4. **The baselines barely depend on the fraction until 60 %**, because they estimate only a handful of means. Only the benchmark mean stays robust at 90 % (12.6 pp).
   * "Same model, same benchmark" is no better than the additive model at any fraction. Other scaffolds or efforts of the same model on the same benchmark carry little beyond the model's average.
   * The grand mean (about 14 pp) shows how much the benchmark alone explains.
5. **The full-data model (1.3 pp) sits below even the binomial-only floor**, because it is evaluated in-sample: it has seen the held-out runs, including their own run effects. It is a loose lower reference, not an achievable target.
6. **Caveats.**
   * At ≥ 75 % the splits are conditioned on full level coverage, so they are slightly easier than unconditioned random splits.
   * At 80 and 90 % the SE stays above the 0.35 pp target even after the one top-up (0.52 and 1.61 pp). The rule allowed only one doubling.

## 5. Extensions

### E1. Agent Psychometrics task features (SWE-bench Verified Mini)
* **Why it applies.** SWE-bench has the largest in-sample run error (2.5 pp) and the largest gain from modelling (§4b). An unseen task can only be predicted from its features.
* **Features.** All inherited from the Agent Psychometrics release (`data/external/agent_psychometrics/`); nothing was annotated by hand:
  - PC1 of their 15 LLM-judged features (48 % of variance). Loadings are highest on debugging complexity, atypicality, logical reasoning and solution complexity.
  - Their published 1PL difficulty `b`, fit on 134 SWE-bench leaderboard agents.
* **Evaluation.** 5-fold cross-validation over held-out tasks (`results/ext1_ap_features/`):

  | Model | Held-out-task Brier | Log-loss | 0/1 error | AUC | Run MAE (pp) |
  |---|---|---|---|---|---|
  | Selected model | 0.189 | 0.561 | 31.4 % | 0.733 | 8.00 |
  | + AP feature PC1 | 0.136 | 0.429 | 19.3 % | 0.866 | 4.45 |
  | + AP difficulty `b` | **0.110** | **0.355** | **15.3 %** | **0.909** | **4.45** |

* **In-sample.** PC1 coefficient −2.19 (SE 0.36), ΔAIC −34; `b` coefficient −2.89 (SE 0.46), ΔAIC −49. The overall task random-effect SD falls from 2.16 to 2.11 (PC1) and 2.09 (`b`).
* **Conclusion.** Inherited task features substantially improve prediction for *new tasks*, matching the Agent Psychometrics finding (their AUC 0.84 vs 0.72).
* **What this does not show.** The features entered only as task-level *main effects*. For tasks already seen in training, a main effect mostly duplicates the task random intercept. `(1|task)` is also additive: every run ranks tasks the same way. Task features crossed with agent terms could capture run × task structure that `(1|task)` cannot. E1b tests this.

### E1b. Task-feature × agent interactions (SWE-bench Verified Mini)
Added on request after E1 was reported, and pre-registered in DESIGN.md ("E1b") before any fit. Script: `R/11_ap_interactions.R`; outputs: `results/ext1b_interactions/`.
* **Features (inherited, following Agent Psychometrics).**
  * AP's fixed default 15 LLM-judge features, z-scored over all 500 SWE-bench Verified tasks.
  * Two **task-type scores**: PC1 and PC2 of the 15 features (PCA on the 500 tasks).
    * PC1 (42 % of variance) is a general difficulty axis: atypicality, debugging complexity, logical reasoning, domain knowledge and verification difficulty.
    * PC2 (9 %) contrasts codebase scope, test edge-case coverage, solution complexity and fix localization against implementation-language complexity and codebase scale.
  * **AP's own difficulty score** `dhat`, from their two-stage recipe: ridge regression of their frozen 1PL `b` on the 15 features.
    * It is fit on the 450 Verified tasks *not* in Mini (λ = 100 by 5-fold CV; CV R² 0.38) and predicted for the 50 Mini tasks (r = 0.69 with their `b`).
* **Models.** Each is the selected model (now `c028`, PF-3) plus extra terms. A = all agent-side fixed effects (provider, reasoning, release, effort, generalist).

  | id | added terms | what it lets vary |
  |---|---|---|
  | M0 | none | nothing (baseline) |
  | M1 | PC1 + PC2 main effects | task difficulty only (E1-style) |
  | M2 | M1 + (PC1 + PC2) × A | how provider, reasoning, release, effort and scaffold type shift performance on each task type (18 fixed terms) |
  | M3 | M1 + `(0 + PC1 + PC2 \| model)` | a shrunken model-specific slope on each task type |
  | M4 | M2 + M3 (primary, "keep it maximal") | both |
  | D1 / D4 | `dhat`, and `dhat` × A + `(0 + dhat \| model)` | 1-D analogs: model-specific sensitivity to difficulty |

  * **Reductions.** The full M4 is singular because its model slopes collapse to 0 once the fixed interactions are present. E1b's pre-registered PF-1 reduction drops the zero slopes, giving M4r, which is identical to M2. As in the original E1b run, M4r is the primary in the holdouts.
  * D4 is singular too, but its zero `(1|scaffold)` intercept blocks the script's reduction, so D4 is used unreduced (DESIGN.md PF-3 outcome).
* **In-sample (full data, base `c028`).**
  * Task features as main effects are strongly supported: M1 vs M0 χ²(2) = 35.2, p = 2e-8; D1 vs M0 χ²(1) = 30.9.
  * **The interaction blocks are no longer supported:**
    * M2 vs M1: χ²(18) = 21.9, p = 0.24;
    * M3 vs M1: χ²(3) = 6.3, p = 0.10;
    * D4 vs D1: χ²(10) = 15.4, p = 0.12.
  * On the pre-registered `c027` base these were p = 0.009, 0.009 and 0.03. That base had no run or model × benchmark effects, so model-specific SWE strength had nowhere to go except the feature interactions.
  * AIC: M3 −31.5 vs M0, M1 −31.2, D1 −28.9, M2/M4r −17.1. SWE in-sample run MAE: 2.50 pp (M0), 2.46 (M3), 2.38 (M2/M4r).
  * The largest fixed interaction is still provider × PC1: Anthropic models lose more from task difficulty than OpenAI models, −0.93 logits per SD of PC1 (SE 0.47, p = 0.051), on top of the −2.34 main effect. Before PF-2 this was −1.39 (SE 0.42).
  * The M3 slopes have SD 0.20 on PC1 and 0.22 on PC2, with correlation −1.00. That is effectively a single model-specific difficulty-sensitivity axis.
    * o4-mini is flattest across difficulty (+0.29 on PC1).
    * Claude Opus 4.1, DeepSeek V3 and Claude 3.7 Sonnet are steepest (−0.10 to −0.15).
  * No PC2 interaction is distinguishable from 0.
* **Holdouts.** Every model was refit on the same training sets as Part 2 (cell holdout, seeds 1–60) and Part 2b (task holdout, seeds 1001–1060), 840 refits in all.
  * Metrics are on held-out SWE rows.
  * 90 % intervals for each held-out run's accuracy come from simulation (fixed effects from their sampling distribution, random effects from their conditional distribution or from N(0, Σ) for unseen levels, then Bernoulli outcomes).
  * The M0 rows reproduce Part 2 (all-benchmark run MAE 7.10 / 7.07 / 8.36).
  * Values below are for 10 / 25 / 50 % held out.

  | Holdout, metric (SWE) | M0 | M3 (model slopes) | M4r primary (fixed interactions) |
  |---|---|---|---|
  | Cell: task log-loss | 0.332 / 0.372 / 0.373 | 0.331 / 0.369 / 0.369 | 0.351 / 0.402 / 0.497 |
  | Cell: run MAE (pp) | 9.49 / 9.21 / 9.89 | **9.30 / 9.00 / 9.47** | 9.80 / 9.17 / 9.87 |
  | Cell: 90 % PI width (pp); coverage | 36.1 / 36.6 / 36.6; 0.66 / 0.84 / 0.80 | 34.2 / 35.0 / 34.8; 0.71 / 0.84 / 0.78 | 34.5 / 34.4 / 33.8; 0.66 / 0.84 / 0.77 |
  | Task: log-loss | 0.332 / 0.326 / 0.340 | 0.330 / 0.326 / 0.336 | 0.336 / 0.338 / 0.355 |
  | Task: held-out-subset run MAE (pp) | 12.93 / 8.40 / 7.04 | 12.89 / 8.46 / 7.02 | 12.95 / 8.50 / 7.24 |
  | Task: completed-run MAE (pp) | 1.17 / 2.06 / 3.51 | 1.17 / 2.08 / 3.50 | 1.18 / 2.09 / 3.60 |
  | Task: 90 % PI width (pp); coverage | 55.1 / 41.9 / 39.0; 0.99 / 0.99 / 0.98 | 53.1 / 40.6 / 36.6; 0.99 / 0.99 / 0.97 | 53.1 / 40.2 / 36.2; 0.99 / 0.99 / 0.96 |

  Paired differences vs M0, pooled over fractions, with seed-bootstrap 95 % CIs (`*_paired_vs_M0.csv`). These CIs reflect variation across random splits of this dataset, not sampling uncertainty about new tasks or models (AUDIT.md M6).
  * **M4r (primary).**
    * SWE log-loss is *worse*: +0.058 [+0.022, +0.121] in the cell holdout and +0.010 [+0.007, +0.014] in the task holdout. AUC is also lower.
    * Run MAE is not better: cell +0.08 pp [−0.20, +0.36], task +0.11 [−0.02, +0.24]. Completed-run MAE is slightly worse, +0.04 [+0.00, +0.09].
    * Intervals are about 2.2 pp narrower, with slightly lower coverage (−0.01).
    * The 18 fixed interaction terms are estimated from 10 models on SWE-bench and overfit.
  * **M3 (model slopes only).**
    * In the cell holdout it helps modestly: log-loss −0.0027 [−0.0045, −0.0008], run MAE −0.27 pp [−0.40, −0.17], about 3 %. PI width is −1.8 pp with unchanged coverage.
    * In the task holdout it no longer improves run accuracy: subset MAE +0.00 [−0.08, +0.08], completed-run +0.00 [−0.02, +0.03]. Log-loss improves very slightly (−0.002), and PI width narrows by 1.9 pp with coverage 0.006 lower.
    * Under the pre-registered `c027` base, M3 had improved every task-holdout metric. With a run effect in the base model, a partly observed run's own data already captures what the slopes added.
  * **M1 (main effects only)** does about as well as M3 in the cell holdout: log-loss −0.0016 [−0.0033, +0.0003], run MAE −0.16 pp [−0.28, −0.07].
  * **D4** behaves like M4r: intervals narrow, log-loss gets worse (cell +0.040).
  * The intervals under-cover in the cell holdout for *every* model, M0 included (0.66–0.85 against a nominal 0.90). The simulation ignores uncertainty in the variance components, and new model × scaffold combinations differ more than Σ̂ implies.
* **Verdict on the pre-registered gate: not met.**
  * The primary (M4r) raises held-out SWE log-loss in both holdouts.
  * Therefore the extension stops at SWE-bench, as pre-registered: the other benchmarks were **not** annotated, and Parts 1–2 are unchanged.
  * **What remains of the earlier positive finding is small.** Task features carry information about held-out combinations mainly as **main effects** plus, at most, a single shrunken model-specific sensitivity to difficulty (M3).
    * M3 gives about a 3 % gain in held-out-cell run MAE and none in the task holdout.
    * In-sample, the interaction blocks are not statistically supported once the run and model × benchmark effects are modelled (p = 0.10–0.24).

### E2. Runtime of successful traces (TMS-style `lmer`)
* **Outcome (DC-1, AUDIT.md M2).** `span_s` is the time from the first LLM call's start to the last LLM call's end, per task. It comes from HAL's per-call Weave logs (`scripts/extract_call_timing.py` → `data/processed/task_timing.csv.gz`).
  * HAL's own `latencies.total_time`, used before DC-1, stops at the *start* of the last call. Single-call tasks therefore read about 0 s (79 SAB Self-Debug successes were exactly 0, and 109 more were under 1 s).
  * The span measures the agent's LLM activity, including API queueing under HAL's concurrent execution. It excludes environment setup and evaluation, so it is **not** full wall time.
  * Single-call tasks remain in the data, now with their true call duration: 26 % of SAB Self-Debug successes and 18 % of SciCode Zero Shot successes. No successful trace is now under 1 s.
* **Data.** 6,805 successful traces across 168 runs. Same 64-candidate class (now with `(1|run)` as a core term) and the PF-3 selection rule (heredity, zero components kept). 61 of 64 fits are singular, and 63 are eligible; one has a convergence warning.
* **Selected model:**

  ```
  log(span) ~ provider + reasoning + release + effort + generalist + benchmark + release:domain
              + (1|task) + (1|run) + (1|model) + (1|scaffold) + (1|model:benchmark)
  ```
* **TMS transform check.** Residual skewness is 0.42 on the log scale vs 28.3 raw, so the log is clearly right.
* **Fit.** R² marginal / conditional = 0.28 / 0.82.
  * Variance shares: scaffold 45 %, residual 26 %, task 16 %, model × benchmark 7 %, run 6 %, model 0 (kept for heredity).
  * Before DC-1 the scaffold share was 63 %. Part of that came from the measurement artefact, which made single-call scaffolds look near-instant.
  * Multiplicative effects on LLM-activity time:
    * reasoning models ×1.83 (SE 0.19 on the log scale);
    * DeepSeek ×2.01 (provider serving speed);
    * high effort ×1.24, low effort ×0.61;
    * newer models are slower on coding, ×1.73 per 2 SD of release date (SE 0.19).
  * Scaffold type matters most. Median span ranges from 28 s (SciCode Zero Shot, median 3 calls) to 470 s (SeeAct, 34 calls); see `results/ext2_runtime/outcome_by_scaffold.csv`.
* **Holdout** (same cell design), log-span RMSE: refit 0.74 / 0.78 / 0.81 at 10 / 25 / 50 %, against 0.55–0.56 for the full model and 1.03–1.09 for the benchmark mean. That is roughly a 2.2× typical multiplicative error (it was 0.99–1.13 with the old outcome).
  Outputs: `results/ext2_runtime/`.

### E3. LLM-judge score corrections (TAU-bench Airline)
* **Data available.** HAL's own per-task Docent judgments were never released (`data/external/judge/README.md`).
  The only public per-task LLM-judge labels for a HAL benchmark are the TAU-bench Airline task-validity flags of Kirgis et al. (2026), from GPT-5 and Claude Sonnet 4.5 judges plus a manual review.
* **Correction.** Flagged tasks are treated as broken and removed from all TAU runs, then the selected formula is refit and Part 2 is rerun with the same seeds.
  The pre-registered primary flags tasks where *both* judges agree; sensitivity variants use either judge, or the manual review.

| Variant | TAU tasks kept | TAU accuracy | TAU benchmark coefficient | Overall holdout run MAE, 10 / 25 / 50 % | TAU-only holdout run MAE |
|---|---|---|---|---|---|
| Uncorrected | 50 | 30.7 % | −0.49 | 7.10 / 7.07 / 8.36 | 9.5 / 9.8 / 10.8 |
| Both judges (primary) | 20 | 35.4 % | −0.05 | 7.38 / 7.40 / 8.47 | 11.6 / 12.9 / 13.3 |
| Either judge | 11 | 33.8 % | −0.65 | 8.11 / 8.11 / 8.96 | 18.8 / 20.1 / 19.4 |
| Manual review | 25 | 39.1 % | −0.47 | 7.44 / 7.26 / 8.40 | 12.9 / 11.8 / 13.2 |

* **Verdict: the corrections did not improve predictive accuracy.**
  - TAU-only holdout error rose for every variant, and overall task-level Brier was unchanged (0.141 → 0.141 at 10 %).
  - Part of this is mechanical: a TAU run's accuracy then rests on 11–25 tasks instead of 50, so it is noisier. The removed tasks were also near-certain failures, which are easy to predict.
  - The correction does change the *substantive* estimate: TAU-bench looks easier (coefficient −0.49 → −0.05), and accuracy rises by 4.7 pp (judges) or 8.4 pp (manual).
  - The two judges agree with the manual review only partly: 20 tasks flagged by both, 39 by either, 25 by the manual review.
  - Outputs: `results/ext3_judge/`, `results/part2/judge_*`.

### E4. Ruan et al. PCA of the empirical HAL data, no GLMER (added on request)
* **Question.** Without any model, how low-dimensional is the HAL paper's model × benchmark accuracy matrix? This is §6.3's question, asked of the raw data. The method follows Ruan et al. (2024, *Observational Scaling Laws*).
* **Matrix.** 15 models × 8 benchmarks (the Part 1 data). Each cell is the model's accuracy on that benchmark: successes ÷ attempts, pooled over the cell's runs, scaffolds and efforts.
  * 80 of the 120 cells (66.7 %) are observed. Seven models have all 8 benchmarks; five have 1–2.
  * Missing cells are filled with Ruan's `pca_impute` (copied from `R/17`).
* **PCA.** As in Ruan: centred, unscaled. `R/22_ruan_pca_empirical.R` runs in seconds; outputs are in `results/ruan_pca/hal_empirical/`.

| Matrix (PC shares in %) | PC1 | PC1–2 | PC1–3 |
|---|---|---|---|
| Ruan et al., base LMs × 8 LM benchmarks | ≈ 80 | | ≈ 97 |
| **Pooled accuracy, Ruan-imputed (primary)** | **69.4** | 86.4 | **94.2** |
| Leave one model out (range over the 15) | 65.6–75.9 | | 93.5–95.9 |
| Best run per cell (leaderboard-style), Ruan-imputed | 73.6 | 86.2 | 94.0 |
| Standardised columns (correlation PCA) | 69.4 | 83.1 | 90.2 |
| Complete-case models only (7 × 8, no imputation) | 54.5 | 84.5 | 93.5 |
| Column-permutation null, Ruan-imputed (median [95 %], 500 draws) | 66.6 [42.1–87.8] | 81.7 | 91.1 [81.6–96.4] |
| Column-permutation null, complete-case (7 × 8) | 45.4 [35.1–62.0] | 74.0 | 89.2 [82.3–95.0] |
| *For comparison:* GLMER `c028` posterior draws, same 15 × 8 (§6.3) | 73.0 | | 91.8 |
| *For comparison:* method 07's external non-agentic benchmarks, 15 models × 7 | 75.2 | 89.7 | 97.4 |

![Principal-component shares, empirical HAL matrix](results/ruan_pca/figures/pc_shares_hal_empirical.png)

* **The raw HAL matrix gives 94 % at 3 PCs (PC1 69 %).** That is a little below Ruan's 97 / 80. The primary value matches the empirical row of §6.3.
* **This matrix cannot tell low dimensionality from its own construction.** The permutation null (our addition; Ruan did not use one, see E4b) is almost as concentrated: 91 % at 3 PCs, with PC1 67 %.
  * The observed value sits inside the null's 95 % range at every PC.
  * Two features of the matrix produce this, not agent ability:
    * Imputation: a third of the cells are filled from the first principal component, so even a permuted matrix becomes nearly rank 1.
    * Size: with 8 columns, 3 PCs already cover 3/8 of the dimensions.
  * On the complete 7 × 8 block, which has no imputation, the model is clearly above the null at PC1 (54.5 vs 45.4 [35–62]). It is not above the null at 3 PCs (93.5 vs 89.2 [82–95]).
* **Model-based comparisons.**
  * The GLMER-simulated matrix of §6.3 has a much lower null (75 % at 3 PCs), because its cells are complete rather than imputed.
  * PC1 of the external non-agentic benchmarks (method 07) reproduces Ruan's numbers on these same models.
  * So the HAL agent data, read raw, gives a similar headline share. It is too small and too incomplete to show that the share reflects structure in the data.
* **Loadings.** PC1 has the same sign on every benchmark, weighted by each column's spread: SWE-bench Verified Mini 0.55, TAU 0.49, CORE 0.41; SciCode, near the floor, 0.09.
  PC2 contrasts GAIA and USACO (−0.57, −0.61) with TAU, SWE-bench and CORE-Bench (+0.24 to +0.38).

**Harness and effort splits, side by side (cumulative).** `R/27_ruan_pca_empirical_splits.R` repeats the pooled analysis on four sub-matrices:
generalist vs benchmark-specific harness, each at the default effort tier and at the highest tier run in each cell.
The default tier is "default" if it was run, else "none" (thinking off), else the lowest tier run.
Benchmarks observed for fewer than 2 models are dropped from a split.
The figure's left panel puts the pooled matrix beside the GLMER plug-in matrix from `predict()` (§6.3; default effort, median scaffold) and method 07's external benchmarks, labelled "Ruan et al. non-agentic baseline". No null is shown.
Values are in `results/ruan_pca/pc_cumulative_combined.csv`.

| Matrix | Size | PC1 | PC1–2 | PC1–3 |
|---|---|---|---|---|
| HAL empirical, pooled | 15 × 8 | 69.4 | 86.4 | 94.2 |
| HAL empirical, generalist, default effort | 12 × 5 | 78.0 | 93.1 | 96.0 |
| HAL empirical, generalist, highest effort | 12 × 5 | 82.7 | 94.6 | 98.9 |
| HAL empirical, benchmark-specific, default effort | 15 × 7 | 74.2 | 88.7 | 96.1 |
| HAL empirical, benchmark-specific, highest effort | 15 × 7 | 79.1 | 92.4 | 96.5 |
| HAL GLMER `c028` (fit on HAL data only), `predict()` plug-in matrix | 15 × 8 | 85.1 | 94.0 | 97.3 |
| Expanded GLMER `c023` (fit on all sources), `predict()` plug-in matrix (§7.3) | 62 × 17 | 95.5 | 98.7 | 99.7 |
| Ruan et al. non-agentic baseline (method 07) | 15 × 7 | 75.2 | 89.7 | 97.4 |

![Cumulative PC shares. Left: HAL data pooled and GLMER predict() matrices, with the baseline. Right: the harness x effort splits only](results/ruan_pca/figures/pc_cumulative.png)

* Every split is more concentrated than the pooled matrix, and highest effort is more concentrated than default effort in both harness types.
* The splits are not like-for-like with the pooled matrix. The generalist splits have only 5 columns, so 3 PCs cover 3/5 of the dimensions.
  Pooling over harnesses and efforts also mixes configurations within a cell, which spreads variance across PCs.
* At PC1–3, all the HAL matrices fall within about 3 points of the non-agentic baseline.
* The expanded-data `predict()` matrix is the most concentrated (PC1 95.5), then the HAL-only one (85.1). Both are noiseless and complete. The expanded one also covers far more models (62) and benchmarks (17), so it is not a like-for-like comparison.
* The HAL-only `predict()` matrix has the highest PC1 among the 15-model matrices (85.1). It is noiseless, complete and fixed at one effort and scaffold, so it is more concentrated than any empirical matrix.

### E4b. Do the HAL matrix's PCs predict held-out results? (Ruan-style validation with the expanded data; added on request)
Ruan et al. put their PC shares in context by showing that the PCs predict held-out results. They did not use a null baseline; the permutation null in E4 is our own addition.
`R/23_ruan_pca_heldout.R` (seconds) applies that validation to the E4 PCs, with held-out results taken from the expanded dataset (§7). Outputs: `results/ruan_pca/hal_empirical/heldout_*.csv`.
The expanded data supports only two small tests:
* **Test 1, a new benchmark for the same models.** SWE-bench Verified is the only benchmark outside the HAL 8 with ≥ 5 of the 15 models (7 of them). Terminal-Bench 2.0 has 3, OSWorld-Verified and CORE v1.1 have 1 each.
  * Target: the model's accuracy pooled over its expanded runs. Its runs come from source C (vendor submissions) or I (replication harnesses).
  * Fit: Ruan's sigmoid on PC1 (method 07's rule for 5–9 cells), evaluated two ways: leave one model out, and Ruan's backtest (train on the 4 older models, predict the 3 newest).
  * **SWE-bench Verified Mini is a 50-task subset of the target**, so the HAL PC1 is also recomputed without that column (PC1 share 66.2 %).
* **Test 2, new models on the HAL benchmarks.** Claude Sonnet 4.5 and Haiku 4.5 (5 HAL benchmarks each, HAL leaderboard runs after the paper) and Claude 3.5 Sonnet (new) (2, other sources).
  * Each cell is held out in turn and predicted by Ruan's PC-1 reconstruction from the model's other HAL cells (12 predictions).

| Test 1: SWE-bench Verified, 7 models (MAE pp, r) | Leave one model out | Backtest, 3 newest |
|---|---|---|
| HAL PC1 (E4) | 5.6, 0.91 | 11.3 |
| **HAL PC1 without SWE-bench Verified Mini** | **3.7, 0.98** | **4.8** |
| External non-agentic PC1 (method 07, Ruan's setting) | 14.2, 0.62 | 11.8 |
| ECI | 14.9, 0.62 | 13.8 |
| Release date | 19.0 | 22.4 |
| Training mean (no capability) | 18.3 | 24.8 |

| Test 2: 3 new models × their HAL benchmarks, 12 predictions | MAE pp | r |
|---|---|---|
| HAL PC-1 reconstruction (Ruan imputation) | 10.5 | 0.76 |
| Benchmark mean of the 15 models | 10.7 | 0.85 |
| Additive (benchmark mean + model offset) | 12.0 | 0.67 |

* **This does not show that the HAL PCs fail to predict. The data cannot settle the question either way.**
  * Test 1: PC1 of the agent matrix predicts the 7 models' SWE-bench Verified accuracy better than any other predictor tried, with or without the overlapping column.
    That includes the non-agentic PCs Ruan used (3.7 vs 14.2 pp). The best-run target gives the same order (5.4 vs 12.7).
  * Test 2: the PC-1 reconstruction is no better than the benchmark mean for new models (10.5 vs 10.7 pp).
* **Why neither test is conclusive.**
  * Each test has 7 or 12 predictions and only 3–7 models.
  * In Test 1, the three strongest models' SWE-bench runs come from vendor submissions (source C), and most weaker models' from older replication harnesses (I). So harness and ability are partly confounded.
  * In Test 2, two of the three models are from one family, and the new rows rest on 1–4 observed cells.
  * By comparison, Ruan validated on dozens of models per target.
* **Where the data falls short.** A Ruan-style validation of the HAL PCs would need many more models evaluated on both the HAL benchmarks and new ones.
  In the expanded data, only 9 of the 15 HAL models appear on any new benchmark, and only 3 new models on ≥ 2 HAL benchmarks.

**PC shares of every Ruan-style PCA in the repo** (Ruan preprocessing; median [95 % range] over draws where there are draws; `results/ruan_pca/summary_pc_shares.csv`)

| Matrix                                 | Size    | PC1              | PC1–2            | PC1–3            |
|:---------------------------------------|:--------|:-----------------|:-----------------|:-----------------|
| HAL data, empirical (E4)               | 15 × 8  | 69.4             | 86.4             | 94.2             |
| HAL data, empirical, best run per cell | 15 × 8  | 73.6             | 86.2             | 94.0             |
| HAL data, empirical, null              | 15 × 8  | 66.6 [42.1–87.8] | 81.7 [65.6–93.1] | 91.1 [81.6–96.4] |
| HAL data, GLMER c028, plug-in          | 15 × 8  | 85.1             | 94.0             | 97.3             |
| HAL data, GLMER c028, posterior draws  | 15 × 8  | 73.0 [56.9–83.9] | 85.8 [76.7–91.4] | 91.8 [85.5–95.3] |
| HAL data, GLMER c028, noisy            | 15 × 8  | 57.8 [42.3–72.0] | 75.1 [64.3–84.0] | 85.2 [78.0–91.2] |
| HAL data, GLMER c028, null             | 15 × 8  | 33.3 [27.2–43.4] | 57.5 [50.1–66.1] | 74.9 [68.0–81.6] |
| Expanded, dedicated, plug-in           | 52 × 16 | 95.7             | 98.3             | 99.6             |
| Expanded, dedicated, posterior draws   | 52 × 16 | 90.3 [82.5–94.0] | 94.8 [93.1–96.1] | 96.4 [94.6–97.4] |
| Expanded, dedicated, noisy             | 52 × 16 | 81.5 [72.9–86.9] | 86.8 [81.9–90.2] | 89.3 [85.2–92.2] |
| Expanded, dedicated, null              | 52 × 16 | 17.7 [15.6–21.0] | 32.7 [29.9–36.4] | 45.6 [42.7–48.9] |
| Expanded, all sources, plug-in         | 62 × 17 | 95.5             | 98.7             | 99.7             |
| Expanded, all sources, posterior draws | 62 × 17 | 92.3 [85.9–95.3] | 96.2 [95.1–97.5] | 97.7 [96.8–98.3] |
| Expanded, all sources, noisy           | 62 × 17 | 83.9 [76.5–88.4] | 88.4 [85.0–91.6] | 90.6 [87.6–93.3] |
| Expanded, all sources, null            | 62 × 17 | 16.7 [15.2–19.0] | 30.0 [27.9–32.8] | 41.3 [38.8–44.0] |
| External non-agentic (method 07)       | 15 × 7  | 75.2             | 89.7             | 97.4             |
| Ruan et al., base LMs × 8 LM benchmarks | 77 × 8 | ≈ 80 | | ≈ 97 |

## 6. Expanded dataset (dedicated sources only)

> **Archived (2026-12-12).** This section is the expanded analysis on the *dedicated* source list only
> (`expanded_dataset/dedicated_sources/`). It is superseded by §7, which adds the incidental sources (section I) and the
> source-audit corrections. Outputs: `data/expanded_dedicated/`, `results/expanded_dedicated/`, `results/ruan_pca/expanded_dedicated/`;
> reproduce with `EXP_VARIANT=dedicated`. The later audits (`audit/expanded_sources_dedicated_audit.md`, `audit/expanded_tau2_advani_audit.md`)
> found data issues that are present here and corrected only in §7:
> * 12 τ² runs coded `default` effort when `submission.json` says `high`.
> * Gemini 3 Flash τ² airline and Qwen3-Max-Thinking-Preview τ² airline / retail were graded on pre-v1.0 task definitions (13 airline tasks;
>   Qwen3-Max retail has a different reward basis on every task). Flash airline therefore enters at 67.0 % instead of the leaderboard's 82.5 %.
> * τ² infrastructure-error simulations are dropped, so "24 exact" in the table below holds only when they are scored 0. Five runs differ from the
>   leaderboard (largest: GLM-5 telecom 98.0 % vs 86.8 %, 52 dropped simulations).
> * Terminal-Bench row 97 (Terminus 2 / GPT-OSS-120B) has every trial twice (925 attempts instead of 463).
> * Five gpt-4o runs used older checkpoints but took HAL's gpt-4o release date (2024-11-20). Four other release dates were off (qwen3.6-plus,
>   qwen3.6-max-preview, autoglm, holo3), and two CORE v1.1 Opus 4.6 runs were coded effort `none`.
>
> A content-based duplicate check found no run included twice (§7, Data).

**Question.** Does the Part 1 model still describe agent performance when the HAL paper data is pooled with every other
public source of per-task agent results on overlapping benchmarks, models and scaffolds? And how much does the fit change?
Design: DESIGN.md "Expanded dataset", logged before the expanded fits were seen. The Part 2 cell holdout was added later on request (§6.4).

**Data.** `expanded_dataset/dedicated_sources/runs.csv` lists 236 runs from 8 source groups. Per-task data was collected following
`expanded_dataset/dedicated_sources/tasks_generation_instructions.md`, with one collector per source in `scripts/expanded/`.
`scripts/expanded/build_expanded.py` merges them with the original HAL paper runs into `data/expanded_dedicated/tasks.csv.gz`, in the instructions' schema.

| Source | Listed | Collected | In fit | Benchmarks | Collected headline vs published |
|---|---|---|---|---|---|
| HAL paper (original Part 1) | 186 | 186 | 174 | 8 HAL benchmarks | exact (§1) |
| A. HAL leaderboard, post-paper | 48 (+11 already paper runs) | 48 | 46 | CORE, GAIA, SWE Mini, SciCode, SAB, TAU | exact, from the original extraction |
| B. Terminal-Bench 2.0 (HF `yoonholee/terminalbench-trajectories`) | 40 | 33 | 33 | Terminal-Bench 2.0 | within 2.3 pp; 7 agent × model pairs absent from the dataset |
| C. SWE-bench experiments repo (+ S3 reports, HF live-SWE-agent) | 22 | 22 | 22 | SWE-bench Verified | 21 exact; Gemini 3 Pro v2 70.6 vs 69.6 (S3 reports) |
| D. Epoch AI Inspect logs (`summaries.json` by range reads) | 8 | 8 | 8 | SWE-bench Verified | exact (errored samples unscored, as Epoch does) |
| E. τ²/τ³-bench (Sierra S3 trajectories) | 25 | 25 | 24 | τ² airline / retail / telecom (τ³ banking: 1 run) | 24 exact; Gemini 3 Flash airline 67.0 vs 82.5 (file from an older evaluator commit; flagged) |
| F. OSWorld-Verified (HF zips, `result.txt` / `traj.jsonl` by range reads) | 10 | 10 | 9 | OSWorld-Verified | — (no per-run headline in `runs.csv`) |
| G. MLE-bench grading reports | 5 | 5 | 5 | MLE-bench (any medal) | within 0.3 pp |
| H. Independent runs (Online-Mind2Web paper + vendors, AgentRewardBench, CORE v1.1, τ-bench authors) | 41 | 41 | 36 | Online Mind2Web, AssistantBench, CORE v1.1, TAU Airline | exact except ABP (86.0 over all 300 tasks vs 90.53 excluding 15 "impossible") and AgentRewardBench (paper uses 27 tasks) |
| H1. GAIA official leaderboard | 26 | 0 | 0 | GAIA | **deferred**: gated HF dataset, no token (DESIGN.md) |
| **Total** | **411** | **378** | **357** | **16 in fit** | |

* **Fit set: 357 runs, 51,517 run × task rows, 75,833 attempts**, against 21,333 in Part 1. It covers 16 benchmarks, 52 models (37 new),
  10 providers, 36 scaffolds and 2,422 tasks. Release dates run from 2024-06-20 to 2026-07-16; Part 1 covered 2024-12-26 to 2025-08-21.
* **Excluded from the fit** (kept in `tasks.csv`):
  * AssistantBench, 18 runs, as in Part 1;
  * multi-model or unstated backbones, 2 runs: Browser Use Cloud, and Sonnet 4.6 + Opus 4.7 on OSWorld;
  * τ³ banking, 1 run.
* **Sources by type.** 5 papers (213 runs, 174 of them HAL), 6 leaderboards (142 runs) and 2 vendor self-reports (2 runs).
* **Coding choices** (DESIGN.md has the full list):
  * one canonical id per model; HAL zips keep HAL's labels;
  * success = score ≥ 0.5 (only OSWorld and one vendor judge give fractions);
  * repeated trials as binomial counts `cbind(k, n − k)`, which for n = 1 is exactly the Part 1 likelihood;
  * shared task instances share a task level. SWE-bench Verified Mini is a subset of Verified; GAIA, Online-Mind2Web and TAU Airline ids match across sources.
  * New benchmarks are mapped onto Part 1's four domains: Terminal-Bench, SWE-bench Verified and MLE-bench → coding; OSWorld → web; τ² → customer service.
  * `generalist` now also covers 8 general-purpose harnesses besides HAL Generalist: Codex CLI, Claude Code, OpenCode, Terminus 2, mini-SWE-agent v1/v2, and the Anthropic / OpenAI computer-use agents.
  * Release dates come from Epoch, with 6 flagged proxies.

### 1. Part 1: full-data fit and quality of fit

The pipeline is unchanged from Part 1: `R/13_expanded_fit.R`, then `R/14_expanded_report.R`.
* The same 64 candidates and validity filter, and the PF-3 rule: lowest AIC among converged fits, with zero-variance components kept.
* All 64 candidates pass the filter and all converge. 48 are singular. The fits took 52 minutes on 64 cores.

**Selected formula (`c023`).**
```
cbind(k, n - k) ~ provider + reasoning_model + release_years_z + effort + generalist + benchmark
                  + release_years_z:domain
                  + (1|task) + (1|run) + (1|model) + (1|scaffold) + (1|model:benchmark) + (1|model:scaffold)
```
* `c023` is Part 1's `c028` without `(1|scaffold:benchmark)`.
* It is **non-singular**, unlike every Part 1 candidate.
* Runners-up:
  * `c028`, ΔAIC +1.5. Its `scaffold:benchmark` SD is 2e-4, so it is the same fit plus a parameter.
  * `c030`, +2.0, adds a zero `model:effort`.
  * The best candidate without domain slopes is +9.7; the best with a log release date is +21.
* Files: `results/expanded_dedicated/candidate_metrics.csv`, `results/expanded_dedicated/part1/`.

**Quality of fit** (in sample; attempts expanded to Bernoulli outcomes)

| Metric | Conditional | Fixed only | Part 1 conditional / fixed only |
|---|---|---|---|
| Brier | 0.101 | 0.212 | 0.113 / 0.215 |
| Log-loss | 0.320 | 0.639 | 0.353 / 0.633 |
| 0/1 error at 0.5 | 14.4 % | 31.8 % | 16.3 % / 32.4 % |
| AUC | 0.937 | 0.753 | 0.910 / 0.646 |
| Run-accuracy MAE (pp) | **1.13** | 13.1 | 1.28 / 12.4 |
| Run accuracy, corr(pred, obs) | 0.998 | 0.846 | 0.995 / 0.710 |
| Nakagawa R², marginal / conditional | 0.288 / 0.770 | | 0.219 / 0.702 |

* As in Part 1, the conditional run-level fit is near-perfect by construction, because each run has its own effect.
  * By benchmark the MAE is 0.1–2.7 pp. It is largest for SWE-bench Verified Mini (2.7), CORE v1.1 (2.5) and TAU Airline (1.8).
  * By source, the HAL runs come out at 1.37 pp, against 1.29 in Part 1.
* The fixed part explains more than in Part 1: marginal R² is 0.29 against 0.22, and fixed-only AUC 0.75 against 0.65. This is mostly the release-date slope, which is now estimated over 25 months instead of 8.
* **DHARMa.**
  * Row-level uniformity p = 0.10.
  * Row-level dispersion is 1.07 with p < 0.001. Unlike Part 1, this test is informative here: 11 % of rows (40 % of attempts) hold repeated trials (n > 1). Repeated trials of one task in one run are slightly more alike than the model assumes. A `(1|run:task)` term is outside the Part 1 candidate class, so this is left as a limitation.
  * The run-aggregated tests (uniformity p = 1e-13, dispersion 1.00, p = 0.82) have the same interpretability problem described in §3.

**Variance components and random-term LRTs** (heredity blocks as in §3; single variances use the halved p)

| Term | SD | Share | Part 1 SD | χ² (df) | p |
|---|---|---|---|---|---|
| task | 2.33 | 53.5 % | 2.16 | 26,133 (1) | < 1e-300 |
| scaffold | **0.82** | 6.6 % | ≈ 0 | 105.6 (2), with model × scaffold | 1e-23 |
| model | **0.57** | 3.2 % | ≈ 0 | 64.3 (3), with model × benchmark and model × scaffold | 7e-14 |
| model × scaffold | 0.43 | 1.8 % | 0.44 | 20.3 (1) | 3e-6 |
| run | 0.40 | 1.6 % | 0.43 | 109.7 (1) | 6e-26 |
| model × benchmark | 0.32 | 1.0 % | 0.41 | 5.2 (1) | 0.011 |
| scaffold × benchmark | — (dropped by selection; 2e-4 in `c028`) | | 0.39 | | |

* **Model and scaffold now carry constant abilities.** With 52 models and 36 scaffolds, the plain model and scaffold intercepts are well away from zero. In Part 1, with 15 models and 10 scaffolds, the covariates and the interaction terms absorbed them.
* Task difficulty still dominates, and the run, model × scaffold and model × benchmark SDs are close to Part 1's.
* **Scaffold abilities** (`blup_scaffold.csv`, logits):
  * At the bottom are the two HAL GAIA scaffolds, HF Open Deep Research (−1.9) and HAL Generalist (−1.4), then the Epoch SWE-bench agent (−1.1), Browser-Use and SeeAct (−1.0).
  * At the top are SWE-Agent (+0.95), Droid (+0.91), the HAL SciCode scaffolds (+0.5 to +0.8) and the vendor Aside agent (+1.3, SE 0.64).

**Fixed effects: drop-one LRTs** (null models keep the hereditary random structure, as in §3)

| Term | χ² | df | p | ΔAIC when dropped | Part 1 χ² (df), p |
|---|---|---|---|---|---|
| benchmark | 160.1 | 15 | 2e-26 | +130.1 | 40.4 (7), 1e-6 |
| release date (+ domain slopes) | 48.4 | 4 | 8e-10 | +40.4 | 14.0 (4), 0.007 |
| release × domain | 15.7 | 3 | 0.001 | +9.7 | 11.5 (3), 0.009 |
| provider | 6.0 | 7 | 0.54 | −8.0 | 17.4 (3), 6e-4 |
| effort | 4.8 | 3 | 0.18 | −1.2 | 5.2 (3), 0.16 |
| generalist | 0.25 | 1 | 0.61 | −1.7 | 5.5 (1), 0.019 |
| reasoning model | 0.29 | 1 | 0.59 | −1.7 | 0.1 (1), 0.72 |

Release-date slopes, converted to logits per year (Part 1 values in brackets):

| | coding | science | web | customer service |
|---|---|---|---|---|
| per year | **3.90** (2.56) | 1.87 (0.89) | 2.39 (−0.46) | 1.06 (0.33) |

* All four slopes are now positive. Coding is the steepest, and the web slope is no longer flat.
* **Pairwise slope differences** (Tukey-adjusted over the 4 domains, `emtrends` + `pairs`; `R/21`, `results/expanded_dedicated/part1/domain_slope_contrasts_tukey.csv`).
  Coding is steeper than each other domain: customer service +2.84 per year (p = 0.002), science +2.04 (p = 0.002), web +1.51 (p = 0.043).
  The three non-coding domains do not differ (all p ≥ 0.33). The interaction is coding vs the rest. All-sources values are in §7.1.
* Benchmarks, centred on the mean of all 16 (`benchmark_effects_centered.csv`, logits; figure below, the counterpart of the §3 figure, with new benchmarks as open markers):
  * hardest: SciCode −5.7, ScienceAgentBench −2.0, Terminal-Bench 2.0 −1.6;
  * easiest: τ² telecom +3.0, CORE v1.1 +2.6, GAIA +1.8.
  * SWE-bench Verified Mini comes out *harder* than full Verified (−0.3 vs +0.6), although its 50 tasks share their difficulty terms with the full set. The gap is a harness or source effect (HAL's SWE-bench runs against the SWE-bench leaderboard and Epoch). The benchmark fixed effect absorbs it, because neither the Part 1 formula nor `c023` has a source term.

![Estimated benchmark difficulty, expanded dataset](results/expanded_dedicated/figures/benchmark_difficulty.png)

### 2. Part 2: increasing the dataset

`R/15_expanded_compare.R` compares the Part 1 model (`c028` on 174 runs) with the expanded selected model (`c023`). It also refits `c028`'s own formula on the expanded data (`expanded_c028`), a like-for-like check that gives the same answers to two decimals. Outputs: `results/expanded_dedicated/compare/`.

**What stays the same**

* **Task difficulty.** For the 1,084 HAL tasks, the task estimates from the two fits correlate at **0.97**.
* **Run effects.** The run effects of the 174 HAL runs correlate at 0.95. The model × scaffold and model × benchmark effects of shared cells correlate at 0.89 and 0.87.
* **Benchmark ordering.** For the 8 HAL benchmarks, the estimated marginal means correlate at 0.97. All levels shift up by 2–3 logits because the reference point for release date moved from 1.33 to 1.66 years after 2024-01-01.
* **Model ranking.** For the 15 Part 1 models, total model ability (provider + reasoning + release term + model effect) correlates at 0.90 (Spearman 0.86).
  * The biggest change is gpt-oss-120b. It falls from 3rd to 9th; it had only 4 CORE-Bench runs in Part 1 and is weak on its 2 new runs (Terminal-Bench, SWE-bench Verified). DeepSeek-V3.1 (1 run in both fits) rises from 9th to 4th.
* **HAL in-sample fit.** On the 174 HAL runs, the conditional run MAE is 1.37 pp against 1.29, AUC 0.904 against 0.910 and Brier 0.116 against 0.113. Pooling costs the HAL runs almost nothing.
* **Effort and reasoning model.** Both are null in both fits.

**What changes**

| Finding in Part 1 | Expanded data | Why |
|---|---|---|
| Release × domain slopes, p = 0.009; web slope ≈ 0 | p = 0.001; all slopes positive; coding 3.9 logits/yr | 3× the release-date range and 37 new models; the slope is no longer identified from 8 months of 15 models |
| Provider matters, LRT p = 6e-4 (Google −1.1, DeepSeek −1.0 vs OpenAI) | p = 0.54; Google −0.2, DeepSeek −0.6, both n.s. | With release date well identified, provider adds nothing. Part 1's provider effect was partly a date effect: Google's and DeepSeek's models in Part 1 are older |
| Generalist scaffold worse, −1.1 logits, LRT p = 0.019 | +0.09, p = 0.61 | The flag changed meaning. It now pools HAL Generalist with 8 coding and computer-use harnesses. HAL Generalist's own scaffold effect is −1.4, so the HAL Generalist penalty survives, as a scaffold random effect |
| `(1|model)` and `(1|scaffold)` exactly zero; ability only benchmark- or pairing-specific | Model SD 0.57, scaffold SD 0.82; both blocks p < 1e-13 | Enough models and scaffolds to separate a constant ability from the covariates and interactions |
| `scaffold:benchmark` SD 0.39 (p = 0.04) | Zero; dropped by AIC | Once scaffolds have constant abilities, their benchmark-specific deviations are not needed |
| Fixed-only HAL run MAE 12.4 pp | 14.7 pp on the same 174 runs | The covariate part is now fit to 16 benchmarks and 13 sources. It describes HAL runs less specifically (GAIA 17.7 → 29.4 pp, TAU 12.5 → 19.7 pp, Online Mind2Web 9.0 → 16.8 pp), and more of each HAL scaffold's level sits in its own scaffold effect |

* **Net effect.** Increasing the data mostly *re-attributes* variance. Inferences that rested on 15 models and 8 months (provider, the generalist penalty as a fixed effect, a flat web slope) do not hold up. The task-level structure (task difficulty, run effects, benchmark ordering) is stable.
* The expanded fit should give better ability estimates for new models and scaffolds, because model and scaffold abilities are now estimated rather than set to zero. This is tested only indirectly, by the cell holdout in §6.4. The out-of-time HAL test set of §4 is now partly training data (35 of its 48 runs are in section A), so it can no longer serve as a test set.

**Limitations specific to the expanded fit.**
* **Heterogeneous grading.** HAL's WebJudge, human labels (Online-Mind2Web paper, ABP), vendor LLM judges (Aside), different SWE-bench harnesses and τ² evaluator versions all count as the same outcome. Only the run and scaffold effects absorb the differences. A source or grader term, or dropping vendor-graded runs, is the obvious sensitivity check.
* **Repeated trials** are slightly overdispersed (DHARMa 1.07). A `(1|run:task)` term would address it.
* **New benchmarks are thinly covered.** Most new benchmarks have one source and few scaffolds (τ²: one scaffold; MLE-bench: 2 scaffolds and 4 models), so their benchmark effects are confounded with that source's harness.
* **Domain mapping.** The domain mapping of OSWorld (web) and MLE-bench (coding) is a judgment call.
* **Proxy dates.** Six release dates are proxies.
* **GAIA (H1) is missing.** It is the only source of other generalist harnesses on GAIA; DESIGN.md records how to add it.

### 3. Ruan et al. PCA on a GLMER-simulated, noiseless matrix (added on request; design in DESIGN.md)

**Question.** Ruan, Maddison and Hashimoto (2024, *Observational Scaling Laws*) find that the top 3 PCs of a model × benchmark
accuracy matrix explain ~97 % of its variance (PC1 ≈ 80 %). Is the agent-eval matrix as low-dimensional, once per-run noise is removed?

**What Ruan's 97 % refers to.** Their matrix is **77 pretrained base LMs × 8 standard, non-agentic benchmarks** (MMLU, ARC-C,
HellaSwag, Winogrande, GSM8K, HumanEval, TruthfulQA, XWinograd). For ≈ 27 instruction-tuned models the share is 98.6 %.
AgentBench and AgentBoard enter only as regression targets for those PCs, never as PCA columns. So the numbers below answer a
parallel question about agent benchmarks; they do not replicate a number Ruan reported for them.

**Method.** `R/17_ruan_pca_simulated.R`; outputs in `results/ruan_pca/`.
* **Simulated cell.** The long-form model × task logits come from `predict(m, newdata, re.form = ~ (1|task) + (1|model) + (1|model:benchmark), allow.new.levels = TRUE)`.
  * The simulated data has no runs, so there is no run effect. Scaffold terms are at 0 (a median scaffold), effort = default, generalist = FALSE.
  * Unobserved model × benchmark levels get 0.
  * Cell = mean over the benchmark's tasks of plogis(logit). Probabilities are averaged, not logits, so cells are accuracies as in Ruan.
* **PCA as Ruan.** Accuracy, mean-centred, unscaled. Where cells are missing, PC-1 imputation (`pca_impute`, reused from method 07).
* **Simulated datasets.** `sim_cells.csv` (model × benchmark: plug-in value, posterior median and 95 % interval, observed accuracy where one exists) and `sim_task_probs.csv.gz` (model × task probabilities).

**Results** (PC shares in %; posterior and noisy variants give the median and [95 % range] over 500 draws; standardised-column PCA in brackets)

| Matrix | Expanded `c023`, 52 × 16: PC1 | PC1–3 | HAL paper `c028`, 15 × 8: PC1 | PC1–3 |
|---|---|---|---|---|
| Ruan et al., base LMs × 8 LM benchmarks | ≈ 80 | ≈ 97 | ≈ 80 | ≈ 97 |
| Plug-in (β̂, conditional modes; unobserved interactions = 0) | 95.7 | 99.6 (99.5) | 85.1 | 97.3 (96.4) |
| **Posterior draws (noiseless; primary)** | **90.3** | **96.4** [94.6–97.4] (94.9) | **73.0** | **91.8** [85.5–95.3] (89.3) |
| One simulated run per cell (noisy) | 81.5 | 89.3 [85.2–92.2] (85.3) | 57.8 | 85.2 [78.0–91.2] (80.8) |
| Columns permuted (null) | 17.7 | 45.6 [42.7–48.9] | 33.3 | 74.9 [68.0–81.6] |
| Plug-in on observed cells only, rest Ruan-imputed | 93.6 | 98.5 | 90.9 | 98.4 |
| Empirical accuracies, observed cells only, rest Ruan-imputed | 92.3 | 96.6 | 69.4 | 94.2 |
| Posterior draws, models seen on ≥ 3 benchmarks (23 / 10 models) | 89.7 | 95.6 [93.2–97.1] | 76.5 | 93.8 [89.3–97.0] |
| Posterior draws, scaffold effects integrated instead of 0 | 90.7 | 96.5 | 73.0 | 91.8 |

![Variance explained by the top PCs](results/ruan_pca/figures/top_pcs.png)

Per-PC shares as bar plots (as in Ruan et al.), with the permutation null in grey: `results/ruan_pca/figures/pc_shares_{part1,expanded_dedicated}.png`. All Ruan-style PCAs in the repo are side by side in `pc_shares_all.png`; these include §E4 and method 07.

![Principal-component shares, all Ruan-style PCAs](results/ruan_pca/figures/pc_shares_all.png)

* **Headline.** On the expanded fit, the noiseless simulated matrix has PC1–3 = **96.4 %** (PC1 90 %). That is in line with Ruan's 97 %, with a larger PC1.
  * One simulated run per cell lowers this to 89 %. Per-run noise therefore accounts for about 7 pp of unexplained variance at 3 PCs, and about 9 pp at PC1.
  * On the 15 × 8 HAL paper fit, the noiseless share is 92 % [86–95].
* **The PCs are the GLMER's own structure.**
  * PC1 loads with the same sign on every benchmark, with weights proportional to each column's spread. SciCode, near the floor (mean 3 %), gets almost no weight.
  * PC2 contrasts the τ / customer-service benchmarks (loadings −0.26 to −0.48) with the coding benchmarks (+0.14 to +0.25), with science and web between.
    Its loadings follow the release × domain slope deviations closely (r = 0.95 across the 16 benchmarks).
  * The slopes set the direction of PC2, not its existence. In a counterfactual plug-in matrix with all four domain slopes set equal (scratch check, not in `R/17`):
    * PC2 keeps a similar share (2.9 % vs 2.6 %), but becomes a floor/ceiling contrast (its loadings correlate −0.85 with column mean accuracy);
    * PC3 shrinks from 1.3 % to 0.2 %.
    So the domain slopes add about 1 pp of second-order structure, and the plogis nonlinearity alone produces a second component.
  * In logit space the model is row effect + column effect + release × domain + i.i.d. model × benchmark interaction. The remaining dimensions come from the plogis nonlinearity and from that interaction.
* **Why the plug-in matrix is not the answer.**
  * The plug-in matrix is a conditional mean. It sets the interaction to exactly 0 in the 78 % of cells never observed, and shrinks the observed ones, so it is lower-rank than any matrix the model says is plausible (99.6 %).
  * The posterior draws restore the estimated interaction variance (SD 0.32 logits). They are the matrix to compare with Ruan's observed one.
* **Reading the comparisons.**
  * **Null baseline.** With only 15 rows and 8 columns, even independent columns give 75 % at 3 PCs. The Part 1 number therefore says little; the 52 × 16 null is 46 %.
  * **Empirical comparison.** The empirical matrix imputed by Ruan's PC-1 method (96.6 % / 94.2 %) is not a fair noisy comparison. With 78 % (33 %) of cells missing, the rank-1 imputation itself creates the low-rank structure. Ruan imputed < 1 %.
  * **Robustness.** Restricting to well-observed models, standardising columns, or integrating the scaffold effects moves the 3-PC share by at most 1.5 pp on the expanded fit.

**Caveats.**
* **Circular by construction.** The simulated matrix can only be as low-rank as the GLMER allows. No candidate had a free low-rank model × benchmark term, so a factor that the data supports but the model class lacks would show up only as the i.i.d. interaction.
  * The result is therefore "the selected GLMER implies ≈ 96 % at 3 PCs", not an independent estimate.
  * An independent estimate would need a factor-analytic (reduced-rank) model × benchmark term, e.g. in glmmTMB `rr()`, fitted and compared by AIC.
* **Mostly model-filled.** 78 % of the expanded matrix is filled from covariates and the model's main effects (release date carries most of it).
* **Different row population.** Ruan's rows span orders of magnitude in pretraining compute. Here the rows span 25 months of frontier and near-frontier releases, and a common time trend is what drives PC1.
* **Missing uncertainty.** Variance-component (θ) uncertainty is not propagated into the draws.

### 4. Part 2 cell holdout on the expanded data (added on request; design in DESIGN.md)

`R/18_expanded_holdout.R`; outputs in `results/expanded_dedicated/part2/`. The procedure is Part 2's (§4) with the expanded selected model `c023`:
* cells = model × scaffold × benchmark × effort, **345 cells** (357 runs);
* 10 / 25 / 50 % of cells held out, 20 repetitions each, seeds 1–60. The formula is refit unchanged on the rest, and held-out levels contribute 0;
* the same baselines as Part 2, plus Part 2c's same-model × same-benchmark mean (the additive model is the fallback) and the grand mean;
* metrics are computed on attempts, and run accuracy is Σk / Σn.
* Two pre-registered differences from Part 2. A split is redrawn when it would remove every training cell of a fixed-effect level, which happened 0 / 1 / 5 times over the 20 splits. Failed fits fall back to other optimizers, which was never needed.
* All 60 refits converged with the default optimizer. 0 / 1 / 11 of the refits at 10 / 25 / 50 % are singular, while the full-data `c023` is not.

**Averages over the 20 repetitions (± SD across repetitions; Part 2 `c028` values for comparison)**

| Held out | Refit run MAE (pp) | Full-model | Benchmark mean | Additive | Model × benchmark mean | Refit Brier | Refit 0/1 error | Refit AUC | Part 2 refit MAE / AUC |
|---|---|---|---|---|---|---|---|---|---|
| 10 % (34 cells, 35 runs) | **6.89** ± 1.21 | 1.17 | 11.36 | 9.21 | 10.03 | 0.128 | 18.3 % | 0.900 | 7.10 / 0.857 |
| 25 % (86 cells, 89 runs) | **7.31** ± 0.92 | 1.16 | 11.29 | 9.42 | 10.16 | 0.131 | 18.8 % | 0.896 | 7.07 / 0.857 |
| 50 % (172 cells, 178 runs) | **8.53** ± 0.76 | 1.11 | 11.78 | 10.22 | 10.79 | 0.141 | 20.1 % | 0.881 | 8.36 / 0.838 |

The grand-mean baseline is 21.9 / 22.7 / 22.7 pp.

* **The refit beats every baseline.** On the same splits it is better than the additive model by 2.3 / 2.1 / 1.7 pp. It wins in 19 / 20 / 20 splits; the one loss is by 0.17 pp. It beats the model × benchmark mean by 2.3–3.1 pp and the benchmark mean by 3.2–4.5 pp, in every split.
* **The run-level error is about the same as Part 2's**, although the data are far more heterogeneous: 16 benchmarks and 13 sources. The task-level metrics are better: AUC 0.88–0.90 against 0.84–0.86, and Brier 0.128–0.141 against 0.140–0.150. Part of this is that the new benchmarks spread task difficulty more widely.
* **By origin** (refit run MAE over the held-out runs of all splits, pp):

  | Held out | HAL paper runs | Other sources |
  |---|---|---|
  | 10 % | 6.54 | 7.19 |
  | 25 % | 7.14 | 7.48 |
  | 50 % | 8.06 | 8.99 |

  These values pool the runs of all splits. The head-to-head with Part 2 is the next point, which uses Part 2's per-split statistic.
* **Head-to-head with Part 2 on the HAL runs only** (post-hoc, added on request; `R/19_expanded_holdout_hal_subset.R`, `holdout_hal_subset*.csv`; no refitting).
  * *Evaluation set.* The expanded refits are scored only on held-out runs from the original HAL dataset (`origin == "HAL"`). These are exactly Part 2's 174 runs in 172 cells, with the same tasks and outcomes. No other-source run falls in a HAL cell, or shares a HAL benchmark × model × scaffold.
  * *Statistic.* For split *s*, MAE_s = (1/|R_s|) Σ_{r ∈ R_s} 100 · |p̂_r − y_r|. Here R_s is the set of HAL runs whose cell is held out in *s*. y_r is the run's accuracy (share of its tasks solved). p̂_r is the mean, over the run's tasks, of the refit's predicted success probability. All HAL tasks have n = 1, so this is identical to Part 2's run MAE.
  * *Summary.* The table gives the mean of MAE_s over the 20 splits, with a t 95 % CI across splits. The difference is a Welch two-sample interval, because the two analyses use independent splits.
  * *What is held out.* In the expanded analysis the fraction applies to all 345 cells, so a split holds out 17.4 / 44.5 / 87.0 HAL cells on average (ranges 12–21, 39–53, 79–93). Part 2 holds out exactly 17 / 43 / 86. The refits train on the remaining HAL cells plus the remaining other-source cells, with `c023` against `c028`.

  | Held out | Part 2 (HAL-only, `c028`) | Expanded `c023`, HAL runs only | Difference [95 % CI] | Additive baseline, Part 2 / expanded | Refit's gain over additive, Part 2 / expanded (wins of 20) |
  |---|---|---|---|---|---|
  | 10 % | 7.10 [6.17, 8.02] | **6.50** [5.87, 7.14] | −0.59 [−1.68, 0.49] | 9.62 / 9.88 | 2.52 (19) / 3.38 (20) |
  | 25 % | 7.07 [6.58, 7.56] | **7.12** [6.65, 7.59] | +0.05 [−0.61, 0.71] | 8.93 / 9.70 | 1.86 (18) / 2.58 (20) |
  | 50 % | 8.36 [7.86, 8.87] | **8.06** [7.59, 8.53] | −0.30 [−0.97, 0.36] | 9.66 / 10.36 | 1.30 (17) / 2.31 (20) |

  * On the HAL runs, the refit's interpolation error with the expanded training data is the same as Part 2's: every CI contains 0 (p = 0.27 / 0.88 / 0.36).
  * The baselines become worse when they are fitted on the expanded training data. The benchmark mean is up 0.8–1.0 pp and the additive model up 0.3–0.8 pp (significant at 25 % and 50 %), because other-source runs on the HAL benchmarks shift the benchmark and model means.
  * So the refit's gain over the additive baseline is larger on the expanded data.
* **By benchmark** (refit run MAE, pooled over fractions; `holdout_by_benchmark.csv`):
  * The worst benchmark is **OSWorld-Verified, at 22.0 pp**, no better than the additive baseline (21.9). All 5 of its scaffolds are OSWorld-only, with 9 runs between them. A held-out OSWorld cell therefore usually has an unseen or barely seen scaffold, and the scaffold effect (SD 0.82) is unknown.
  * Next are GAIA (11.4), USACO (11.3) and SWE-bench Verified Mini (9.4). On SWE Mini the refit roughly halves the baselines' error, which is 17–20 pp.
  * On MLE-bench (9.0 against 7.6), Terminal-Bench 2.0 (8.3 against 7.1) and τ² retail / telecom, the simple model × benchmark mean is slightly better than the refit. These are benchmarks with few scaffolds per model.
  * The errors are lowest on SciCode (2.4), τ² telecom (4.4) and ScienceAgentBench (5.1).
* **The gap to the in-sample fit** (~1.1 pp) is 6–7 pp, as in Part 2. It is the cost of not running a combination, including the run's own effect (SD 0.40).

### 5. Part 2c holdout-fraction curve (stopped; partial)

`R/20_expanded_holdout_curve.R` was stopped when the incidental sources were added. 191 of its 600 splits had finished, all at the 1 % fraction
(3 of 345 cells held out). Their saved fits were re-scored (`salvage` mode; `results/expanded_dedicated/part2_curve/PARTIAL_RUN.md`). At 1 % the refit
run MAE is 6.24 pp [5.78, 6.70] (191 splits), against the full-data model 1.03, additive 8.63, model × benchmark mean 8.89, benchmark mean 10.64 and
grand mean 23.05 pp. On the held-out HAL runs it is 5.82 pp against the HAL-only curve's 6.62 at 1 % (difference −0.80 [−1.66, 0.06]).
The other fractions were not computed for this variant; the full curve is in §7.5.

## 7. Expanded dataset (all sources: dedicated + incidental)

**Question.** As §6, with the incidental sources added and the source-audit corrections applied. How do the §6 results change?
Design: DESIGN.md "Expanded dataset, all sources", written before any all-sources fit; the pipeline is §6's, unchanged, with `EXP_VARIANT` unset.
Outputs: `data/expanded/`, `results/expanded/`, `results/ruan_pca/expanded/`.

### Data

`expanded_dataset/incidental_sources/runs.csv` (282 rows) is the 236 dedicated rows plus **section I** (46 paper-sourced runs). Per-task data
follows `expanded_dataset/incidental_sources/tasks_generation_instructions.md` (collectors `scripts/expanded/collect_I_*.py`).

| Source (new in section I) | Listed | In fit | Benchmark | Collected headline vs published |
|---|---|---|---|---|
| I1. Multi-SWE-bench (ByteDance-Seed, arXiv 2504.02605): MagentLess, MopenHands, MSWE-agent × 12 models | 36 | 36 | SWE-bench Verified | 27 exact; 9 unpublished (computed) |
| I2. SWE-bench/experiments folders listed in arXiv 2611.06803 Table 3 (SWE-agent 2024, OpenHands CodeAct 2.1, Agentless 1.5, AutoCodeRover v2.0) | 6 | 6 | SWE-bench Verified | exact |
| I3. OpenHands CodeAct v1.9 outputs (arXiv 2407.16741) | 3 | 3 | SWE-bench Lite | exact |
| I4. TRAIL (arXiv 2505.08638) | 1 | 0 | GAIA | **deferred**: gated, needs gated GAIA gold answers |

* **Multi-SWE-bench "python" is SWE-bench Verified.** Its 500 ids equal `princeton-nlp/SWE-bench_Verified`. The HF zips hold trajectories only;
  resolution comes from the official `multi-swe-bench/experiments` `results.json`. Nine runs carry different folder dates in the two repos (matched by agent × model).
* **The I2 folders** are ordinary leaderboard submissions in the same repo as section C. Their resolve rates match arXiv 2611.06803's Table 3
  (Johnson & Helm, "Task-efficient agent evaluation using cached traces"), and none is one of section C's 22 folders.
* **Task sharing.** SWE-bench Verified, Verified Mini and Lite now share one task namespace (same instance id = same task). 93 of Lite's 300 instances are Verified instances.
* **New models.** gpt-4-turbo, gpt-4o-2024-05-13, gpt-4o-2024-08-06, gpt-4o-mini, o1, o3-mini, doubao-1.5-pro / -thinking (ByteDance), qwen2.5-72b and llama-4-maverick.
  Meta and ByteDance become provider levels (≥ 2 fitted models each).
  The new scaffolds are kept separate from earlier versions (e.g. "SWE-agent v0 (2024)" vs HAL's SWE-Agent), and none is generalist.
* **Audit corrections** (`build_expanded.CORRECTIONS`, written to `data/expanded/corrections_applied.csv`; the user's `runs.csv` files are not edited). Evidence is in `audit/`.
  * τ² effort taken from each `submission.json` (12 runs → high).
  * τ² stale grading: the 13 airline tasks with pre-v1.0 definitions are set to NA for Gemini 3 Flash (67.0 → 89.9 % on the other 37 tasks) and Qwen3-Max (71.0 → 86.5 %).
    The Qwen3-Max retail run (tau2 v0.1.3 reward basis) is excluded. Infrastructure-error simulations stay dropped (81, in 5 runs).
  * Terminal-Bench row 97: its duplicated trials are removed (925 → 463 attempts).
  * gpt-4o split by checkpoint (5 dedicated runs); four release dates corrected; two CORE v1.1 effort codes; section-I evaluation dates.
* **Duplicate runs.** `scripts/expanded/check_duplicates.py` (run by the build; `data/expanded/duplicate_check.csv`) found no identity overlap
  (same file or folder in two sources, including I2 vs C and H vs HAL / A).
  * It flagged 42 content pairs, each with ≥ 95 % identical outcomes on ≥ 20 shared tasks and the same model. All of them differ in their per-task traces
    (tokens, latency, steps), and all sit at floor or ceiling accuracy, so none was excluded.
  * An independent check (Cohen's κ on shared tasks, every run pair) agrees. Every κ ≈ 1 pair is a floor or ceiling pair, e.g. SciCode runs solving 1 of 65 tasks.
  * The analysis contains no run twice. This was also verified for the §6 data.
* **Fit set: 401 runs, 96,711 attempts** (73,277 run × task rows; 30 % of attempts are repeated trials).
  * That compares with 357 runs / 75,833 attempts in §6 and 174 runs / 21,333 in Part 1.
  * 62 models, 44 scaffolds, 17 benchmarks, 2,629 tasks. Release dates run from 2023-11-06 (gpt-4-turbo) to 2026-07-16.
  * Excluded: AssistantBench 18, H1 GAIA (deferred) 22, multi-model backbones 13, τ³ banking 1, Qwen3-Max retail 1, TRAIL 1.

### 7.1 Part 1: full-data fit

`R/13`–`R/16`, `R/21`. All 64 candidates are valid and converge (48 singular; 65 min on 64 cores).

* **The selected formula is again `c023`**, non-singular: Part 1's `c028` without `(1|scaffold:benchmark)`.
* **Runners-up.** `c020`, which also drops `(1|model:benchmark)`, is now only +0.5 AIC behind (§6: +3.2). `c028` is +2.0.
* **Robustness of the domain slopes.** The best candidate without them is +9.3, and the best with log release date +36 (§6: +9.7 / +21).

| Metric (in sample) | All sources | §6 dedicated | Part 1 |
|---|---|---|---|
| Brier, conditional / fixed only | 0.103 / 0.214 | 0.101 / 0.212 | 0.113 / 0.215 |
| AUC, conditional / fixed only | 0.933 / 0.745 | 0.937 / 0.753 | 0.910 / 0.646 |
| Run-accuracy MAE (pp), conditional / fixed only | **0.97** / 13.3 | 1.13 / 13.1 | 1.28 / 12.4 |
| Nakagawa R², marginal / conditional | 0.273 / 0.755 | 0.288 / 0.770 | 0.219 / 0.702 |
| HAL runs only: run MAE conditional / fixed only | 1.30 / 14.95 | 1.37 / 14.69 | 1.29 / 12.37 |
| DHARMa row-level dispersion | 1.056 (p < 0.001) | 1.067 | — |

* **The fit is about as good as in §6.** By benchmark the conditional run MAE is 0.2–2.6 pp; the largest are SWE-bench Verified Mini (2.6), CORE v1.1 (2.4) and TAU Airline (1.8).
* **The new SWE-bench runs are fit closely.** Section I's 45 runs have a conditional run MAE of 0.24 pp.

**Variance components and random-term LRTs** (§6 in brackets)

| Term | SD | Share | χ² (df), p |
|---|---|---|---|
| task | 2.24 (2.33) | 51.6 % | 33,625 (1), < 1e-300 |
| scaffold | 0.81 (0.82) | 6.8 % | 124.9 (2), with model × scaffold, < 1e-25 |
| model | 0.50 (0.57) | 2.5 % | 58.4 (3), < 1e-11 |
| model × scaffold | **0.53** (0.43) | 2.9 % | 26.9 (1), 1e-7 |
| run | 0.42 (0.40) | 1.8 % | 111.4 (1), < 1e-25 |
| model × benchmark | **0.26** (0.32) | 0.7 % | 2.5 (1), **0.057** (§6: 0.011) |

* **Task SD, 95 % profile CI: 2.24 [2.17, 2.34]** (variance 5.04 [4.70, 5.48]; `R/25`, `results/expanded/part1/task_sd_profile_ci.csv`).
  * Part 1 (`c028`, `R/26`, `results/part1/random_effects_sd_profile_ci.csv`): 2.16 [2.03, 2.29]. The two intervals overlap, and the all-sources one is narrower (2,629 tasks vs 1,084).
  * The profile was computed by hand: `lme4::profile()` ran over 4 h on `c023` without finishing. The Laplace deviance is re-minimised over the other SDs and the fixed effects
    at 6 fixed task SDs (estimate ± 0.06, 0.12, 0.18); the CI is where the signed root deviance crosses ±1.96. No grid point fell below the fitted deviance.
  * Only the task SD was profiled for the all-sources fit. The Part 1 file has all 7 SDs; its model and scaffold profiles (SD ≈ 0) are non-monotonic near zero, so their upper bounds are approximate.

**Fixed effects: drop-one LRTs**

| Term | χ² (df), p | ΔAIC when dropped | §6 χ² (df), p |
|---|---|---|---|
| benchmark | 188.9 (16), < 1e-30 | +156.9 | 160.1 (15), 2e-26 |
| release date (+ domain slopes) | 57.4 (4), 1e-11 | +49.4 | 48.4 (4), 8e-10 |
| release × domain | 15.3 (3), 0.002 | +9.3 | 15.7 (3), 0.001 |
| **provider** | **22.6 (9), 0.007** | **+4.6** | 6.0 (7), 0.54 |
| effort | 4.1 (3), 0.25 | −1.9 | 4.8 (3), 0.18 |
| reasoning model | 0.57 (1), 0.45 | −1.4 | 0.29 (1), 0.59 |
| generalist | 0.04 (1), 0.85 | −2.0 | 0.25 (1), 0.61 |

Release-date slopes by domain (logits per year, Wald 95 % CI; `results/expanded/part1/domain_slopes.csv`):

| | coding | web | science | customer service |
|---|---|---|---|---|
| All sources | **3.16** [2.32, 4.00] | 1.89 [0.86, 2.93] | 1.66 [0.69, 2.62] | 0.95 [−0.43, 2.32] |
| §6 dedicated | 3.90 [2.90, 4.90] | 2.39 [1.34, 3.45] | 1.86 [0.86, 2.87] | 1.06 [−0.42, 2.54] |

Pairwise differences in slope (logits per year, Tukey-adjusted over the 4 domains, Tukey 95 % CI; `emtrends` + `pairs`;
`results/expanded{,_dedicated}/part1/domain_slope_contrasts_tukey.csv`):

| Contrast | All sources | p | §6 dedicated | p |
|---|---|---|---|---|
| coding − customer service | 2.22 [0.29, 4.14] | **0.017** | 2.84 [0.79, 4.89] | **0.002** |
| coding − science | 1.51 [0.11, 2.90] | **0.029** | 2.04 [0.59, 3.48] | **0.002** |
| coding − web | 1.27 [−0.31, 2.85] | 0.165 | 1.51 [0.03, 2.98] | **0.043** |
| customer service − science | −0.71 [−2.66, 1.24] | 0.79 | −0.80 [−2.80, 1.20] | 0.73 |
| customer service − web | −0.95 [−2.89, 0.99] | 0.59 | −1.33 [−3.35, 0.69] | 0.33 |
| science − web | −0.24 [−1.76, 1.28] | 0.98 | −0.53 [−2.00, 0.94] | 0.79 |

![Release-date effect by domain](results/expanded/figures/domain_slope_effect.png)

* **Every slope is flatter.** The new runs extend the release range back to November 2023: coding now has 49 models from 2023-11-06 (§6: 37 from 2024-06-20).
  The ordering and the interaction test are unchanged.
* **The interaction is coding vs customer service and science.** Coding is still steeper than both (p = 0.017, 0.029), but no longer
  significantly steeper than web (p = 0.165; §6: 0.043). The three non-coding domains still do not differ.
* **Provider is supported again** (p = 0.007), mostly through the two new levels: Meta −2.36 (SE 0.66; Llama 4 Maverick and Llama 3.x) and ByteDance −1.19 (0.57), and DeepSeek at −0.88 (0.40; §6 −0.58, n.s.).
  The §6 conclusion "with release date well identified, provider adds nothing" therefore depended on which providers were in the data. Older open-weight models
  from Meta, ByteDance and DeepSeek do worse than their release dates predict.
* **Generalist × release (R/16, exploratory).** Adding `release_years_z:generalist` gives LRT p = 0.058 (§6: 0.17), with a steeper slope for generalist harnesses. It is still not supported at 0.05.
* **Benchmarks** (centred; figure `results/expanded/figures/benchmark_difficulty.png`). The ordering is as in §6: SciCode hardest (+5.6), τ² telecom easiest (−3.0).
  * SWE-bench Verified Mini is now 1.3 logits harder than full Verified (+0.87 vs −0.45; §6 gap 0.9). The many 2024–25 Verified submissions widen this harness / source gap.
  * SWE-bench Lite sits at −0.34 [−2.7, 2.0] (3 runs).
  * The τ² intervals roughly double (SE 1.5–1.6 vs 0.85); the point estimates barely move. The τ² benchmarks have a single scaffold, so their effects are
    confounded with that scaffold's random effect and with the customer-service slope. Why this grew with the added (coding-only) data was not diagnosed.
* **Pairwise benchmark contrasts** (`R/24`, `results/expanded/part1/contrasts_benchmark_tukey.csv`; Tukey-adjusted over 136 pairs, logit scale, as Part 1's `R/03`).
  Evaluated at the mean release date (2025-07-08): contrasts between benchmarks of different domains depend on that date through the domain slopes.
  **31 of 136 are significant** (p < 0.05). Each row lists the benchmarks the row benchmark is harder than (logit difference, Tukey p).
  **Bold** marks the 9 contrasts that were also significant in Part 1 (of its 28 pairs among the 8 HAL benchmarks). All 9 remain significant.

  | Harder benchmark | Significantly harder than |
  |---|---|
  | SciCode | **GAIA** 7.3 (7e-11), **Online Mind2Web** 6.1 (2e-9), **USACO** 5.9 (1e-7), **TAU-bench Airline** 5.9 (4e-7), **CORE-Bench Hard** 5.0 (1e-5), **SWE-bench Verified Mini** 4.7 (3e-5), **ScienceAgentBench** 3.8 (0.007); CORE v1.1 8.2 (4e-13), SWE-bench Verified 6.0 (1e-10), τ² telecom 8.6 (9e-7), τ² airline 7.6 (9e-5), τ² retail 7.0 (3e-4), OSWorld-Verified 4.7 (4e-4), Terminal-Bench 2.0 3.8 (0.002), SWE-bench Lite 5.9 (0.005). Every benchmark except MLE-bench |
  | ScienceAgentBench | **GAIA** 3.5 (7e-11); CORE v1.1 4.5 (2e-6), SWE-bench Verified 2.3 (0.021), TAU-bench Airline 2.1 (0.013; Part 1 p = 0.17), Online Mind2Web 2.3 (0.041; Part 1 p = 0.69) |
  | Terminal-Bench 2.0 | CORE v1.1 4.4 (5e-10), GAIA 3.5 (3e-5), SWE-bench Verified 2.2 (5e-4), Online Mind2Web 2.3 (0.011), τ² telecom 4.8 (0.031) |
  | CORE-Bench Hard | **GAIA** 2.3 (0.002); CORE v1.1 3.2 (0.002) |
  | SWE-bench Verified Mini | GAIA 2.6 (3e-9; Part 1 p = 0.13); CORE v1.1 3.5 (7e-5) |
  | OSWorld-Verified | CORE v1.1 3.5 (0.008) |
  | τ² retail | τ² telecom 1.7 (0.006) |

  * Three Part 1 pairs become significant only with the added data: GAIA vs SWE-bench Verified Mini, and ScienceAgentBench vs TAU-bench Airline and vs Online Mind2Web.
  * The pattern is SciCode below everything else (except MLE-bench: 5 runs, SE 1.0), then a hard tier of ScienceAgentBench and Terminal-Bench 2.0.
    At the easy end, CORE v1.1 and GAIA separate from several benchmarks; τ² telecom has the highest mean but, with SE 1.3, separates only from SciCode, Terminal-Bench 2.0 and τ² retail.
    CORE-Bench Hard and its v1.1 rerun differ by 3.2 logits, a version / grading effect.
* **Scaffolds** (`results/expanded/figures/scaffold_ability.png`).
  * Multi-SWE-bench's three modified agents spread widely: MSWE-agent −1.40, MopenHands −0.73, MagentLess +0.47.
  * The 2024 SWE-agent (+0.99) matches HAL's SWE-Agent (+0.96).
  * HAL Generalist (−1.21) and HF Open Deep Research (−1.88) are still near the bottom.

### 7.2 Comparison with Part 1 (`R/15`)

* **The pattern of §6.2 holds.** Against Part 1 `c028`:
  * Task difficulties correlate 0.98 (1,034 shared HAL tasks), run effects 0.95, model × scaffold 0.90, model × benchmark 0.86.
  * HAL-benchmark marginal means correlate 0.98, and model ability for the 15 Part 1 models 0.90 (Spearman 0.87).
* **Model ranking.** gpt-oss-120b falls from 3rd to 10th (§6: 9th). DeepSeek-V3.1 is 5th (§6: 4th). The other models move by ≤ 2 places.
* **Fixed-only fit of the HAL runs.** It is slightly worse than in §6: 14.95 vs 14.69 pp. GAIA is 30.2, Online Mind2Web 19.4 and TAU 18.5 pp.
  The covariate part now spans 17 benchmarks and 2023–2026 models.
* **Relative to §6, the added data changes three conclusions.** Provider matters again. The model × benchmark interaction weakens (SD 0.26, p = 0.057). The release slopes flatten by 10–20 %.
  Task-level structure, scaffold abilities, the null effort / reasoning / generalist effects and the fit quality do not change.

### 7.3 Ruan et al. PCA on the simulated, noiseless matrix (`R/17`)

The method is §6.3's, unchanged, on 62 models × 17 benchmarks. Only 18.7 % of cells are observed (§6: 21.6 %). PC shares are in %, with the median [95 % range] over 500 draws.

| Matrix (Ruan preprocessing) | All sources: PC1 | PC1–3 | §6 dedicated: PC1 | PC1–3 |
|---|---|---|---|---|
| Plug-in | 95.5 | 99.7 | 95.7 | 99.6 |
| **Posterior draws (primary)** | **92.3** | **97.7** [96.8–98.3] | 90.3 | 96.4 [94.6–97.4] |
| One simulated run per cell (noisy) | 83.9 | 90.6 [87.6–93.3] | 81.5 | 89.3 [85.2–92.2] |
| Columns permuted (null) | 16.7 | 41.3 | 17.7 | 45.6 |
| Empirical, observed cells, Ruan-imputed | 94.9 | 97.6 | 92.3 | 96.6 |
| Posterior draws, models on ≥ 3 benchmarks | 92.0 | 97.1 | 89.7 | 95.6 |
| Posterior draws, standardised columns | 88.1 | 96.9 | 85.6 | 94.9 |

![Variance explained by the top PCs](results/ruan_pca/figures/top_pcs.png)

![Principal-component shares, all sources](results/ruan_pca/figures/pc_shares_expanded.png)

* **The noiseless matrix is slightly more low-dimensional than in §6**: 97.7 % at 3 PCs, which matches Ruan's ≈ 97 %. PC1 is 92 %, against Ruan's ≈ 80 %.
  This follows from the fit: the model × benchmark interaction, the only model-specific structure beyond the shared time trend, shrank (SD 0.32 → 0.26), and the time trend spans more models.
* **Per-run noise.** It still costs about 7 pp at 3 PCs (90.6 % noisy).
* **The §6.3 caveats apply unchanged.** The share is implied by the model class, and most cells are model-filled.

### 7.4 Part 2 cell holdout (`R/18`, `R/19`)

The design is §6.4's, unchanged (formula `c023`; 10 / 25 / 50 % of cells; 20 repetitions each; seeds 1–60), now on **389 cells / 401 runs**.
* All 60 refits converged with the default optimizer.
* 0 / 3 / 9 refits are singular.
* Coverage redraws: 0 / 3 / 15 in total over the 20 splits.

**Averages over the 20 repetitions** (refit run MAE ± SD across repetitions; §6.4 values in brackets)

| Held out | Refit run MAE (pp) | Full-model | Benchmark mean | Additive | Model × benchmark mean | Refit AUC |
|---|---|---|---|---|---|---|
| 10 % (39 cells, 40 runs) | **7.32** ± 1.18 [6.89] | 0.91 | 14.02 [11.36] | 9.91 [9.21] | 10.65 [10.03] | 0.896 [0.900] |
| 25 % (97 cells, 100 runs) | **7.98** ± 0.74 [7.31] | 1.00 | 13.28 [11.29] | 10.21 [9.42] | 11.12 [10.16] | 0.893 [0.896] |
| 50 % (194 cells, 200 runs) | **8.68** ± 0.69 [8.53] | 0.97 | 13.48 [11.78] | 10.92 [10.22] | 11.41 [10.79] | 0.884 [0.881] |

* **Refit error rises by 0.2–0.7 pp, and every baseline rises more.** The refit's gain over the additive model is 2.6 / 2.2 / 2.2 pp (§6.4: 2.3 / 2.1 / 1.7),
  and its gain over the benchmark mean is 4.8–6.7 pp (§6.4: 3.2–4.5).
* **The rise is concentrated in SWE-bench Verified** (refit 8.9 pp vs 6.7 in §6.4). The 45 new SWE-bench runs (2 % to 53 % resolved, models from 2023-11 to 2025-04, 8 new scaffolds) sit far below
  the 2025–26 submissions of sources C and D (mostly 60–80 %), so the benchmark mean there is a poor guess (20.8 pp vs 8.7). The refit cuts that error by more than half.
  The other benchmarks are within about 1 pp of §6.4, except MLE-bench, which improves (5.8 vs 9.0).
  OSWorld-Verified is still the worst (21.5 pp, no better than the additive baseline).
  SWE-bench Lite (3 runs, 37 held-out predictions) is 12.8 pp, worse than its benchmark mean (11.4).
* **By origin** (pooled over the held-out runs of all splits): HAL paper runs 6.45 / 6.86 / 7.86 pp (§6.4: 6.54 / 7.14 / 8.06); other sources 7.99 / 8.84 / 9.29 (7.19 / 7.48 / 8.99).
* **Head-to-head with Part 2 on the HAL runs** (`R/19`, the §6.4 statistic; mean over splits, t 95 % CI; Welch difference):

  | Held out | Part 2 (HAL-only, `c028`) | All sources, HAL runs only | Difference [95 % CI], p | §6.4 difference |
  |---|---|---|---|---|
  | 10 % | 7.10 [6.17, 8.02] | **6.49** [5.65, 7.32] | −0.61 [−1.82, 0.59], 0.31 | −0.59 |
  | 25 % | 7.07 [6.58, 7.56] | **6.86** [6.52, 7.20] | −0.21 [−0.79, 0.37], 0.47 | +0.05 |
  | 50 % | 8.36 [7.86, 8.87] | **7.86** [7.53, 8.20] | −0.50 [−1.08, 0.09], 0.095 | −0.30 |

  * Adding the incidental sources moves the HAL-run error slightly further below Part 2's at every fraction. No difference is significant.
  * As in §6.4, the baselines fitted on the pooled data are worse on HAL runs (additive +0.6 pp at 25 % and 50 %, p = 0.14 / 0.03). The refit's advantage over them therefore grows.
* **Outputs:** `results/expanded/part2/`, compared with `results/expanded_dedicated/part2/`.

### 7.5 Part 2c holdout-fraction curve (`R/20`)

The design is §4d's, unchanged, on **389 cells / 401 runs**: 11 fractions, the same repetition counts and seeds, formula `c023`, and §7.4's predictors.
* **Splits.** 600, plus 20 from the pre-registered top-up rule at 90 % (SE 1.41 pp > 0.35, so the repetitions were doubled once with seeds from 3601).
  * After the top-up the SE at 90 % is 0.85 pp. The rule allows only one doubling. Every other fraction has SE ≤ 0.27 pp.
  * The 10 / 25 / 50 % rows reuse §7.4's 60 fits, and reproduce them exactly (360 of 360 metric rows).
* **Fits.** All 620 refits succeeded. Only 4 needed a fallback (bobyqa, all at 90 %).
* **Coverage redraws.** The training cells must cover every level of the fixed effects. That took 24 / 70 redraws on average at 75 / 80 %, and about 43,000 at 90 %: at 90 % only 39 training cells must cover 17 benchmarks and every provider and effort level.
  The 90 % splits are therefore strongly conditioned and not representative random splits.
* **Noise floor.** It is model-based, as in §4d, and is **4.5 pp** on all runs (2.3 pp from task coin flips alone); 4.9 pp on HAL runs.
  The expanded data has 19 replicate-run pairs (in 8 cells). They differ by 3.3 pp on average, consistent with the model-based floor.

**Results** (run-accuracy MAE in pp, mean over splits [95 % CI]; `results/expanded/tables/holdout_curve.md`, `results/expanded/part2_curve/`). The HAL-only curve of §4d is in the last column.

| Held out (cells) | Splits | GLMER refit | Additive | Benchmark mean | Same model × benchmark | Grand mean | Refit AUC | §4d refit (HAL only) |
|---|---|---|---|---|---|---|---|---|
| 1 % (4) | 240 | **6.59** [6.16, 7.03] | 9.77 | 12.85 | 10.69 | 21.5 | 0.890 | 6.62 |
| 5 % (19) | 120 | **6.86** [6.53, 7.18] | 9.88 | 13.26 | 10.64 | 22.2 | 0.897 | 6.55 |
| 10 % (39) | 60 | **7.07** [6.76, 7.38] | 9.89 | 13.38 | 10.68 | 21.9 | 0.898 | 6.67 |
| 20 % (78) | 30 | **7.36** [7.05, 7.68] | 10.26 | 13.21 | 10.71 | 22.7 | 0.901 | 6.92 |
| 25 % (97) | 30 | **7.75** [7.45, 8.04] | 10.27 | 13.16 | 11.06 | 22.2 | 0.894 | 7.23 |
| 40 % (156) | 20 | **7.86** [7.63, 8.09] | 10.30 | 13.19 | 11.03 | 22.3 | 0.893 | 7.61 |
| 50 % (194) | 20 | **8.68** [8.36, 9.00] | 10.92 | 13.48 | 11.41 | 21.9 | 0.884 | 8.36 |
| 60 % (233) | 20 | **9.12** [8.75, 9.48] | 11.62 | 13.42 | 12.03 | 21.9 | 0.878 | 9.39 |
| 75 % (292) | 20 | **11.32** [11.03, 11.61] | 13.20 | 13.76 | 13.35 | 21.9 | 0.858 | 11.81 |
| 80 % (311) | 20 | **12.65** [12.08, 13.21] | 14.20 | 14.04 | 14.22 | 22.1 | 0.843 | 13.90 |
| 90 % (350) | 40 | 23.24 [21.52, 24.96] | 18.51 | **15.13** | 18.50 | 22.1 | 0.736 | 30.18 |

![Cell-holdout error vs holdout fraction, expanded data](results/expanded/figures/holdout_curve_mae.png)

**HAL runs only** (`R/20`'s head-to-head with §4d, as in §7.4; Welch difference of the split means):

| Held out | Expanded fit, HAL runs | §4d HAL-only fit | Difference [95 % CI], p |
|---|---|---|---|
| 1 % | 5.63 [5.03, 6.23] | 6.62 | −0.99 [−1.78, −0.21], 0.014 |
| 5 % | 6.00 [5.68, 6.33] | 6.55 | −0.54 [−1.01, −0.08], 0.022 |
| 10 % | 6.24 [5.84, 6.63] | 6.67 | −0.43 [−1.00, 0.14], 0.13 |
| 20 % | 6.84 [6.50, 7.18] | 6.92 | −0.08 [−0.50, 0.34], 0.72 |
| 25 % | 6.73 [6.42, 7.05] | 7.23 | −0.49 [−1.03, 0.04], 0.069 |
| 40 % | 7.17 [6.89, 7.45] | 7.61 | −0.44 [−0.87, −0.02], 0.043 |
| 50 % | 7.86 [7.53, 8.20] | 8.36 | −0.50 [−1.08, 0.09], 0.095 |
| 60 % | 8.30 [7.97, 8.63] | 9.39 | −1.09 [−1.66, −0.52], < 0.001 |
| 75 % | 10.19 [9.75, 10.63] | 11.81 | −1.63 [−2.44, −0.81], < 0.001 |
| 80 % | 11.67 [10.96, 12.37] | 13.90 | −2.23 [−3.47, −1.00], < 0.001 |
| 90 % | 23.01 [21.03, 24.99] | 30.18 | −7.17 [−10.94, −3.40], < 0.001 |

![Held-out HAL runs: HAL-only vs expanded training data](results/expanded/figures/holdout_curve_hal_runs.png)

**Interpretation.**
1. **The curve keeps the shape of §4d and extends further.** The refit degrades smoothly from 6.6 pp at 1 % to 9.1 pp at 60 %.
   * Unlike the HAL-only curve, it still beats every baseline at 75 % and 80 %, with non-overlapping CIs. At 80 % it scores 12.7 [12.1, 13.2] against 14.0 [13.7, 14.4] for the benchmark mean.
   * It breaks down only at 90 % (23.2 pp; it beats the benchmark mean in 1 of 40 splits). At that point 39 training cells remain for the formula's 35 fixed coefficients.
   * The breakdown point moved because what matters is the number of training cells per fixed coefficient, not the fraction held out. At 80 %, the expanded training set has 78 cells for 35 coefficients; §4d's had 34 for 20.
2. **The overall error is about the same as §4d's at low fractions** (6.6–7.1 pp at 1–10 %, against 6.6–6.7).
   * This is on harder data. The baselines are 2–3 pp worse than on HAL alone (benchmark mean 12.9–13.5 against 10.4–10.8), because the expanded runs vary much more within a benchmark.
   * So the refit's advantage over the best baseline is larger here: 3.2 pp at 1 % and 2.2 pp at 50 % (§4d: 3.2 and 1.3).
3. **On the HAL runs, the expanded fit is better than the HAL-only fit at every fraction.**
   * The gain is 0.4–1.0 pp at 1–50 % (significant at 1, 5 and 40 %), and grows to 1.1–2.2 pp at 60–80 %.
   * The data added from other sources helps predict HAL's own held-out runs. At high fractions this is mostly because more training cells remain.
4. **Relation to the noise floor.** The refit is within about 2.1 pp of the 4.5 pp floor at 1 %. Removing the floor in quadrature (as in §4d) leaves about 4.8 pp of systematic error at 1 %, rising to 7.4 pp at 50 %.
5. **Against the dedicated-sources-only curve (§6.5).** Only the 1 % fraction was computed there: 6.24 [5.78, 6.70] pp, against 6.59 [6.16, 7.03] here.
   The 0.35 pp gap is the same direction and size as in the cell holdout (§7.4): the incidental-source runs are harder to predict, and the HAL runs are predicted better.
6. **Caveats.**
   * At ≥ 75 % the coverage conditioning is strong; at 90 % it is extreme. Those splits are easier than random splits would be, and they over-represent configurations whose levels are common.
   * The HAL-run comparison at 60 / 80 / 90 % pairs 20 expanded splits with §4d's 40.

## 8. Limitations
* **Selection on all the data.** The formula was chosen on the full paper data, so the Part 2 holdout reuses a design selected with the held-out cells present. The user specified this. The effect is small because only 64 candidates were compared.
* **Post-fit design changes.** PF-2 (after the statistical audit) and PF-3 (a user decision on heredity and keep-it-maximal) changed the random structure and selection rule after results were seen.
  * Each was logged in DESIGN.md before its own results were inspected.
  * The pre-registered `c027` results are kept in git history (§2).
* **Model ability rests on few models.** With 15 models, `(1|model)` is estimated at zero once the covariates and model × benchmark / model × scaffold terms are present. Ability for a new model therefore extrapolates provider + reasoning + release date, which gives 10.7 pp MAE out of time.
* **Missing benchmarks and labels.**
  * AssistantBench is excluded: its per-task partial-credit scores cannot be aligned to task ids.
  * For Extension 3, LLM-judge labels exist for TAU-bench only.
* **Unmatched configurations.** Reasoning effort is assumed to mean the same thing across providers (prompt item 8). Claude runs with thinking off are coded `none`.
* **Run-level dependence** is now modelled by `(1|run)`. No valid run-level goodness-of-fit test is available for this crossed design (§3, DHARMa), so it rests on the AIC and LRT evidence.
* **Small-sample inference.** χ² p-values for model-level fixed effects (provider, release date) rest on 15 models and are optimistic.

## 9. Reproduction
```
conda env create -f environment.yml                        # fa26-hal (R 4.4.3, lme4 2.0.6, python 3.11)
python -I scripts/extract_hal_traces.py data/meta/hf_tree.json data/raw/hal_slim data/tmp_zips 12
HAL_REVISION=1bf4166d052cdd3445127e17c15139cbb5505ca5 HAL_ONLY=data/meta/paper_revision_files.txt \
  python -I scripts/extract_hal_traces.py data/meta/hf_tree.json data/raw/hal_slim_paperrev data/tmp_zips_rev 15
python -I scripts/build_task_table.py data/processed/extracted_runs.csv data/processed/extracted_tasks.csv.gz data/raw/hal_slim data/raw/hal_slim_paperrev
python -I scripts/build_analysis_table.py
./run_R.sh R/01_data_check.R
python -I scripts/extract_call_timing.py data/meta/timing_zips_main.txt data/raw/call_timing data/tmp_zips_timing 12
HAL_REVISION=1bf4166d052cdd3445127e17c15139cbb5505ca5 \
  python -I scripts/extract_call_timing.py data/meta/timing_zips_paperrev.txt data/raw/call_timing_paperrev data/tmp_zips_timing 8
mkdir -p data/raw/call_timing_all && cp data/raw/call_timing/*.csv.gz data/raw/call_timing_paperrev/*.csv.gz data/raw/call_timing_all/
python -I scripts/extract_call_timing.py --merge data/raw/call_timing_all data/processed/task_timing.csv.gz   # E2 outcome (DC-1)
./run_R.sh R/02_fit_candidates.R 70        # Part 1 selection (PF-3) -> fits/candidates/*.Rds, fits/selected_model.Rds
./run_R.sh R/03_report_selected.R 16 main  # Part 1 quality of fit
./run_R.sh R/26_part1_profile_re_sd.R      # Part 1 random-effect SD profile CIs (~10 min on 7 cores)
./run_R.sh R/04_holdout.R 60 main          # Part 2 (also: judge_both, judge_any, manual) -> fits/holdout/*
./run_R.sh R/10_task_holdout.R 60 main     # Part 2b task-level holdout -> fits/holdout_task/*
./run_R.sh R/12_holdout_curve.R 64; ./run_R.sh R/12_holdout_curve.R 60 "0.6:20,0.8:20,0.9:20"   # Part 2c (+ pre-registered SE top-up) -> fits/holdout_curve/*
./run_R.sh R/12_holdout_curve.R 64 "0.01:240"   # Part 2c 1 % fraction (added 2026-12-12; appends to results/part2_curve)
./run_R.sh R/05_post_paper.R               # out-of-time test
./run_R.sh R/06_runtime.R 64               # E2
./run_R.sh R/07_ap_features.R              # E1
./run_R.sh R/11_ap_interactions.R full; for k in cell task summary; do ./run_R.sh R/11_ap_interactions.R $k 46; done   # E1b
./run_R.sh R/08_judge_refit.R              # E3 (then 04_holdout.R with judge_* variants)
./run_R.sh R/09_latent_factors.R; python scripts/make_report_tables.py
./run_R.sh R/22_ruan_pca_empirical.R; ./run_R.sh R/23_ruan_pca_heldout.R; python -I scripts/make_ruan_pca_bar_figures.py   # E4, E4b and the PC-share bar plots (after R/17)
./run_R.sh R/27_ruan_pca_empirical_splits.R; python -I scripts/make_ruan_pca_cumulative_figure.py   # E4 harness/effort splits and the combined cumulative PC-share figure
# Expanded dataset (section 6); collectors read untrusted downloads with python -I, each source in its own data/expanded/raw/<dir>
python -I scripts/expanded/extract_hal_section_a.py data/expanded/raw/a_zips.txt data/expanded/raw/A_hal data/expanded/raw/A_tmp 8
for s in B_tbench C_swebench D_epoch E_tau2 F_osworld G_mlebench H_misc; do python -I scripts/expanded/collect_$s.py; done   # see each script's docstring for its download step
python -I scripts/expanded/build_expanded.py
./run_R.sh R/13_expanded_fit.R 64; ./run_R.sh R/14_expanded_report.R 24; ./run_R.sh R/15_expanded_compare.R
python scripts/make_benchmark_difficulty_figure.py --expanded
./run_R.sh R/17_ruan_pca_simulated.R 500; python scripts/make_ruan_pca_figure.py   # section 6.3
./run_R.sh R/18_expanded_holdout.R 60   # section 6.4 (~40 min on 60 cores)
./run_R.sh R/19_expanded_holdout_hal_subset.R   # section 6.4 head-to-head on HAL runs (seconds; reads saved predictions)
python scripts/make_figures.py; python scripts/make_task_holdout_figures.py; python -I scripts/make_holdout_curve_figure.py
# Section 6 (dedicated sources only): every expanded command above with EXP_VARIANT=dedicated (outputs *_dedicated); R/20 was stopped and salvaged:
EXP_VARIANT=dedicated ./run_R.sh R/20_expanded_holdout_curve.R 48 salvage
# Section 7 (all sources; EXP_VARIANT unset). Collectors need huggingface_hub, pyarrow, zstandard; D and F are rebuilt offline from the dedicated parts
for s in I_mswe I_swebench_repl I_openhands; do python -I scripts/expanded/collect_$s.py; done
python -I scripts/expanded/collect_D_epoch.py --from-dedicated; python -I scripts/expanded/collect_F_osworld.py --from-dedicated
python -I scripts/expanded/build_expanded.py      # also runs check_duplicates.py and writes corrections_applied.csv
./run_R.sh R/13_expanded_fit.R 64; ./run_R.sh R/14_expanded_report.R 24; ./run_R.sh R/15_expanded_compare.R; ./run_R.sh R/16_expanded_generalist_slope.R
./run_R.sh R/21_expanded_domain_slopes.R; ./run_R.sh R/24_expanded_benchmark_contrasts.R; ./run_R.sh R/25_expanded_profile_task_sd.R 6; ./run_R.sh R/17_ruan_pca_simulated.R 500
./run_R.sh R/18_expanded_holdout.R 60; ./run_R.sh R/19_expanded_holdout_hal_subset.R; ./run_R.sh R/20_expanded_holdout_curve.R 80; ./run_R.sh R/20_expanded_holdout_curve.R 20 0.9:20   # top-up
python scripts/make_benchmark_difficulty_figure.py --expanded; python scripts/make_scaffold_ability_figure.py [--by-domain]
python scripts/make_domain_slope_figures.py; python scripts/make_ruan_pca_figure.py; python -I scripts/make_holdout_curve_figure.py expanded
```
* **Fitted models.** All are saved as `.Rds` under `fits/`: 64 candidates, 240 cell-holdout refits (main + 3 judge variants), 60 task-holdout refits, 420 holdout-curve refits, the runtime and extension fits. `run_pf2.sh` reruns everything after Part 1 selection. The folder is gitignored because of its size, and the scripts regenerate it.
* **Determinism.** Seeds are fixed (cell-holdout seeds 1–60, task-holdout seeds 1001–1060, holdout-curve seeds 1–60 and 3001–3360, noise floor 4242, DHARMa 42, CV 1).
* **Threads.** `run_R.sh` forces single-threaded BLAS. Without it, OpenBLAS oversubscribed the server (see DESIGN.md).
