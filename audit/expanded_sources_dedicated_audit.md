# Provenance audit: hand-written values, expanded dataset (dedicated sources)

Scope: `expanded_dataset/dedicated_sources/runs.csv` (rows 1–236), `scripts/expanded/build_expanded.py`, the collectors, and the built tables `data/expanded_dedicated/*`.
The audit was read-only on the repo. Scratch scripts are in `/tmp/claude-1020/s/086811184609/scratchpad/work/`. The one download (HF datasets-server JSON) is in `/tmp/claude-1020/s/086811184609/scratchpad/dl_tb/`.
Fit set checked: 357 in_fit runs (174 HAL paper + 183 others).

## 0. Summary: discrepancies that change what enters the fit

| # | What | Where | Effect on fit | Recommended fix |
|---|---|---|---|---|
| D1 | τ² effort hand-coded `Unknown`, but every Sierra `submission.json` states `reasoning_effort` | runs.csv rows 130–153 (`effort` col); the build maps them to `default` | 12 in-fit runs have effort `default` where the source says **high**: rows 130–132 (Opus 4.5), 136–138 (GPT-5.2), 139–141 (Gemini 3 Pro), 142–144 (Gemini 3 Flash). 9 more say `enabled`: 133–135 (Sonnet 4.5), 145–147 (GLM-5), 151–153 (Qwen3.5). Rows 148–150 (Qwen3-Max-Thinking-Preview) state no effort | Set `effort=high` for rows 130–132, 136–144. Set `effort=enabled` for 133–135, 145–147, 151–153, and decide in `canon_effort` (build_expanded.py:95–103) what `enabled` maps to. It now falls to `default`. Thinking on with no budget, as in the Sonnet / GLM / Qwen "think" runs, is closer to how HAL labelled thinking. Keep `Unknown` for 148–150 |
| D2 | τ² infrastructure-error simulations are dropped from the outcome. REPORT §6 says the τ² headline is "24 exact", but that check (collect_E_tau2.py) counts missing rewards as 0, while the build (build_expanded.py:206, `tk[tk.score.notna()]`) drops them | E collector / build | Outcomes of in-fit runs differ from the published pass^1: row 147 GLM-5 telecom **98.02 vs 86.84** (52 of 456 sims are `infrastructure_error`); row 140 Gemini 3 Pro retail 79.36 vs 75.88 (20); row 139 airline 81.73 vs 80.50 (3); row 141 telecom 91.41 vs 91.01 (2); row 146 GLM-5 retail 74.34 vs 73.68 (4) | This is a decision. Either (a) keep the drop (an infrastructure error is not an agent outcome; it matches the treatment of Epoch errored samples in D) and correct REPORT §6 and the DESIGN outcome rule to say so, or (b) score them 0 as Sierra does. Under either choice the REPORT "24 exact" claim is wrong for 5 runs. I would keep (a) but document it |
| D3 | Row 97 `Terminus 2__GPT-OSS-120B`: every trial appears twice in the HF dataset, once with `trial_id` and once with an empty `trial_id` but the same `trial_name`, tokens and duration (checked via the datasets-server `/filter` API: 925 rows) | collect_B_tbench.py (no dedup) | n_attempts 925 (≈10.4/task) instead of 463 (5.2/task), so this run has double binomial weight. Accuracy barely changes (19.24 → 19.22; leaderboard 18.7) | In collect_B_tbench.py, after filtering `sub`, drop duplicates on `trial_name` (keep the row with non-empty `trial_id`). No other B run has duplicates (checked on task × latency × score) |
| D4 | Canonical `gpt-4o` takes HAL's release date **2024-11-20** (`gpt-4o-2024-11-20`), but its non-HAL in-fit runs used older checkpoints | build_expanded.py:19 (HAL meta) + canon_model | 5 in-fit runs: row 166 MLE-bench AIDE (`gpt-4o-2024-08-06`, eval 2024-10-08, i.e. *before* the assigned release date); rows 198, 199, 201 Online-Mind2Web (`gpt-4o-2024-08-06`); row 235 τ-bench authors (2024, the May/Aug model) | Split it the way `claude-3.5-sonnet` is split. Map `gpt-4o` with checkpoint 2024-08-06 (rows 166, 198, 199, 201) to a new id `gpt-4o-2024-08-06`: ("2024-08-06", "OpenAI", False, E) (Epoch "GPT-4o (Aug 2024)"). Row 235 to `gpt-4o-2024-08-06` too, or `gpt-4o-2024-05-13`: ("2024-05-13", …) (Epoch "GPT-4o"), if the τ-bench trajectories are the May model (unverified). Keep `gpt-4o` = 2024-11-20 for HAL and AgentRewardBench (row 206, `gpt-4o-2024-11-20`) |
| D5 | `qwen3.6-plus` uses proxy "Epoch Qwen3.6 27B" 2026-04-22, but Epoch `all_ai_models.csv` has the exact model **"Qwen 3.6 Plus" 2026-04-01** | build_expanded.py:37 | Release covariate of row 129 (in fit) is off by 21 days | `"qwen3.6-plus": ("2026-04-01", "Alibaba", True, E)` |
| D6 | `qwen3.6-max-preview` uses proxy 2026-04-22. Epoch's benchmarks.csv (raw D_epoch, the row-124 run) gives Publication date **2026-04-20**, and epoch.ai/models/qwen-3-6-max-preview and Vercel say 2026-04-20 (web-checked) | build_expanded.py:38 | Row 124 (in fit), 2 days | `"qwen3.6-max-preview": ("2026-04-20", "Alibaba", True, "Epoch benchmarks.csv / epoch.ai model page")` |
| D7 | `autoglm` proxy "Epoch AutoGLM Rumination 2025-04-01" is a different product (a deep-research model). The OSWorld AutoGLM runs (46.3 / 47.4 %) fit AutoGLM-OS-9B (ComputerRL, arXiv 2508.14040, 2025-08-19; 48.1 % on OSWorld) | build_expanded.py:35 | Rows 158–159 (in fit), about 4.5 months | Recommend `("2025-08-19", "Zhipu", False, "proxy: AutoGLM-OS / ComputerRL arXiv 2508.14040")`. That the zips are AutoGLM-OS-9B is inferred from the score, not confirmed |
| D8 | `holo3-35b-a3b` proxy 2026-03-30 (run-id date). The public release is **2026-03-31** (H Company / HF / press, web-checked) | build_expanded.py:41 | Row 164, 1 day | `("2026-03-31", "H Company", False, "H Company Holo3 release")`. The reasoning flag is also uncertain: Holo3 is fine-tuned from Qwen3.5-35B-A3B, a hybrid-thinking model. Unverified |
| D9 | Row 142 Gemini 3 Flash τ² airline: the per-task file gives 67.0 vs the submission headline 82.5. It is already flagged in REPORT, but the run is **in the fit** | E collector | 15.5 pp outcome mismatch for an in-fit run | Exclude it (exclusion reason "per-task file does not match published run"), or keep it with an explicit sensitivity note. At present it is only annotated (`reported_pass1_mismatch`) |
| D10 | Effort of CORE v1.1 Opus 4.6 "baseline" runs is coded inconsistently: row 210 (Claude Code `…opus_4_6_baseline`) = `adaptive` → default, but row 230 (OpenCode `…opus_4_6_baseline`) = `none` and row 227 (CORE-Agent `…opus_4_6_max_steps_200`) = `none`. Neither agent_id nor `efficiency_per_agent.csv` states an effort | runs.csv rows 227, 230 | effort `none` vs `default` for 2 in-fit runs | Unverifiable from data. Code rows 227 and 230 `Unknown` (→ default) like row 210, unless the paper states thinking was off. Row 226 (Opus 4.5 CORE-Agent) is already `Unknown` |

Lower priority (no fit change, or annotation only):
* `collect_H_misc.py` ABP annotation: `impossible=1 if human_eval == "0"`. In the vendor sheet, "2" marks impossible tasks (15 rows, incl. `success=impossible`) and "0" marks failures (27). Fix: `== "2"`. Scores are unaffected: 258/300 = 86.00 and 258/285 = 90.53, which reproduces the vendor number and the REPORT explanation.
* MLE-bench `trials_per_task` (runs.csv 165–168: 16 / 36 / 3 / 3; 169 blank) vs collected attempts per competition: 20.7 / 38.8 / 3.3 / 5.0 / 5.0. The collector pools every run group mapped to the experiment, including the 2024-10-04 top-up groups for 4 competitions. The headline is within 0.3 pp. Either update runs.csv `trials_per_task` to "variable (19–21)" etc., or restrict to the paper's seeds. The binomial n is larger than the paper's.
* runs.csv `reported_acc_pct` is blank for all τ² rows (130–153) and OSWorld rows (155–164). Fill τ² from submission.json `pass_1`: 130 84.0, 131 79.61, 132 92.32, 133 72.0, 134 72.37, 135 84.87, 136 83.0, 137 81.58, 138 89.69, 139 80.5, 140 75.88, 141 91.01, 142 82.5, 143 76.75, 144 91.23, 145 82.5, 146 73.68, 147 86.84, 148 71.0, 149 75.44, 150 95.83, 151 81.5, 152 84.43, 153 97.81. Telecom `n_tasks` (rows 132, 135, …, 153) is blank; collected 114.
* runs.csv `n_tasks` "~484" for D rows (122–129): collected 484 (GLM-5: 462 scored; errored samples are unscored, as Epoch does).
* Row 47 `total_cost_usd` 99.23 vs 0 in the HAL file (OpenRouter run). Cost is not modelled.

## 1(a). reported_acc_pct vs obs_acc_pct (225 non-HAL-paper rows; HAL paper runs all within 0.5)

Runs with |obs − reported| > 0.5 pp:

| row | run | reported | obs | diff | in_fit | explanation |
|---|---|---|---|---|---|---|
| 46 | AssistantBench Browser-Use Sonnet 4.5 (none) | 7.09 | 3.03 | −4.06 | no | HAL headline is the mean partial score; obs is binary success. Excluded (AssistantBench) |
| 47 | same, high | 11.80 | 6.06 | −5.74 | no | same |
| 85 | Terminus 2 / GPT-5-Codex | 43.4 | 44.16 | +0.76 | yes | HF trajectories ≠ leaderboard trial set (REPORT: "within 2.3 pp") |
| 87 | OpenHands / GPT-5 | 41.5 | 43.82 | +2.32 | yes | same (TB paper row) |
| 88 | OpenHands / Sonnet 4.5 | 40.3 | 42.44 | +2.14 | yes | same |
| 89 | Claude Code / Sonnet 4.5 | 40.1 | 39.59 | −0.51 | yes | same |
| 97 | Terminus 2 / GPT-OSS-120B | 18.7 | 19.24 | +0.54 | yes | duplicated trials (D3); 19.22 after dedup |
| 108 | mini-SWE-agent v2 / Gemini 3 Pro | 69.6 | 70.60 | +1.00 | yes | per_instance file broken, S3 reports used (documented in REPORT) |
| 203 | ABP / Opus 4.6 | 90.53 | 86.00 | −4.53 | yes | vendor excludes 15 impossible tasks (documented) |
| 205 | ARB GenericAgent / Claude 3.7 | 11.1 | 9.09 | −2.01 | no | paper uses 27 tasks (documented); excluded |
| 207 | ARB GenericAgent / Llama 3.3 | 3.7 | 6.06 | +2.36 | no | same |

There is no reported value for rows 130–153 (τ², filled above from submission.json; the 5 that differ are in D2, row 142 in D9) or rows 155–164 (OSWorld; unverifiable, see §2). Row 163 is excluded (multi-model).
`n_tasks` agrees wherever it is numeric. `trials_per_task` agrees except: B runs 4.90–4.99 attempts/task (a few missing trials; fine); row 97 (D3); τ² Gemini 3 Pro / GLM-5 rows < 4 (D2); MLE-bench (above); CORE v1.1 rows 209–234 say "1–5 (rep_idx)" but each agent_id has 1 attempt/task in `main39` (OK).

## 1(b). runs.csv descriptive fields vs raw sources

* **Section A** (vs `data/processed/runs.csv` + `extracted_runs.csv`, i.e. the decrypted HAL metadata). The build uses HAL's own labels for every HAL zip, so these runs.csv values do not reach the fit. Differences: rows 40–41 model `deepseek-r1` vs HAL `deepseek-r1-0528` (HAL correct; paper runs); rows 1–4, 18 effort `Unknown` vs HAL `none`; row 59 "none (HAL labels 'High')" while the file arg is `reasoning_effort=high` (HAL/build `high` is correct); `eval_datetime` 1–2 days earlier than the HAL file date for rows 1, 17, 25, 26, 30, 34, 37–39, 44. Acc and n_tasks match HAL exactly (A: 48/48).
* **Section C** (vs `metadata.yaml` of each folder in `collect_C_swebench.py` FOLDER). The folder map is consistent with model, version and effort for all 22 rows. The `reasoning_effort` in metadata matches runs.csv effort (rows 100, 101, 103, 106–108, 110–112, 114, 115). Minor: row 117 effort `Unknown` vs metadata `medium` (both → default); row 117 eval_datetime 2025-11-24 vs folder 20251215.
* **Section D** (vs Epoch `benchmarks.csv`). The model ids and `_max` / `_high` suffixes match rows 122, 123 and 126. Qwen rows are "(thinking)" variants, consistent with reasoning True.
* **Section E**: see D1 (effort). Model ↔ DIR map in `collect_E_tau2.py` is consistent with `model_name` in each submission.json. `eval_datetime` is blank in runs.csv for 130–153; submission `methodology.evaluation_date` gives 2026-05-05 (Opus 4.5, GPT-5.2), 2026-02-24 (Sonnet 4.5), 2026-03-02 (Gemini), 2026-02-27 (GLM-5, Qwen3.5), 2025-10-30 (Qwen3-Max).
* **Section B**: the HF model strings carry no effort (checked via datasets-server statistics), so `Unknown` is correct. `eval_datetime` is the model date, and runs.csv flags this itself.
* **Section H**: H2 column map and H5 agent_ids are consistent with runs.csv models. For effort see D10.

## 1(c). MODELS dict (build_expanded.py:21–42) vs Epoch `all_ai_models.csv`

Exact Epoch match (CONFIRMED): claude-3.5-sonnet 2024-06-20; claude-opus-4.6 2026-02-05; claude-opus-4.7 2026-04-16; claude-opus-5 2026-07-24; gpt-4-turbo 2023-11-06 ("GPT-4 Turbo (Nov 2023)"); o1 2024-12-05; o1-preview 2024-09-12; gpt-5-mini / gpt-5-nano 2025-08-07; gpt-5-codex 2025-09-15; gpt-5.1 2025-11-13; gpt-5.1-codex 2025-11-12; gpt-5.1-codex-max 2025-11-19; gpt-5.2 2025-12-11; gpt-5.2-codex 2025-12-18; gpt-5.3-codex 2026-02-05; gpt-5.4 2026-03-05; gpt-5.5 2026-04-23; gemini-3-flash 2025-12-17; gemini-3.5-flash 2026-05-19; gemini-2.5-pro 2025-06-05 ("Jun 2025"); kimi-k2.5 2026-02-02; kimi-k2.6 2026-04-20; kimi-k3 2026-07-16; glm-5 2026-02-12; qwen3.5-397b-a17b 2026-02-15; qwen2.5-vl-72b 2025-02-19; minimax-m2 2025-10-27; llama-3.1-405b 2024-07-23; llama-3.3-70b 2024-12-06.
Non-Epoch labels that Epoch confirms anyway: `openai-cua` 2025-01-23 = Epoch "Computer-Using Agent (CUA)". `claude-3.5-sonnet-new` 2024-10-22 (Anthropic announcement, known date; CONFIRMED).

Proxies:
| entry | build value | judgement |
|---|---|---|
| autoglm | 2025-04-01 (Rumination) | wrong product → D7 |
| qwen3-max-thinking-preview | 2025-10-30 (tau2 submission date) | acceptable. The checkpoint is `qwen3-max-2025-10-30` (trajectory filenames); Artificial Analysis dates the preview 2025-11-03; Epoch has only the final Qwen3-Max-Thinking (2026-01-25). Keep |
| qwen3.6-plus | 2026-04-22 | exact Epoch entry exists → D5 |
| qwen3.6-max-preview | 2026-04-22 | Epoch benchmarks 2026-04-20 → D6 |
| gui-owl | 2025-08-21 (arXiv 2508.15144) | acceptable (paper date; not in Epoch) |
| holo3-35b-a3b | 2026-03-30 | public release 2026-03-31 → D8 |

Provider flags: all consistent with the model developers. Reasoning flags: consistent for all entries except the unverified `holo3-35b-a3b=False` (D8). `kimi-k2.5/2.6=True` assumes thinking mode, which none of the D/F sources states (UNVERIFIABLE). The HAL models keep model_meta.csv (not re-audited), except D4 (gpt-4o reused for older checkpoints).

## 1(d). GENERALIST and DOMAIN vs DESIGN.md

* DOMAIN (build_expanded.py:107–111): matches DESIGN exactly (Terminal-Bench, SWE-bench Verified, MLE-bench → coding; OSWorld → web; τ²/τ³ → customer_service; Part 1 benchmarks unchanged). CONFIRMED.
* GENERALIST (80–83): matches the DESIGN list (HAL Generalist, Claude Code, Codex CLI, OpenCode, Terminus 2, mini-SWE-agent v1/v2, Anthropic Computer Use + OpenAI Operator = the "3 computer-use reference agents" runs, and the general GAIA agents, all of which are H1 and not in the fit). CONFIRMED.
  Notes: runs.csv `scaffold_applicability` says "domain-specific (software)" for some Claude Code / Codex CLI / mini-SWE-agent rows, and the build overrides it, as DESIGN intends. OpenHands (3 in-fit runs) is coded non-generalist, which is consistent with DESIGN, though OpenHands is arguably general-purpose. HF Open Deep Research is non-generalist, consistent with runs.csv but arguably one of the "general GAIA agents". It has 15 in-fit runs (HAL), and Part 1 coded it the same way.

## 1(e). AssistantBench rows 46/47

The premise that the two runs.csv versions swap these rows is **not true** for the current files or for git history (e632faf, c422522, HEAD). In both dedicated and incidental runs.csv: row 46 = effort `none`, 7.09, cost 75.6; row 47 = effort `high`, 11.8, cost 99.23.
Raw evidence (`data/processed/extracted_runs.csv`, from the decrypted zips in `data/expanded/raw/A_hal/`):
* `…_claudesonnet4520250929_1759266550_UPLOAD.zip`: model `anthropic/claude-sonnet-4-5-20250929`, no reasoning_effort, average_score 0.07092, cost 75.60 → row 46.
* `…_claudesonnet45_high_1759427714_UPLOAD.zip`: `openrouter/anthropic/claude-sonnet-4.5`, reasoning_effort `high`, average_score 0.11801 → row 47.
Both runs.csv versions agree with the build mapping (46 → …1759266550, 47 → …high_1759427714). CONFIRMED. These runs are excluded anyway (AssistantBench).

## 2. Web checks

Checked: Qwen3.6-Max-Preview release (2026-04-20: Epoch model page, Vercel), Qwen3-Max-Thinking-Preview (≈2025-11-03, Artificial Analysis), Holo3 (2026-03-31, H Company / HF / press; fine-tuned from Qwen3.5), AutoGLM OSWorld (AutoGLM-OS-9B, ComputerRL arXiv 2508.14040, 2025-08-19). Also Terminal-Bench HF dataset via the datasets-server API (D3; model strings carry no effort).
Not web-checked; these rest on local raw files (which were checked): τ² effort and headlines (submission.json), Epoch dates (all_ai_models.csv / benchmarks.csv), SWE-bench metadata.
UNVERIFIABLE / remaining: OSWorld headlines (no runs.csv value; the leaderboard workbook was not fetched); Terminal-Bench leaderboard numbers (obs within 2.3 pp); effort of the B, D (kimi / glm / qwen), F and H5 rows 227 / 230; Holo3 and Kimi reasoning flags; the gpt-4o checkpoint of the τ-bench trajectories (row 235); whether the OSWorld autoglm zips are AutoGLM-OS-9B.
