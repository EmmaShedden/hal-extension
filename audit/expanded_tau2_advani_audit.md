# Audit: tau2-bench data (section E): leaderboard vs the Advani paper

Read-only audit. No repo files were changed. Scripts: /tmp/claude-1020/s/086811184609/scratchpad/scripts/ ; downloads: /tmp/claude-1020/s/086811184609/scratchpad/dl_tasks (current tau2-bench main task files), /tmp/claude-1020/s/086811184609/scratchpad/dl_s3 (S3 results.json indexes), /tmp/claude-1020/s/086811184609/scratchpad/dl_gh (GitHub commit API). Raw per-run output: /tmp/claude-1020/s/086811184609/scratchpad/inspect_out.txt

## 1. The paper

- **Laksh Advani (sole author), "From Confident Closing to Silent Failure: Characterizing False Success in LLM Agents", arXiv 2606.09863 v1 (2026-06-01). Accepted at the FAGEN@ICML2026 workshop.** It is the only Advani paper I found that uses tau2-bench. Other candidates I checked do not have Advani as an author: 2602.16666 (Rabanser et al., reliability), 2606.26158 (Nadgir et al., CORE-Bench, section H) and 2611.06803 (Johnson & Helm, "Task-Efficient Agent Evaluation Using Cached Traces", cited in section I). Nothing in runs.csv cites Advani.
- **Data:** 9,876 graded trajectories taken from the public Sierra tau2-bench leaderboard. It names 8 model families, the same 8 as our section E rows 130–153: Claude Opus 4.5, Claude Sonnet 4.5, GPT-5.2, Gemini 3 Pro, Gemini 3 Flash, GLM-5, Qwen3-Max-Thinking-Preview and Qwen3.5-397B-A17B. Domains are airline, retail and telecom.
- **Not reported:** submission dirs, commit or version, user simulator, task counts, trials, and per-model pass^1.
- **Filter:** the only one stated is "malformed message structures or missing rewards".
- **No code or data link.**
- **Table 1** (Total / TS (task success) / Failures): airline 1797 / 1404 / 393; retail 4029 / 3134 / 895; telecom 4050 / 3608 / 442.

### Exact reconciliation of the paper's Table 1

The paper's corpus is our 8 submissions plus `gpt-5-2-none_sierra_2026-02-26`, with infrastructure-error simulations (reward None) removed:

| domain | our 8 runs, infra dropped (n / successes) | + gpt-5-2-none (n / successes) | paper |
|---|---|---|---|
| airline | 1597 / 1243 | 1797 / 1404 | 1797 / 1404 |
| retail | 3624 / 2826 | 4029 / 3134 | 4029 / 3134 |
| telecom | 3594 / 3327 | 4050 / 3608 | 4050 / 3608 |

Every count matches. So the paper used the same files we use, including the stale Gemini 3 Flash airline file: its 134/200 successes are needed for the airline TS total of 1404. Dropping infrastructure errors is also exactly what our build does.

- **The paper also has a 9th run that we do not have:** GPT-5.2 at reasoning "none".
- **That run's S3 files are internally inconsistent.** Its submission.json pass^1 is 52.5 / 75.0 / 57.24. The S3 files give 80.5 / 67.54 / 61.62, and their airline and retail `agent_info.llm_args` say `reasoning_effort: medium` (telecom says `none`). Do not add it without resolving this.

## 2. Per-run comparison: leaderboard submission vs our collected data

All runs: user simulator gpt-5.2 (reasoning low) and tau2 1.0.1, except Qwen3-Max. All have 4 trials. Every file's task ids equal the current `base` split: airline 50, retail 114, telecom 114.

| model | dir | sub date | git_commit (air/ret/tel) | LB pass^1 air/ret/tel | file pass^1 (None=0) | our obs_acc (n_attempts) |
|---|---|---|---|---|---|---|
| Claude Opus 4.5 | claude-opus-4-5_sierra_2026-02-26 | 2026-02-26 | 7324fb5/7324fb5/c604716 | 84.0/79.61/92.32 | same | 84.00(200)/79.61(456)/92.32(456) |
| Claude Sonnet 4.5 | claude-sonnet-4-5_sierra_2026-02-26 | 2026-02-26 | 7324fb5/7324fb5/c604716 | 72.0/72.37/84.87 | same | same |
| GPT-5.2 (high) | gpt-5-2_sierra_2026-02-26 | 2026-02-26 | 7324fb5/7324fb5/c604716 | 83.0/81.58/89.69 | same | same |
| Gemini 3 Pro | gemini-3-pro_sierra_2026-03-02 | 2026-03-02 | ef9454a x3 | 80.5/75.88/91.01 | same | 81.73(197)/79.36(436)/91.41(454) |
| Gemini 3 Flash | gemini-3-flash_sierra_2026-03-02 | 2026-03-02 | **5a629d1**/ef9454a/ef9454a | **82.5**/76.75/91.23 | **67.0**/76.75/91.23 | 67.00(200)/76.75/91.23 |
| GLM-5 | glm-5-think_sierra_2026-03-02 | 2026-03-02 | unknown | 82.5/73.68/86.84 | same | 82.50(200)/74.34(452)/**98.02(404)** |
| Qwen3-Max-Thinking-Preview | qwen3-max_qwen_2025-10-30 | 2025-11-01 | ce61684 (**v0.1.3**, **user sim gpt-4.1**) | 71.0/75.44/95.83 | same | same |
| Qwen3.5-397B | qwen3.5-397b-a17b-think_sierra_2026-03-02 | 2026-03-02 | unknown | 81.5/84.43/97.81 | same | same |
| Claude Opus 5 (tau3 banking) | claude-opus-5_sierra_2026-08-04 | 2026-08-04 | fc0055d | 48.71 | same | 48.71(388), excluded from the fit |

### Infrastructure errors

- **Counts:** Gemini 3 Pro 3 / 20 / 2, GLM-5 0 / 4 / 52, Gemini 3 Flash telecom 20 `too_many_errors` (these are real failures, scored 0).
- **They never started:** infrastructure-error simulations have 0 messages and reward None.
- **The leaderboard scores them 0.** build_expanded.py drops them (`tk.score.notna()`), as does the Advani paper. Dropping them is the right choice.
- **Side effect:** obs_acc_pct differs from leaderboard pass^1 for 5 runs. The largest is GLM-5 telecom, 98.02 vs 86.84; its 52 errors fall on 38 mostly hard `[mms_issue]` tasks.
- **REPORT section 6 "24 exact" needs rewording.** It holds for the collector's None-as-0 accuracy, not for analysis_runs obs_acc_pct.

## 3. Checks

### Right submissions?

Yes. For each model the chosen dir is the only leaderboard submission with trajectories:
- claude-sonnet-4-5_anthropic_2025-10-02, gemini-3-pro_google_2025-11-18, qwen3-max_qwen_2024_09_23 and qwen3-max_qwen_2026-01-23 all have `trajectories_available: false`.
- The newer dirs (gemini-3-1-pro, glm-5-2, qwen3-8-max, ...) are different models.

### Consistent evaluator?

- **Effectively yes for 7 of 8 models.** Commit hashes differ, but after normalisation the embedded task definitions (gold actions, nl_assertions, communicate_info, reward_basis) are identical to current main for every airline and retail file. The exceptions are Gemini 3 Flash airline and Qwen3-Max. Telecom matches main for all 8.
- **Commit 5a629d1 is dated 2026-02-20 on GitHub**, "Minor tweak to tool description to reduce ambiguity on task 84". REPORT says 2026-02-28, which is the file's run timestamp.

### Gemini 3 Flash airline: explained, and it needs a fix

- **The file was graded with the old, pre-fix airline tasks.** It embeds pre-v1.0 definitions for 13 of 50 tasks (2, 5, 7, 9, 14, 23, 27, 29, 33, 35, 37, 38, 44). These are identical to the definitions in the v0.1.3 Qwen3-Max file.
- **Accuracy on those 13 tasks:** Flash scores 1/52 (1.9%), against 50–67% for the other v1.0.1 runs. On the other 37 tasks it scores 89.9%, in line with the others.
- **The old criteria are what make it fail.** Flash's write calls match the current gold in 26 of the 52 simulations and the old gold in only 1.
- **Regrading accounts for the gap.** About 31 more passes turns 134/200 (67.0) into 165/200 (82.5).
- **No public regraded file exists.** The S3 split-format `trajectories/airline/results.json` (2026-10-27) has the same 200 simulation ids, the same rewards (67.0) and the same old tasks.
- **Status:** the run is in the fit (in_fit=True) with stale grades.

### Qwen3-Max-Thinking-Preview: same problem, not flagged

- **Its run is from an older setup:** tau2 v0.1.3 with a gpt-4.1 user simulator.
- **Airline:** it uses the same 13 old task definitions for both simulation and grading. It scores 26.9% on those tasks vs 86.5% on the rest.
- **Retail:** 7 tasks have different gold actions (12, 13, 18, 21, 59, 91, 107). Reward_basis is DB+COMMUNICATE on all 114 tasks; v1.0.1 uses DB+NL_ASSERTION.
- **Telecom** matches v1.0.1.
- **The release date is a proxy** (the tau2 submission date).

### Task counts

- **As expected for v1.0.1:** airline 50, retail 114, telecom 114. Telecom 114 is the `base` split; the full set is 2285 tasks and the small split 20.
- **runs.csv** leaves telecom n_tasks blank (it should be 114), and leaves reported_acc_pct and eval_datetime blank for rows 130–153.

### Against the Advani paper

Our data agrees with it: same 8 submissions, same infrastructure-error filtering, same Flash airline grading. The differences:
- (i) The paper adds a 9th run, GPT-5.2 at reasoning "none", whose files are mislabelled.
- (ii) The paper does not mention that Flash airline and Qwen3-Max were graded on different task versions. Matching the paper therefore does not make those two runs correct.

## 4. Recommended fixes

1. **Gemini 3 Flash airline (row 142, run r316):** set the 13 changed tasks to NA for this run, or exclude the run.
   - The alternative is to regrade the file locally with the tau2 v1.0.1 evaluator against current tasks, which should give about 82.5. That means running third-party code; it is the user's call.
   - Do not use 82.5 as the reported value next to 67.0 per-task data.
2. **Qwen3-Max-Thinking-Preview (rows 148–150):** flag it as v0.1.3 / gpt-4.1 user simulator.
   - At minimum, drop airline tasks {2, 5, 7, 9, 14, 23, 27, 29, 33, 35, 37, 38, 44} and retail tasks {12, 13, 18, 21, 59, 91, 107} for this run.
   - Or exclude it as a sensitivity check.
3. **Keep dropping infrastructure errors**, but document it. Note in REPORT that obs ≠ leaderboard pass^1 for Gemini 3 Pro (×3) and GLM-5 retail and telecom, and reword "24 exact".
4. **Fill in runs.csv** (via the user's own process; this audit did not edit it): telecom n_tasks = 114, plus pass^1 and dates from submission.json.
5. **Do not add `gpt-5-2-none_sierra_2026-02-26`** without resolving its effort-label and score mismatch.
