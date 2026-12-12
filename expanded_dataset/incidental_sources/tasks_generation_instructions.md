# How to build tasks.csv from runs.csv

Target schema (one row per task attempt):

```
source_url, run_id, task_id, trial, score, latency_s, tokens_in, tokens_out, steps, annotations
```

- `score` keeps the source's native scale: 0/1 for most sources, fractional for CORE-Bench question-level scoring if you keep it, and medal flags for MLE-bench.
- Join each row back to runs.csv on `(source_url, run_id)`.
- Leave a field empty when runs.csv marks it `N`.
- For `P` (partial), record what the source gives, and record its definition in `annotations`. For example: `steps=LLM calls`.

General rules:

- Put every download in its own fresh folder.
- Read any JSON or zip contents with `python -I`.
- Never run code that ships inside a downloaded trace.
- Several sources are gated (HF terms acceptance) or ask that data not be reshared, so keep the derived tasks.csv private when it contains answers.

---

## A. HAL post-paper uploads (section A)

1. Download each run:
   `hf download agent-evals/hal_traces <run_id> --repo-type dataset --local-dir hal/`
2. Decrypt with `hal-decrypt` from https://github.com/princeton-pli/hal-harness (needs `pip install cryptography`).
3. In the decrypted JSON:
   - `task_id`: the keys of `raw_eval_results`, or `results.successful_tasks` ∪ `results.failed_tasks`.
   - `score`: 1 if `task_id` is in `successful_tasks`, else 0. For CORE-Bench, per-question correctness is in `raw_eval_results[task_id]`.
   - `latency_s`: `results.latencies[task_id]`. Use the per-task total; some files store `{first_call_timestamp, last_call_timestamp, total_time}`.
   - `tokens_in` / `tokens_out`: sum `usage` over `raw_logging_results` entries whose `weave_task_id == task_id`.
   - `steps`: count of those LLM-call entries. Put `steps=LLM calls` in annotations.
4. Annotations:
   - GAIA: `Level` from `gaia-benchmark/GAIA` 2023 validation metadata (gated).
   - CORE-Bench: field from `siegelz/core-bench` metadata.
   - SWE-bench Mini: repo and difficulty from `princeton-nlp/SWE-bench_Verified`.
5. Caveats:
   - TAU-bench archives append the reference `task.actions` to `taken_actions`. Strip these before deriving steps.
   - HAL warns that cost and tokens may be double-counted (2×) for some rows, so keep a `cost_flag_2x_possible` column.
6. Missing in runs.csv:
   - Rows 46–47 (AssistantBench, Browser-Use + Sonnet 4.5) have no filename. Copy it from the Download link on https://hal.cs.princeton.edu/assistantbench.

## B. Terminal-Bench 2.0 (section B)

Quickest route, with flattened trials:

```python
from datasets import load_dataset
ds = load_dataset("yoonholee/terminalbench-trajectories", split="train")
# Filter on agent and model. They should match run_id "<agent>__<model>"; check the exact strings with ds.unique("agent").
```

Field mapping:

| tasks.csv field | Source column |
|---|---|
| task_id | `task_name` |
| trial | `trial_id` |
| score | `reward` |
| latency_s | `duration_seconds` |
| tokens_in / tokens_out | `input_tokens` / `output_tokens` |
| steps | `len(steps)` |

`cache_tokens` and `cost_cents` go in annotations if you want them.

- Coverage is uneven: tokens are null for some combos, and steps exist for about 34k of the 52k trials.
- Authoritative route: Harbor Hub trial pages, then `GET /api/trials/{trialId}/files/agent/trajectory.json?jobId={jobId}`. https://github.com/LeonardJouve/tbench-traj-scraper shows how.
- Annotations: `difficulty` and `category` from each task's `task.toml` in the terminal-bench-2 task repo.
- There are 5 trials per task. Keep them all; the leaderboard score is the mean reward.

## C. SWE-bench experiments repo (section C)

1. `git clone --depth 1 https://github.com/SWE-bench/experiments`
2. Resolve each `run_id` placeholder to the real folder with `ls evaluation/verified | grep -i <agent>`, then match on model and date.
3. Read the results:
   - `results/results.json` has key `resolved`, a list of instance_ids. Use `score=1` if resolved, else 0, over the 500 Verified ids.
   - Per instance, `logs/<instance_id>/report.json` has the `resolved` flag.
   - If the logs are not in git, run `python -m analysis.download_logs evaluation/verified/<dir>`.
4. Steps and tokens:
   - mini-SWE-agent trajectories, `trajs/<instance_id>.traj.json`: `info.model_stats.api_calls` gives steps, and `info.model_stats.instance_cost` gives cost.
   - live-SWE-agent: trajectories are linked from https://live-swe-agent.github.io.
5. There is no wall-clock time; leave `latency_s` empty.
6. Annotations: difficulty from `princeton-nlp/SWE-bench_Verified`; repo = instance_id prefix.
7. To compare with HAL's SWE-bench Verified Mini, also tag rows whose instance_id is in `MariusHobbhahn/swe-bench-verified-mini`.

## D. Epoch AI (section D)

Source page: https://epoch.ai/benchmarks/swe-bench-verified (methodology, 484 samples, scaffold v2.0.0 from 2026-02-12).

1. Download the run list from https://epoch.ai/benchmarks/use-this-data, either as `benchmark_data.zip` (CSV inside) or with `pip install epochai`. Filter to SWE-bench Verified.
2. UNVERIFIED: per-sample logs. The benchmark page refers to a log viewer but gives no link, and the data page describes no logs column. The earlier `logs.epoch.ai/inspect_ai_logs/<id>.eval` route came from a third-party PR and has not been confirmed. Check the ZIP's CSV for a log link column before relying on it.
3. If you obtain an Inspect `.eval` log:
4. Read it with Inspect:

```python
from inspect_ai.log import read_eval_log
log = read_eval_log(path)
for s in log.samples:
    task_id = s.id
    score = s.scores[next(iter(s.scores))].value   # swe_bench scorer
    latency = s.total_time        # also s.working_time
    usage = s.model_usage         # dict model -> ModelUsage(input_tokens, output_tokens, ...)
    steps = sum(m.role == "assistant" for m in s.messages)
```

There are about 27 more Epoch SWE-bench runs in the same CSV.

## E. τ²-bench (section E)

1. In `sierra-research/tau2-bench`, open `web/leaderboard/public/submissions/<model>_<org>_<date>/submission.json`. Run-level pass^1 is there.
2. The same file gives `trajectory_files[domain]`, which point to `https://sierra-tau-bench-public.s3.amazonaws.com/submissions/<dir>/trajectories/...`.
3. Newer submissions split this into `trajectories/<domain>/results.json` plus `simulations/<id>.json`.
4. Each simulation gives:

| tasks.csv field | Source field |
|---|---|
| task_id | `task_id` |
| trial | `trial` |
| score | `reward_info.reward` |
| steps | number of agent messages or tool calls in `messages` |
| latency_s | `duration`, where present |
| tokens | `agent_cost`, where present (cost, not tokens) |

5. Record the evaluator commit (`git_commit`). Re-grades changed scores between commits.

## F. OSWorld-Verified (section F)

1. Run `hf download xlangai/ubuntu_osworld_verified_trajs <file>.zip --repo-type dataset`.
2. Unzip into its own folder. The layout is `<action_space>/<observation>/<model>/<domain>/<task_id>/`, containing:
   - `result.txt`: score in [0, 1]
   - `traj.jsonl`: one line per step, so steps = line count
   - Step timestamps in `traj.jsonl`, where present: latency = last minus first
3. annotations = `<domain>`.
4. Run-level accuracy is in the OSWorld results workbook or `all_result.json`.

## G. MLE-bench (section G)

In `openai/mle-bench`, find the run-group grading reports (`runs/` or the leaderboard's linked `*_grading_report.json`). Each one has a `competition_reports` list:

- task_id = `competition_id`
- score = `any_medal`; keep `score`, `gold_medal`, `silver_medal`, `bronze_medal` and `valid_submission` as annotations
- complexity from `experiments/splits/` (low / medium / high)

Each seed is a separate run.

## H. Independent runs on the HAL-paper benchmarks

### H1. GAIA official leaderboard (`gaia-benchmark/submissions_public`, gated)

1. Accept the terms, then `hf download gaia-benchmark/submissions_public --repo-type dataset --include "<org>/<model>/*"`.
2. Each folder holds `2023_validation_scored_<datetime>.jsonl`, one line per task. The expected fields are `task_id`, `model_answer`, optionally `reasoning_trace`, and `score` (bool or 0/1). Check this against one file.
3. Folder paths in runs.csv are inferred from the org and model names, except Alita v2.1, which is verified. Confirm each with `huggingface_hub.list_repo_files`.
4. Level: join `task_id` to `gaia-benchmark/GAIA` 2023 validation `Level`.
5. There is no time, token or step data.

### H2. Online-Mind2Web paper (6 agents)

1. Download `https://raw.githubusercontent.com/OSU-NLP-Group/Online-Mind2Web/main/data/evaluation_results/online_mind2web_evaluation_results/human_label.json`.
2. It is a list of objects with `task_id`, `confirmed_task` and `<Agent>_human_label`. Use `score = 1 if label == "1" else 0`, which matches the official leaderboard's own code. Values `"0"` and `"2"` occur.
3. Optional auto-judge scores are in `webjudge_o4-mini/<agent>_results.json` and `webjudge_gpt4o/`.
4. Difficulty: join `task_id` to `osunlp/Online-Mind2Web` (`level`, or reference length: ≤5 easy, 6–10 medium, ≥11 hard).
5. Some task IDs were replaced after 2025-11. The labels refer to the original task set.

### H3. Online-Mind2Web vendor runs

| Repo | Where the results are | Fields |
|---|---|---|
| `browser-use/online-mind2web` | `results/{task_id}/result.json` | score = `judge.score/100`; `_meta` holds cost on new runs |
| `theredsix/agent-browser-protocol` | locate the results folder | — |
| `at-inc/aside-benchmarks` | `mind2web/results/` | — |

All three use self-built judges. Mark them `judge=vendor` in annotations.

### H4. AssistantBench via AgentRewardBench

1. Run `hf download McGill-NLP/agent-reward-bench --repo-type dataset --include "cleaned/assistantbench/*" "annotations*"`. Leave out screenshots; the full download is 38 GB.
2. Each trajectory is `cleaned/assistantbench/GenericAgent-<LLM>/GenericAgent-<LLM>_on_assistantbench.<split>/assistantbench.<split>.<N>.json`:
   - task_id = `assistantbench.<split>.<N>`
   - steps = number of steps in the file
   - Benchmark reward is the rule-based score, where present
3. Expert score: join the `annotations` subset (`trajectory_success == "Successful"` → 1).
4. Put `trajectory_side_effect`, `trajectory_optimality` and `trajectory_looping` in annotations.
5. Latency: use step timestamps, if present.

### H5. CORE-Bench v1.1 (Nadgir et al.)

```python
import pandas as pd
df = pd.read_parquet("https://raw.githubusercontent.com/nnadgi01/corebench-analysis/main/data/runs.parquet")
```

1. Filter rows on `config_dir` minus the `_kN` suffix, which equals `agent_id` in runs.csv.
2. Mapping:
   - task_id = `capsule_id`
   - trial = `rep_idx`
   - score = `successful`
   - cost = `cost`
3. Duration, tokens and turns/tool calls are aggregated per agent in `data/efficiency_per_agent.csv`. Inspect the parquet columns for the per-row versions; full logs are on Docent (links in the repo README).
4. The `main39` split corresponds to the runs.csv rows. A further 12 `ood19` rows are in the same file if you want them.

### H6. TAU-bench original authors

1. Download `https://raw.githubusercontent.com/sierra-research/tau-bench/main/historical_trajectories/{gpt-4o,sonnet-35-new}-airline.json`.
2. It is a list of results with `task_id`, `trial`, `reward` and `traj` (messages). Use score = `reward`, and steps = number of assistant tool calls in `traj`.

---

## Sources checked with no per-task data found

- **USACO**: the Princeton repo and site have no released per-problem results; the site explorer loads data from a Google Drive archive that I could not confirm. Inspect Evals has a `usaco` task but no public logs.
- **ScienceAgentBench**: the OSU repo releases code only; HF holds inputs only.
- **SciCode**:
  - The official leaderboard is aggregate only.
  - SciCode-Verified (arXiv 2608.04975, `flyingwagner/scicode-verified`) re-ran 12 models (plain generation). It releases per-subproblem defect and flip files, but I could not confirm per-model per-problem outputs.
- **AssistantBench official leaderboard**: test submissions (`AssistantBench/submissions`) are not public.
- **Lower-priority GAIA data**: `exolabs/gaia-evals` has 49 Hermes Agent runs, all open-weight local models, with per-task time and tokens.

---

## I. Paper-sourced runs

### I1. Multi-SWE-bench (ByteDance-Seed, arXiv 2504.02605)

1. Run `hf download ByteDance-Seed/Multi-SWE-bench_trajs --repo-type dataset --include "python/<run_id file>"`. Each run is one zip, for example `python/20250329_SWE-agent_Claude-3.7-Sonnet.zip`.
2. Unzip into its own folder and list its contents before mapping. Expect an evaluation report or results file listing resolved instance ids, plus one trajectory per instance (`.traj` for MSWE-agent).
3. Map the fields:
   - task_id = `instance_id`
   - score = 1 if resolved
   - steps = number of agent turns in the trajectory
   - tokens and time = whatever the trajectory's `info`/`model_stats` holds
4. Check that the 500 ids match `princeton-nlp/SWE-bench_Verified`. The paper does not say outright that its Python split is Verified.
5. Annotations: Multi-SWE-bench difficulty labels (easy/medium/hard). Tag rows whose id is in `MariusHobbhahn/swe-bench-verified-mini`.

### I2. SWE-bench replication submissions (SWE-agent, OpenHands, Agentless, AutoCodeRover)

Use the same steps as section C, applied to `evaluation/verified/<folder>`. The folder names come from arXiv 2611.06803, Table 3. Confirm the truncated `20241202_agentless-1.5_claude-3.5-sonnet-20241022` name against the repo listing.

### I3. OpenHands paper outputs (SWE-bench Lite)

1. Run `hf download OpenHands/openhands-evaluation-outputs --repo-type dataset --include "outputs/SWE-bench_Lite-test/CodeActAgent/<folder>/*"`.
2. Read the files:
   - `report.json`: resolved ids
   - `output.jsonl`: one line per instance, with `instance_id`, `history` (steps = number of agent actions) and `metrics` (cost; tokens if present)
3. Keep only the ids that are also in SWE-bench Verified Mini if you want rows comparable with HAL.

### I4. TRAIL (PatronusAI/TRAIL, gated)

1. Accept the terms, then load the GAIA subset (Parquet).
2. Each row is an OpenTelemetry trace. Span start and end times give `latency_s`, and LLM spans give tokens and steps.
3. No success label is released. Score each final answer with the official GAIA scorer against gated `gaia-benchmark/GAIA` gold answers, matching on task_id.
