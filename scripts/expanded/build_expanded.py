"""Combine the original HAL paper runs with every collected expanded-dataset part into
  data/expanded/runs_all.csv        one row per run: expanded_dataset/runs.csv rows + the 174 modelled HAL paper runs
  data/expanded/tasks.csv.gz        one row per task attempt, target schema (source_url, run_id, task_id, trial, score, ...)
  data/expanded/analysis_runs.csv   canonical model / scaffold / benchmark / covariates per run, in_fit flag + exclusion reason
  data/expanded/analysis_tasks.csv.gz  run x task binomial counts (n attempts, k successes) for the GLMER
Run from the repo root: python -I scripts/expanded/build_expanded.py
Decisions are documented in REPORT.md section 6 and DESIGN.md (Expanded dataset)."""
import csv, glob, gzip, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
from common import P, COLS

HAL_URL = "https://huggingface.co/datasets/agent-evals/hal_traces"
OUT = P("data", "expanded")

# ---------------------------------------------------------------- canonical models
# canonical -> (release_date, provider, reasoning_model, date_source). HAL-paper models keep data/processed/model_meta.csv.
hal_meta = pd.read_csv(P("data", "processed", "model_meta.csv"))
MODELS = {m.model: (m.release_date, None, None, "epoch (HAL model_meta)") for m in hal_meta.itertuples()}
E = "epoch all_ai_models"
MODELS.update({
    "claude-3.5-sonnet": ("2024-06-20", "Anthropic", False, E), "claude-3.5-sonnet-new": ("2024-10-22", "Anthropic", False, "Anthropic announcement"),
    "claude-opus-4.6": ("2026-02-05", "Anthropic", True, E), "claude-opus-4.7": ("2026-04-16", "Anthropic", True, E),
    "claude-opus-5": ("2026-07-24", "Anthropic", True, E),
    "gpt-4-turbo": ("2023-11-06", "OpenAI", False, E + " (Nov 2023 version)"), "o1": ("2024-12-05", "OpenAI", True, E),
    "o1-preview": ("2024-09-12", "OpenAI", True, E), "openai-cua": ("2025-01-23", "OpenAI", True, "OpenAI Operator launch"),
    "gpt-5-mini": ("2025-08-07", "OpenAI", True, E), "gpt-5-nano": ("2025-08-07", "OpenAI", True, E),
    "gpt-5-codex": ("2025-09-15", "OpenAI", True, E), "gpt-5.1": ("2025-11-13", "OpenAI", True, E),
    "gpt-5.1-codex": ("2025-11-12", "OpenAI", True, E), "gpt-5.1-codex-max": ("2025-11-19", "OpenAI", True, E),
    "gpt-5.2": ("2025-12-11", "OpenAI", True, E), "gpt-5.2-codex": ("2025-12-18", "OpenAI", True, E),
    "gpt-5.3-codex": ("2026-02-05", "OpenAI", True, E), "gpt-5.4": ("2026-03-05", "OpenAI", True, E), "gpt-5.5": ("2026-04-23", "OpenAI", True, E),
    "gemini-3-flash": ("2025-12-17", "Google", True, E), "gemini-3.5-flash": ("2026-05-19", "Google", True, E),
    "gemini-2.5-pro": ("2025-06-05", "Google", True, E + " (Jun 2025 GA)"),
    "kimi-k2.5": ("2026-02-02", "Moonshot", True, E), "kimi-k2.6": ("2026-04-20", "Moonshot", True, E), "kimi-k3": ("2026-07-16", "Moonshot", True, E),
    "glm-5": ("2026-02-12", "Zhipu", True, E), "autoglm": ("2025-04-01", "Zhipu", False, "proxy: Epoch AutoGLM Rumination"),
    "qwen3-max-thinking-preview": ("2025-10-30", "Alibaba", True, "proxy: tau2 submission date"),
    "qwen3.5-397b-a17b": ("2026-02-15", "Alibaba", True, E), "qwen3.6-plus": ("2026-04-22", "Alibaba", True, "proxy: Epoch Qwen3.6 27B"),
    "qwen3.6-max-preview": ("2026-04-22", "Alibaba", True, "proxy: Epoch Qwen3.6 27B"), "qwen2.5-vl-72b": ("2025-02-19", "Alibaba", False, E),
    "gui-owl": ("2025-08-21", "Alibaba", False, "proxy: Mobile-Agent-v3 arXiv 2508.15144"),
    "minimax-m2": ("2025-10-27", "MiniMax", True, E), "llama-3.1-405b": ("2024-07-23", "Meta", False, E),
    "llama-3.3-70b": ("2024-12-06", "Meta", False, E), "holo3-35b-a3b": ("2026-03-30", "H Company", False, "proxy: run-id snapshot date"),
})
HAL_PROVIDER = {"claude": "Anthropic", "gpt": "OpenAI", "o3": "OpenAI", "o4": "OpenAI", "deepseek": "DeepSeek", "gemini": "Google"}
HAL_REASONING = {"claude-3.7-sonnet": True, "claude-opus-4": True, "claude-opus-4.1": True, "claude-sonnet-4": True, "claude-sonnet-4.5": True,
                 "claude-haiku-4.5": True, "claude-opus-4.5": True, "deepseek-r1": True, "deepseek-r1-0528": True, "deepseek-v3": False,
                 "deepseek-v3.1": False, "gemini-2.0-flash": False, "gemini-2.5-pro-preview": True, "gemini-3-pro-preview": True,
                 "gpt-4.1": False, "gpt-4o": False, "gpt-5": True, "gpt-oss-120b": True, "o3": True, "o3-mini": True, "o4-mini": True}
MULTI = re.compile(r"\+|unstated|proprietary")


def canon_model(m, section="", row=None):
    """Map a source model string to a canonical id, or None when the backbone is multi-model / unstated."""
    s = str(m).strip()
    if MULTI.search(s):
        return None
    k = s.lower().replace(" (openai-codex)", "").replace(" ", "-")
    k = re.sub(r"-20\d{6}$", "", k)
    k = k.replace("claude-3-5-sonnet", "claude-3.5-sonnet").replace("claude-opus-4-7", "claude-opus-4.7")
    k = re.sub(r"^claude-(opus|sonnet|haiku)-(\d)\.(\d)$", r"claude-\1-\2.\3", k)
    alias = {"gemini-3-pro": "gemini-3-pro-preview", "gemini-3-flash-preview": "gemini-3-flash", "gpt-5.2-codex": "gpt-5.2-codex",
             "gpt-oss-120b": "gpt-oss-120b", "openai-cua-(operator)": "openai-cua", "mobile-agent-v3-(gui-owl)": "gui-owl",
             "minimax-m2": "minimax-m2", "llama-3.1-405b-instruct": "llama-3.1-405b", "llama-3.3-70b-instruct": "llama-3.3-70b",
             "qwen2.5-vl-72b-instruct": "qwen2.5-vl-72b", "kimi-k2.5": "kimi-k2.5", "kimi-k2.6": "kimi-k2.6"}
    k = alias.get(k, k)
    # Claude 3.5 Sonnet: AIDE (MLE-bench, Sep 2024) used the June 2024 model; computer use (Online-Mind2Web) and the
    # tau-bench "sonnet-35-new" trajectories need the Oct 2024 model; the GAIA submissions are from 2025 (new model).
    if k == "claude-3.5-sonnet" and not section.startswith("G."):
        k = "claude-3.5-sonnet-new"
    return k


# ---------------------------------------------------------------- canonical scaffolds and generalist flag
SCAFFOLD = {"Mini-SWE-Agent": "mini-SWE-agent", "mini-SWE-agent v2.0.0": "mini-SWE-agent v2", "Browser Use": "Browser-Use",
            "open Deep Research (smolagents CodeAgent)": "HF Open Deep Research", "tau-bench Tool Calling (TC)": "TAU-bench Tool Calling",
            "tau2 tool-calling agent (tau2 v1.0.1)": "tau2 tool-calling agent", "Scicode Tool Calling Agent": "SciCode Tool Calling Agent",
            "Scicode Zero Shot Agent": "SciCode Zero Shot Agent", "Anthropic Computer Use (reference implementation)": "Anthropic Computer Use",
            "OpenAI Operator (product)": "OpenAI Operator"}
OSWORLD_SCAFFOLD = {"o3_": "OSWorld o3 agent", "autoglm": "AutoGLM agent", "kimi-k2": "Kimi OSWorld agent",
                    "mobileagent": "Mobile-Agent-v3", "OSWorldSurfer": "OSWorldSurfer", "intelligence-indeed": "Intelligence-Indeed agent"}
GENERALIST = {"HAL Generalist Agent", "Claude Code", "Codex CLI", "OpenCode", "Terminus 2", "mini-SWE-agent", "mini-SWE-agent v2",
              "Anthropic Computer Use", "OpenAI Operator", "AWorld", "Alita", "AutoGen multi-agent", "FRIDAY (OS-Copilot)", "Google ADK agent",
              "Hugging Face Transformers Agents", "InfantAgent", "Langfun Agent", "Magentic-One", "OWL (Workforce)", "OWL (role-playing)",
              "Skywork Super Agents", "TapeAgents + BrowserGym", "Trase Agent", "h2oGPTe Agent v1.6.8"}


def canon_scaffold(s, run_id=""):
    s = str(s).strip()
    if s.startswith("submitter's agent"):
        return next(v for k, v in OSWORLD_SCAFFOLD.items() if k in run_id)
    s = re.sub(r" \(max_threads=\d+\)$", "", s)
    return SCAFFOLD.get(s, s)


# ---------------------------------------------------------------- effort, benchmark, domain, task set
def canon_effort(e):
    e = str(e).strip().lower()
    if e.startswith("none"):
        return "none"
    if e in ("high", "xhigh", "max") or e.startswith("thinking"):
        return "high"
    if e == "low":
        return "low"
    return "default"          # medium / default / unknown / adaptive -> default, as in the original (DESIGN.md)


BENCH = {"tau3-bench banking_knowledge": "tau3-bench banking", "CORE-Bench Hard (v1.1, 39 tasks)": "CORE-Bench Hard v1.1"}
DOMAIN = {"SWE-bench Verified Mini": "coding", "SWE-bench Verified": "coding", "USACO": "coding", "Terminal-Bench 2.0": "coding",
          "MLE-bench": "coding", "SciCode": "science", "CORE-Bench Hard": "science", "CORE-Bench Hard v1.1": "science",
          "ScienceAgentBench": "science", "GAIA": "web", "Online Mind2Web": "web", "OSWorld-Verified": "web", "AssistantBench": "web",
          "TAU-bench Airline": "customer_service", "tau2-bench airline": "customer_service", "tau2-bench retail": "customer_service",
          "tau2-bench telecom": "customer_service", "tau3-bench banking": "customer_service"}
# identical task instances shared across benchmark labels get one task key (SWE-bench Mini is a subset of Verified)
TASKSET = {"SWE-bench Verified Mini": "SWE-bench Verified"}


def main():
    hal_runs = pd.read_csv(P("data", "processed", "runs.csv"))
    # resolve the UNSURE CORE-Bench DeepSeek-R1 pair exactly as R/common.R does
    uns = hal_runs[hal_runs.split == "unsure"].copy()
    m = (uns.extracted_acc_pct - uns.paper_acc_pct).abs() < 0.05
    pick = uns[m].source_file.iloc[0] if m.sum() == 1 else uns.sort_values("hf_first_upload").source_file.iloc[0]
    hal_runs.loc[hal_runs.source_file == pick, "split"] = "paper"
    paper = hal_runs[hal_runs.split == "paper"]
    ex = pd.read_csv(P("expanded_dataset", "runs.csv"), dtype=str)

    # ---- runs_all: expanded rows (H2 rows get a per-agent run_id suffix, since six rows share one file path)
    H2COL = {"OpenAI Operator (product)": "Operator", "SeeAct": "SeeAct", "Browser Use": "Browser_Use", "Agent-E": "Agent-E"}
    for i, r in ex.iterrows():
        if "Online-Mind2Web paper" in r.section:
            col = H2COL.get(r.scaffold) or ("Claude_Computer_Use_3.7" if "3.7" in r.model else "Claude_Computer_Use_3.5")
            ex.loc[i, "run_id"] = r.run_id + "::" + col
        if r.row in ("46", "47"):   # filenames copied from the Download links on hal.cs.princeton.edu/assistantbench
            ex.loc[i, "run_id"] = {"46": "assistantbench_assistantbench_browser_agent_claudesonnet4520250929_1759266550_UPLOAD.zip",
                                   "47": "assistantbench_assistantbench_browser_agent_claudesonnet45_high_1759427714_UPLOAD.zip"}[r.row]
    ex["origin"] = ex.section.str.split(".").str[0]
    ex.loc[ex.section.str.startswith("H."), "origin"] = "H"
    ex["in_hal_paper"] = ex.run_id.isin(paper.source_file)
    hp = pd.DataFrame({"row": "", "section": "HAL paper (original Part 1)", "source_url": HAL_URL, "run_id": paper.source_file,
                       "benchmark": paper.benchmark, "scaffold": paper.scaffold, "model": paper.model, "provider": paper.provider,
                       "reasoning_model": paper.reasoning_model.astype(str), "effort": paper.effort, "reported_acc_pct": paper.paper_acc_pct.astype(str),
                       "origin": "HAL", "in_hal_paper": True})
    runs_all = pd.concat([hp, ex[~ex.in_hal_paper]], ignore_index=True)   # 11 section-A rows are paper runs: kept once, as HAL
    runs_all.to_csv(os.path.join(OUT, "runs_all.csv"), index=False)

    # ---- tasks.csv (target schema)
    parts = []
    t = pd.read_csv(P("data", "processed", "tasks.csv.gz"), dtype={"task_id": str})
    t = t[t.source_file.isin(paper.source_file)]
    tim = pd.read_csv(P("data", "processed", "task_timing.csv.gz"), dtype={"task_id": str})[["source_file", "task_id", "n_calls"]]
    t = t.merge(tim, on=["source_file", "task_id"], how="left")
    parts.append(pd.DataFrame({"source_url": HAL_URL, "run_id": t.source_file, "task_id": t.task_id, "trial": 1, "score": t.success,
                               "latency_s": t.latency_s, "tokens_in": None, "tokens_out": None, "steps": t.n_calls,
                               "annotations": "steps=LLM calls;origin=HAL paper"}))
    # Section A scores and latencies come from the original, validated HAL extraction (data/processed/extracted_tasks.csv.gz:
    # tasks missing from a run count as failures, ScienceAgentBench success read from raw_eval_results; it reproduces every
    # section-A headline). The section-A re-stream (scripts/expanded/extract_hal_section_a.py) adds only tokens and LLM calls.
    a_ids = set(ex.run_id[(ex.origin == "A") & ~ex.in_hal_paper])
    xt = pd.read_csv(P("data", "processed", "extracted_tasks.csv.gz"), dtype={"task_id": str})
    xt = xt[xt.source_file.isin(a_ids)].rename(columns={"source_file": "run_id"})
    us = pd.concat([pd.read_csv(f, dtype={"task_id": str}) for f in glob.glob(P("data", "expanded", "raw", "A_hal", "*.csv.gz"))])
    a = xt.merge(us[["run_id", "task_id", "tokens_in", "tokens_out", "steps"]], on=["run_id", "task_id"], how="left")
    a = a.assign(source_url=a.run_id.map(dict(zip(ex.run_id, ex.source_url))), trial=1, score=a.success,
                 annotations="steps=LLM calls;cost_flag_2x_possible=1")
    parts.append(a[COLS])
    for f in sorted(glob.glob(P("data", "expanded", "parts", "*.csv.gz"))):
        parts.append(pd.read_csv(f, dtype={"task_id": str, "run_id": str}))
    tasks = pd.concat(parts, ignore_index=True)
    key = set(zip(runs_all.source_url, runs_all.run_id))
    bad = tasks[[k not in key for k in zip(tasks.source_url, tasks.run_id)]]
    assert bad.empty, bad[["source_url", "run_id"]].drop_duplicates().head()
    tasks.to_csv(os.path.join(OUT, "tasks.csv.gz"), index=False, compression="gzip")

    # ---- analysis table
    rk = {k: f"r{i:03d}" for i, k in enumerate(zip(runs_all.source_url, runs_all.run_id))}
    runs_all["run_key"] = [rk[k] for k in zip(runs_all.source_url, runs_all.run_id)]
    R = []
    hal_by_file = hal_runs.set_index("source_file")
    for r in runs_all.itertuples():
        is_hal_file = r.run_id in hal_by_file.index
        if is_hal_file:   # HAL zips (paper + section A): HAL's own canonical labels, exactly as in the original analysis
            h = hal_by_file.loc[r.run_id]
            model, scaffold, effort = h.model, canon_scaffold(h.scaffold), ("default" if str(h.effort) in ("", "unknown", "medium", "nan") else h.effort)
            bench = h.benchmark
        else:
            model, scaffold, effort = canon_model(r.model, r.section), canon_scaffold(r.scaffold, r.run_id), canon_effort(r.effort)
            bench = BENCH.get(r.benchmark, r.benchmark)
        meta = MODELS.get(model) if model else None
        prov = (meta[1] if meta and meta[1] else next((v for k, v in HAL_PROVIDER.items() if model and model.startswith(k)), None))
        reas = (meta[2] if meta and meta[2] is not None else HAL_REASONING.get(model))
        reason = []
        if bench == "AssistantBench":
            reason.append("AssistantBench (no task-aligned binary HAL outcome; excluded as in Part 1)")
        if model is None:
            reason.append("multi-model or unstated backbone")
        elif meta is None:
            reason.append(f"no metadata for model {model}")
        R.append(dict(run_key=r.run_key, origin=r.origin, section=r.section, row=r.row, source_url=r.source_url, run_id=r.run_id,
                      benchmark=bench, task_set=TASKSET.get(bench, bench), domain=DOMAIN[bench], scaffold=scaffold,
                      generalist=scaffold in GENERALIST, model=model, provider=prov, reasoning_model=reas, effort=effort,
                      release_date=meta[0] if meta else None, release_source=meta[3] if meta else None,
                      reported_acc_pct=r.reported_acc_pct, exclusion="; ".join(reason)))
    ar = pd.DataFrame(R)
    # provider: levels with >= 2 fitted models, the rest pooled as "Other"
    tk = tasks.copy()
    tk["score"] = pd.to_numeric(tk.score, errors="coerce")
    tk = tk[tk.score.notna()]
    rkmap = dict(zip(zip(runs_all.source_url, runs_all.run_id), runs_all.run_key))
    tk["run_key"] = [rkmap[k] for k in zip(tk.source_url, tk.run_id)]
    tk = tk.merge(ar[["run_key", "task_set"]], on="run_key")
    tk["success"] = (tk.score >= 0.5).astype(int)    # OSWorld / vendor judges give fractions; 99 % of rows are exactly 0 or 1
    tk["task"] = tk.task_set + "::" + tk.task_id.astype(str)
    agg = tk.groupby(["run_key", "task"]).agg(n=("success", "size"), k=("success", "sum"), score_mean=("score", "mean")).reset_index()
    acc = agg.groupby("run_key").apply(lambda g: pd.Series({"n_tasks": len(g), "n_attempts": g.n.sum(),
                                                             "obs_acc_pct": round(100 * g.k.sum() / g.n.sum(), 2)}), include_groups=False)
    ar = ar.merge(acc, left_on="run_key", right_index=True, how="left")
    ar.loc[ar.n_tasks.isna() & (ar.exclusion == ""), "exclusion"] = "no per-task data collected"
    ok = ar.exclusion == ""
    # benchmarks need >= 3 runs and >= 2 models among otherwise-eligible runs
    bc = ar[ok].groupby("benchmark").agg(nr=("run_key", "size"), nm=("model", "nunique"))
    thin = bc[(bc.nr < 3) | (bc.nm < 2)].index
    ar.loc[ok & ar.benchmark.isin(thin), "exclusion"] = "benchmark has < 3 runs or < 2 models"
    ok = ar.exclusion == ""
    pc = ar[ok].groupby("provider").model.nunique()
    ar["provider_f"] = ar.provider.where(ar.provider.isin(pc[pc >= 2].index), "Other")
    ar["in_fit"] = ok
    ar.to_csv(os.path.join(OUT, "analysis_runs.csv"), index=False)
    agg[agg.run_key.isin(ar.run_key[ok])].to_csv(os.path.join(OUT, "analysis_tasks.csv.gz"), index=False, compression="gzip")
    print("runs_all", len(runs_all), "tasks rows", len(tasks))
    print(ar.groupby(["origin", "in_fit"]).size().unstack(fill_value=0))
    print(ar[~ok].groupby("exclusion").size())
    f = ar[ok]
    print("fit: runs", len(f), "benchmarks", f.benchmark.nunique(), "models", f.model.nunique(), "scaffolds", f.scaffold.nunique(),
          "tasks", agg[agg.run_key.isin(f.run_key)].task.nunique(), "run-task rows", agg.run_key.isin(f.run_key).sum(),
          "attempts", int(agg[agg.run_key.isin(f.run_key)].n.sum()))
    print(f.groupby("provider_f").model.nunique().to_dict())


if __name__ == "__main__":
    main()
