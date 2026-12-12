"""Sections H2 (Online-Mind2Web paper human labels), H5 (CORE-Bench v1.1, Nadgir et al. runs.parquet main39),
H6 (tau-bench original-author airline trajectories)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
from common import RAW, VARIANT, runs, write_part, ann

R = runs(); rows = []

# H2: score = 1 iff label == "1" (the leaderboard's own rule); "0" and "2" occur
H2COL = {"OpenAI Operator (product)": "Operator", "SeeAct": "SeeAct", "Browser Use": "Browser_Use", "Agent-E": "Agent-E"}
lab = json.load(open(os.path.join(RAW, "H2_om2w", "human_label.json")))
for r in R:
    if "Online-Mind2Web paper" not in r["section"]:
        continue
    col = H2COL.get(r["scaffold"]) or ("Claude_Computer_Use_3.7" if "3.7" in r["model"] else "Claude_Computer_Use_3.5")
    sc = [1 if str(x.get(f"{col}_human_label")) == "1" else 0 for x in lab]
    for x, s in zip(lab, sc):
        rows.append(dict(source_url=r["source_url"], run_id=r["run_id"] + "::" + col, task_id=x["task_id"], trial=1, score=s,
                         annotations=ann(judge="human", label=x.get(f"{col}_human_label"))))
    print("H2", r["row"], col, f"{100 * sum(sc) / len(sc):.1f}", r["reported_acc_pct"])

# H5
d = pd.read_parquet(os.path.join(RAW, "H5_core", "runs.parquet")); d = d[d.split == "main39"]
for r in R:
    if "CORE-Bench v1.1" not in r["section"]:
        continue
    aid = r["run_id"].split("agent_id=")[1].split(",")[0].strip()
    s = d[d.agent_id == aid]
    for _, t in s.iterrows():
        rows.append(dict(source_url=r["source_url"], run_id=r["run_id"], task_id=t.capsule_id, trial=int(t.rep_idx) + 1,
                         score=int(bool(t.successful)), latency_s=None if pd.isna(t.duration_s) else t.duration_s,
                         tokens_in=None if pd.isna(t.input_tokens) else int(t.input_tokens),
                         tokens_out=None if pd.isna(t.output_tokens) else int(t.output_tokens),
                         steps=None if pd.isna(t.num_turns) else int(t.num_turns),
                         annotations=ann(steps="turns", cost_usd=None if pd.isna(t.cost) else round(t.cost, 4),
                                         tool_calls=None if pd.isna(t.num_tool_calls) else int(t.num_tool_calls))))
    print("H5", r["row"], aid[15:60], len(s), f"{100 * s.successful.mean():.2f}", r["reported_acc_pct"])

# H6: steps = assistant tool calls in traj
for r in R:
    if "historical_trajectories" not in r["run_id"]:
        continue
    j = json.load(open(os.path.join(RAW, "H6_tau", os.path.basename(r["run_id"]))))
    for x in j:
        tc = sum(len(m.get("tool_calls") or []) for m in x.get("traj", []) if isinstance(m, dict) and m.get("role") == "assistant")
        rows.append(dict(source_url=r["source_url"], run_id=r["run_id"], task_id=x["task_id"], trial=int(x["trial"]) + 1,
                         score=x["reward"], steps=tc, annotations=ann(steps="assistant tool calls")))
    print("H6", r["row"], len(j), f"{100 * sum(x['reward'] for x in j) / len(j):.1f}", r["reported_acc_pct"])
write_part("H_misc", rows)

# H3: vendor Online-Mind2Web runs (vendor judges, except ABP whose per-task human verdicts are in its public Google Sheet).
# Task ids with a _MMDDYY suffix are the post-2025-11 replacement tasks; they are kept as distinct tasks.
import ast, csv, glob
rows3 = []
for r in R:
    if "Online-Mind2Web vendor" not in r["section"]:
        continue
    out = []
    if r["scaffold"].startswith("Browser Use"):
        for f in glob.glob(os.path.join(RAW, "H3_browser-use_online-mind2web", "results", "*", "result.json")):
            j = json.load(open(f)); jd = j.get("judge"); jd = jd if isinstance(jd, dict) else ast.literal_eval(jd)
            out.append(dict(task_id=os.path.basename(os.path.dirname(f)), score=jd["score"] / 100, annotations=ann(judge="vendor")))
    elif "ABP" in r["scaffold"]:
        # vendor sheet: human_eval "1" = success, "0" = failure, "2" = impossible task (annotation only; scores unaffected).
        # Fixed for the all-sources variant (audit 2026-12-12); the dedicated archive keeps the original "0".
        IMPOSSIBLE = "2" if VARIANT == "" else "0"
        res = {os.path.basename(os.path.dirname(f)): json.load(open(f)) for f in glob.glob(os.path.join(RAW, "H3_abp", "abp_run", "*", "result.json"))}
        for s in csv.DictReader(open(os.path.join(RAW, "H3_abp", "sheet.csv"))):
            out.append(dict(task_id=s["task_id"], score=1 if s["human_eval"].strip() == "1" else 0,
                            annotations=ann(judge="human (vendor-run)", human_eval=s["human_eval"], level=s["level"],
                                            impossible=1 if s["human_eval"].strip() == IMPOSSIBLE else None,
                                            agent_status=res.get(s["task_id"], {}).get("result_status"))))
    else:
        for f in glob.glob(os.path.join(RAW, "H3_at-inc_aside-benchmarks", "mind2web", "results", "*", "result.json")):
            j = json.load(open(f))
            out.append(dict(task_id=os.path.basename(os.path.dirname(f)), score=1 if j.get("graderVerdict") == "pass" else 0,
                            latency_s=(j.get("durationMs") or 0) / 1000 or None, steps=j.get("messageCount"),
                            annotations=ann(judge="vendor", verdict=j.get("graderVerdict"), level=j.get("level"), steps="messages")))
    for o in out:
        rows3.append(dict(source_url=r["source_url"], run_id=r["run_id"], trial=1, **o))
    print("H3", r["row"], r["scaffold"], len(out), f"{100 * sum(o['score'] for o in out) / len(out):.2f}", r["reported_acc_pct"])
write_part("H3", rows3)

# H4: AssistantBench via AgentRewardBench. score = expert label (trajectory_success == "Successful");
# the rule-based benchmark reward (summary_info.cum_reward, partial credit) goes in annotations.
ann_df = pd.read_csv(os.path.join(RAW, "H4_arb", "data", "annotations.csv"))
ann_df = ann_df[ann_df.benchmark == "assistantbench"]
ARB = {"claude-3.7-sonnet": "anthropic_claude-3.7-sonnet", "gpt-4o": "gpt-4o-2024-11-20",
       "llama-3.3-70b-instruct": "meta-llama_Llama-3.3-70B-Instruct", "qwen2.5-vl-72b-instruct": "Qwen_Qwen2.5-VL-72B-Instruct"}
rows4 = []
for r in R:
    if "AgentRewardBench" not in r["section"]:
        continue
    ag = "GenericAgent-" + ARB[r["model"]]
    a = ann_df[ann_df.model_name == ag].set_index("task_id")
    out = []
    for f in sorted(glob.glob(os.path.join(RAW, "H4_arb", "cleaned", "assistantbench", ag, "*", "*.json"))):
        j = json.load(open(f)); tid = os.path.basename(f)[:-5]
        si = ast.literal_eval(j["summary_info"]) if isinstance(j.get("summary_info"), str) else j.get("summary_info", {})
        x = a.loc[tid] if tid in a.index else None
        if isinstance(x, pd.DataFrame):
            x = x.iloc[0]
        sc = None if x is None else int(x.trajectory_success == "Successful")
        out.append(dict(source_url=r["source_url"], run_id=r["run_id"], task_id=tid, trial=1, score=sc, steps=si.get("n_steps"),
                        annotations=ann(judge="expert", benchmark_reward=si.get("cum_reward"),
                                        side_effect=None if x is None else x.trajectory_side_effect,
                                        optimality=None if x is None else x.trajectory_optimality,
                                        looping=None if x is None else x.trajectory_looping, steps="agent steps")))
    s = [o["score"] for o in out if o["score"] is not None]
    print("H4", r["row"], ag, len(out), len(s), f"{100 * sum(s) / max(1, len(s)):.1f}", r["reported_acc_pct"])
    rows4 += out
write_part("H4", rows4)
