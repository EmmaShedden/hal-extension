"""Section E: tau2-bench (airline/retail/telecom) and tau3 banking_knowledge simulations from the public Sierra S3
bucket (submissions/<dir>/trajectories/<file>, file names from submission.json). score = reward_info.reward;
steps = assistant messages; tokens summed over assistant-message usage; latency = duration."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RAW, runs, write_part, ann

# runs.csv model -> submission dir (Sierra-run v1.0.1 submissions with trajectories; Qwen3-Max-Thinking-Preview is the
# Qwen-submitted v0.1.3 run, the only one for that model with trajectories)
DIR = {"Claude Opus 4.5": "claude-opus-4-5_sierra_2026-02-26", "Claude Sonnet 4.5": "claude-sonnet-4-5_sierra_2026-02-26",
       "GPT-5.2": "gpt-5-2_sierra_2026-02-26", "Gemini 3 Pro": "gemini-3-pro_sierra_2026-03-02",
       "Gemini 3 Flash": "gemini-3-flash_sierra_2026-03-02", "GLM-5": "glm-5-think_sierra_2026-03-02",
       "Qwen3-Max-Thinking-Preview": "qwen3-max_qwen_2025-10-30", "Qwen3.5-397B-A17B": "qwen3.5-397b-a17b-think_sierra_2026-03-02",
       "Claude Opus 5": "claude-opus-5_sierra_2026-08-04"}
SUB = os.path.join(RAW, "E_tau2", "web", "leaderboard", "public", "submissions")


def lit(x):
    """Fields are stored as Python-repr strings; parse safely without eval."""
    import ast
    if isinstance(x, str):
        try:
            return ast.literal_eval(x)
        except Exception:
            return x
    return x


def num(x):
    try:
        return float(x)
    except Exception:
        return None


rows = []
for r in runs():
    if not r["section"].startswith("E."):
        continue
    dom = "banking_knowledge" if "banking" in r["benchmark"] else r["run_id"].split("::")[-1].strip()
    d = DIR[r["model"]]
    sub = json.load(open(os.path.join(SUB, d, "submission.json")))
    j = json.load(open(os.path.join(RAW, "E_traj", d, f"{dom}.json")))
    info = lit(j.get("info")) if not isinstance(j.get("info"), dict) else j["info"]
    commit = info.get("git_commit") if isinstance(info, dict) else None
    rw = []
    for s in j["simulations"]:
        ri = lit(s.get("reward_info")); reward = ri.get("reward") if isinstance(ri, dict) else None
        msgs = lit(s.get("messages")) or []
        am = [m for m in msgs if isinstance(m, dict) and m.get("role") == "assistant"]
        ti = to = 0; have = False
        for m in am:
            u = lit(m.get("usage"))
            if isinstance(u, dict):
                have = True; ti += u.get("prompt_tokens") or u.get("input_tokens") or 0; to += u.get("completion_tokens") or u.get("output_tokens") or 0
        rw.append(reward if reward is not None else 0)
        rows.append(dict(source_url=r["source_url"], run_id=r["run_id"], task_id=s["task_id"], trial=s.get("trial"),
                         score=reward, latency_s=num(s.get("duration")), tokens_in=ti if have else None, tokens_out=to if have else None,
                         steps=len(am), annotations=ann(domain=dom, submission=d, git_commit=commit, agent_cost=s.get("agent_cost"),
                                                        termination=s.get("termination_reason"), steps="assistant messages")))
    acc, rep = 100 * sum(rw) / max(1, len(rw)), sub["results"][dom]["pass_1"]
    if abs(acc - rep) > 1:   # e.g. Gemini 3 Flash airline: file from evaluator commit 5a629d1 (2026-02-28), headline from a later grade
        for x in rows[-len(rw):]:
            x["annotations"] += f";reported_pass1_mismatch={rep}"
    print(r["row"], d, dom, len(rw), f"{acc:.2f}", rep)
write_part("E", rows)
