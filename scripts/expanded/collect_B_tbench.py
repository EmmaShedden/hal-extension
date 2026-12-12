"""Section B: Terminal-Bench 2.0 per-trial results from HF yoonholee/terminalbench-trajectories.
Run with python -I from the repo root after `hf download ... --local-dir data/expanded/raw/B_tbench`."""
import glob, json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
from common import RAW, VARIANT, runs, write_part, ann, norm_model

AGENT = {"Codex CLI": "codex", "Droid": "Factory Droid", "Terminus 2": "terminus-2", "Letta Code": "letta-code",
         "Claude Code": "claude-code", "OpenHands": "openhands", "Mini-SWE-Agent": "mini-swe-agent",
         "Simple Codex": "simple_codex", "SageAgent": "sage"}
df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(RAW, "B_tbench", "data", "*.parquet")))])
df["mkey"] = df.model.map(norm_model)
rows, report = [], []
for r in runs():
    if not r["section"].startswith("B."):
        continue
    agent, model = r["run_id"].split("__")
    sub = df[(df.agent == AGENT.get(agent, "?")) & (df.mkey == norm_model(model))]
    # All-sources variant (audit 2026-12-12): the HF dataset lists every trial of Terminus 2 / GPT-OSS-120B twice (once with
    # trial_id, once with an empty trial_id, same trial_name). Keep one row per trial_name, preferring a non-empty trial_id.
    # The dedicated archive (data/expanded_dedicated) was built without this step and is left as it was.
    if VARIANT == "":
        n0 = len(sub)
        sub = sub.assign(_pos=range(len(sub)), _noid=sub.trial_id.isna() | (sub.trial_id.astype(str).str.strip() == ""))
        sub = sub.sort_values("_noid", kind="stable").drop_duplicates("trial_name", keep="first").sort_values("_pos")
        if len(sub) < n0:
            print("dedup", r["run_id"], n0, "->", len(sub))
    report.append((r["run_id"], r["reported_acc_pct"], len(sub), round(100 * sub.reward.mean(), 1) if len(sub) else None))
    for _, t in sub.iterrows():
        try:
            steps = len(json.loads(t.steps)) if isinstance(t.steps, str) and t.steps else None
        except Exception:
            steps = None
        rows.append(dict(source_url=r["source_url"], run_id=r["run_id"], task_id=t.task_name, trial=t.trial_id, score=t.reward,
                         latency_s=t.duration_seconds, tokens_in=None if pd.isna(t.input_tokens) else int(t.input_tokens),
                         tokens_out=None if pd.isna(t.output_tokens) else int(t.output_tokens), steps=steps,
                         annotations=ann(cache_tokens=None if pd.isna(t.cache_tokens) else int(t.cache_tokens),
                                         cost_cents=None if pd.isna(t.cost_cents) else round(t.cost_cents, 3))))
for x in report:
    print(*x, sep="\t")
write_part("B", rows)
