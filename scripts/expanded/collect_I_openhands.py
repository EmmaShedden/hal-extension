"""Section I3: OpenHands CodeActAgent v1.9 on SWE-bench Lite (300 test instances), HF OpenHands/openhands-evaluation-outputs
outputs/SWE-bench_Lite-test/CodeActAgent/<folder>/ (downloaded to data/expanded/raw/I3_openhands).
score = 1 if instance_id is in report.json `resolved_ids`; one output.jsonl line per instance:
steps = agent actions in `history` (pairs whose action source is "agent"); latency_s = last minus first history timestamp
(annotated latency=history timestamps); tokens are not recorded (metrics hold costs only: cost_usd and the number of LLM
calls = len(metrics.costs) go to annotations). All 300 instances are kept; the build maps SWE-bench Lite onto the shared
SWE-bench task set, so the Lite ids that are also Verified instances share task levels with Verified / Verified Mini.
Run: python -I scripts/expanded/collect_I_openhands.py"""
import glob, json, os, sys
from datetime import datetime
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
from common import RAW, runs, write_part, ann

B = os.path.join(RAW, "I3_openhands")
v = set(pd.read_parquet(glob.glob(os.path.join(RAW, "meta_swebv", "**", "*.parquet"), recursive=True)[0]).instance_id)
mini = set(pd.read_parquet(glob.glob(os.path.join(RAW, "meta_swebmini", "**", "*.parquet"), recursive=True)[0]).instance_id)


def ts(x):
    try:
        return datetime.fromisoformat(x).timestamp()
    except Exception:
        return None


rows = []
for r in runs():
    if not r["section"].startswith("I. Paper: OpenHands"):
        continue
    d = os.path.join(B, os.path.dirname(r["run_id"]))
    rep = json.load(open(os.path.join(d, "report.json")))
    res = set(rep["resolved_ids"]); empty = set(rep.get("empty_patch_ids") or [])
    meta = json.load(open(os.path.join(d, "metadata.json")))
    n = 0
    for line in open(os.path.join(d, "output.jsonl")):
        j = json.loads(line); iid = j["instance_id"]; n += 1
        h = j.get("history") or []
        steps = sum(1 for p in h if isinstance(p, list) and p and isinstance(p[0], dict) and p[0].get("source") == "agent")
        t = [ts(e.get("timestamp")) for p in h for e in (p if isinstance(p, list) else [p]) if isinstance(e, dict) and e.get("timestamp")]
        t = [x for x in t if x]
        m = j.get("metrics") or {}
        rows.append(dict(source_url=r["source_url"], run_id=r["run_id"], task_id=iid, trial=1, score=int(iid in res),
                         latency_s=round(max(t) - min(t), 3) if len(t) > 1 else None, steps=steps,
                         annotations=ann(folder=os.path.basename(d), repo=iid.split("__")[0], in_verified=int(iid in v),
                                         in_verified_mini=int(iid in mini), cost_usd=m.get("accumulated_cost"),
                                         llm_calls=len(m.get("costs") or []) or None, steps="agent actions",
                                         latency="history timestamps", empty_patch=1 if iid in empty else None,
                                         error=1 if j.get("error") else None, model=meta["llm_config"]["model"])))
    assert n == rep["total_instances"] == 300
    print(r["row"], os.path.basename(d), meta["llm_config"]["model"], meta.get("start_time"), n, f"{100 * len(res) / n:.2f}",
          r["reported_acc_pct"], "in Verified:", len({x['task_id'] for x in rows[-n:]} & v))
write_part("I3", rows)
