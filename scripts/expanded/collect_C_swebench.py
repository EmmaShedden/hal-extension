"""Section C: SWE-bench Verified (500) per-instance resolution for mini-SWE-agent and live-SWE-agent runs.
Sources: SWE-bench/experiments per_instance_details.json (resolved, api_calls, cost); for folders whose
per_instance file is missing or broken, the public S3 logs/<id>/report.json; for 3 live-SWE-agent runs not in the
experiments repo, HF livesweagent/<model>_swebench_verified_traj eval_result.json."""
import glob, json, os, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
from common import RAW, runs, write_part, ann

EXP = os.path.join(RAW, "C_swebench_exp", "evaluation", "verified")
S3 = "https://swe-bench-submissions.s3.amazonaws.com/bash-only/%s/logs/%s/report.json"
# runs.csv row -> source folder (matched on scaffold version, model, effort and resolved rate; see REPORT §6)
FOLDER = {100: "20260217_mini-v2.0.0_claude-4-5-opus-high", 101: "20260217_mini-v2.0.0_gemini-3-flash-high",
          102: "20260217_mini-v2.0.0_claude-4-6-opus", 103: "20251124_mini-v1.16.0_claude-opus-4-5-20251101",
          104: "20251118_mini-v1.15.0_gemini-3-pro-preview-20251118", 105: "20260219_mini-v2.0.0_gpt-5-2-codex",
          106: "20260217_mini-v2.0.0_gpt-5-2-high", 107: "20260217_mini-v2.0.0_claude-4-5-sonnet-high",
          108: "20260226_mini-v2.0.0_gemini-3-pro-high", 109: "20250802_mini-v1.0.0_claude-4-opus-20250514",
          110: "20260217_mini-v2.0.0_claude-4-5-haiku-high", 111: "20251124_mini-v1.16.0_gpt-5.1-codex",
          112: "20250807_mini-v1.7.0_gpt-5", 113: "20251124_mini-v1.17.0_minimax-m2", 114: "20250807_mini-v1.7.0_gpt-5-mini",
          115: "20250807_mini-v1.7.0_gpt-5-nano", 116: "20250807_mini-v1.7.0_gpt-oss-120b",
          117: "20251215_livesweagent_claude-opus-4-5", 118: "20251120_livesweagent_gemini-3-pro-preview",
          119: "hf:claude-sonnet-4-5", 120: "hf:gpt-5", 121: "hf:gpt-5-mini"}
S3_ONLY = {105, 108}   # per_instance_details.json absent (105) or every resolved flag False although metadata says 69.6 % (108)

v = pd.read_parquet(glob.glob(os.path.join(RAW, "meta_swebv", "**", "*.parquet"), recursive=True)[0])
mini = set(pd.read_parquet(glob.glob(os.path.join(RAW, "meta_swebmini", "**", "*.parquet"), recursive=True)[0]).instance_id)
DIFF = dict(zip(v.instance_id, v.difficulty)); IDS = list(v.instance_id)


def s3_report(folder, iid):
    for a in range(3):
        try:
            with urllib.request.urlopen(S3 % (folder, iid), timeout=60) as r:
                return iid, json.load(r).get("resolved")
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return iid, None
        except Exception:
            pass
    return iid, "ERR"


rows = []
for r in runs():
    if not r["section"].startswith("C."):
        continue
    row = int(r["row"]); src = FOLDER[row]; per = {}
    if src.startswith("hf:"):
        j = json.load(open(os.path.join(RAW, "C_live_hf", src[3:], "eval_result.json")))
        res = set(j["resolved_ids"]); per = {i: {"resolved": i in res} for i in IDS}
    elif row in S3_ONLY:
        with ThreadPoolExecutor(32) as ex:
            got = dict(ex.map(lambda i: s3_report(src, i), IDS))
        assert "ERR" not in got.values(), src
        per = {i: {"resolved": bool(got[i])} for i in IDS}       # no report.json = not evaluated / empty patch = unresolved
    else:
        pf = os.path.join(EXP, src, "per_instance_details.json")
        if os.path.exists(pf):
            per = json.load(open(pf))
        else:
            res = set(json.load(open(os.path.join(EXP, src, "results", "results.json")))["resolved"])
            per = {i: {"resolved": i in res} for i in IDS}
    n_res = sum(bool(per.get(i, {}).get("resolved")) for i in IDS)
    print(row, src, f"{100 * n_res / 500:.1f}", r["reported_acc_pct"])
    for i in IDS:
        p = per.get(i, {})
        rows.append(dict(source_url=r["source_url"], run_id=r["run_id"], task_id=i, trial=1, score=int(bool(p.get("resolved"))),
                         steps=p.get("api_calls"), annotations=ann(folder=src, difficulty=DIFF[i], repo=i.split("__")[0],
                                                                    in_verified_mini=int(i in mini), cost_usd=p.get("cost"),
                                                                    steps="LLM API calls" if p.get("api_calls") is not None else None)))
write_part("C", rows)
