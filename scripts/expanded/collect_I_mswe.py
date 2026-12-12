"""Section I1: Multi-SWE-bench (ByteDance-Seed, arXiv 2504.02605) Python split, 36 runs.
Sources (each in its own folder under data/expanded/raw):
  I1_mswe/python/<run>.zip       HF ByteDance-Seed/Multi-SWE-bench_trajs (trajectories only; no resolution flags,
                                 except a `score` field in some MSWE-agent .traj files)
  I1_mswe_exp/evaluation/python/verified/<folder>/results/results.json   GitHub multi-swe-bench/experiments:
                                 the official evaluation (`resolved` ids), plus index.json (all_ids, easy/medium/hard ids)
score = 1 if instance_id is in results.json `resolved`, else 0, over the 500 ids of index.json `all_ids`.
The 500 ids are exactly princeton-nlp/SWE-bench_Verified (checked below against data/expanded/raw/meta_swebv), so the
benchmark is SWE-bench Verified and shares task levels with sections C, D, I2 and HAL's Verified Mini.
steps: MSWE-agent = trajectory entries (= info.model_stats.api_calls); MopenHands = assistant turns in the per-instance
LLM-call log (messages of the logged call + its response); MagentLess = LLM responses in the pipeline .traj (all stages,
all samples). Tokens / time: the trajectories log 0 tokens and no timestamps per instance, so they stay empty.
Nine runs were renamed between the HF zips and the experiments repo (FOLDER below; matched on agent + model; their
metadata.yaml names agree, e.g. experiments 20250426_OpenHands_<model> is named "MopenHands + <model>" and holds the
results, while 20250426_MopenHands_<model> has only metadata.yaml).
Run: python -I scripts/expanded/collect_I_mswe.py"""
import glob, json, os, re, sys, zipfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
from common import RAW, runs, write_part, ann

ZIPS = os.path.join(RAW, "I1_mswe", "python")
EXP = os.path.join(RAW, "I1_mswe_exp", "evaluation", "python", "verified")
FOLDER = {"20250329_SWE-agent_Doubao-thinking-1.5": "20250426_SWE-agent_Doubao-1.5-thinking",
          "20250329_SWE-agent_Gemini-2.5-pro": "20250426_SWE-agent_Gemini-2.5-Pro",
          "20250329_SWE-agent_Llama-4-maverick": "20250426_SWE-agent_Llama-4-Maverick",
          "20250514_MagentLess_Doubao-1.5-thinking": "20250426_Agentless_Doubao-1.5-thinking",
          "20250514_MagentLess_Gemini-2.5-Pro": "20250426_Agentless_Gemini-2.5-Pro",
          "20250514_MagentLess_Llama-4-Maverick": "20250426_Agentless_Llama-4-Maverick",
          "20250514_MopenHands_Doubao-1.5-thinking": "20250426_OpenHands_Doubao-1.5-thinking",
          "20250514_MopenHands_Gemini-2.5-Pro": "20250426_OpenHands_Gemini-2.5-Pro",
          "20250514_MopenHands_Llama-4-Maverick": "20250426_OpenHands_Llama-4-Maverick"}

v = pd.read_parquet(glob.glob(os.path.join(RAW, "meta_swebv", "**", "*.parquet"), recursive=True)[0])
mini = set(pd.read_parquet(glob.glob(os.path.join(RAW, "meta_swebmini", "**", "*.parquet"), recursive=True)[0]).instance_id)
ix = json.load(open(os.path.join(EXP, "index.json")))
IDS = list(ix["all_ids"])
assert len(IDS) == 500 and set(IDS) == set(v.instance_id), "Multi-SWE-bench python ids are not SWE-bench Verified"
MDIFF = {i: d for d in ("easy", "medium", "hard") for i in ix[f"{d}_ids"]}
VDIFF = dict(zip(v.instance_id, v.difficulty))


def n_responses(o):
    """MagentLess .traj: count LLM responses over every stage (a list `response` = several samples)."""
    if isinstance(o, dict):
        if "response" in o and "prompt" in o:
            return len(o["response"]) if isinstance(o["response"], list) else 1
        return sum(n_responses(x) for x in o.values())
    if isinstance(o, list):
        return sum(n_responses(x) for x in o)
    return 0


def traj_iid(name):
    b = name.rstrip("/").split("/")
    f = b[-1]
    if f.endswith(".traj") or (f.endswith(".json") and "__" in f and len(b) > 1 and not b[-2].count("__")):
        iid = re.sub(r"\.(traj|json)$", "", f)
    else:                                     # OpenHands 20250329: <iid>/<model>-<timestamp>.json
        iid = b[-2]
    return iid.replace("_-", "__") if "__" not in iid else iid   # some MSWE-agent zips write astropy_-astropy-12907


rows = []
for r in runs():
    if not r["section"].startswith("I. Paper: Multi-SWE-bench"):
        continue
    stem = os.path.basename(r["run_id"]).removesuffix(".zip")
    folder = FOLDER.get(stem, stem)
    res = json.load(open(os.path.join(EXP, folder, "results", "results.json")))
    resolved = set(res["resolved"]); empty = set(res.get("empty_error_patch_ids") or [])
    assert res["total_instances"] == 500 and resolved <= set(IDS)
    z = zipfile.ZipFile(os.path.join(ZIPS, stem + ".zip"))
    per, kind, tscore = {}, None, {}
    for n in z.namelist():
        if n.endswith("/") or not (n.endswith(".traj") or n.endswith(".json")):
            continue
        j = json.loads(z.read(n)); iid = traj_iid(n)
        if "trajectory" in j:          # MSWE-agent
            kind = "MSWE-agent"; per[iid] = len(j["trajectory"])
            if "score" in j:
                tscore[iid] = int(j["score"])
        elif "messages" in j:          # MopenHands LLM-call log
            kind = "MopenHands"; per[iid] = sum(m.get("role") == "assistant" for m in j["messages"]) + 1
        else:                          # MagentLess pipeline
            kind = "MagentLess"; per[iid] = n_responses(j)
    assert set(per) <= set(IDS), (stem, sorted(set(per) - set(IDS))[:3])
    # the MSWE-agent .traj `score` (present for some instances) must agree with the official evaluation
    dis = [i for i, s in tscore.items() if s != int(i in resolved)]
    sdef = {"MSWE-agent": "agent turns (trajectory entries)", "MopenHands": "assistant turns (last LLM-call log)",
            "MagentLess": "LLM responses (pipeline traj)"}[kind]
    for i in IDS:
        rows.append(dict(source_url=r["source_url"], run_id=r["run_id"], task_id=i, trial=1, score=int(i in resolved),
                         steps=per.get(i), annotations=ann(folder=folder, mswe_difficulty=MDIFF.get(i), difficulty=VDIFF[i],
                                                           repo=i.split("__")[0], in_verified_mini=int(i in mini),
                                                           steps=sdef if i in per else None, no_traj=None if i in per else 1,
                                                           empty_patch=1 if i in empty else None)))
    print(r["row"], stem, "->", folder, kind, f"trajs={len(per)}", f"{100 * len(resolved) / 500:.2f}", r["reported_acc_pct"],
          f"traj-score n={len(tscore)} disagree={len(dis)}")
write_part("I1", rows)
