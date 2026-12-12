"""Section I2: six SWE-bench Verified submissions of the original agent papers (SWE-agent, OpenHands CodeAct 2.1,
Agentless 1.5, AutoCodeRover v2.0) in SWE-bench/experiments evaluation/verified/<folder>.
score: results/results.json `resolved` (the same clone as section C: data/expanded/raw/C_swebench_exp), over the 500
SWE-bench Verified ids. These folders have no per_instance_details.json; steps / tokens come from the public trajectories
(s3://swe-bench-submissions/verified/<folder>/trajs/, listed in data/expanded/raw/I2_swebench_exp/s3_trajs_listing.json
and downloaded to data/expanded/raw/I2_swebench_exp/s3/; AutoCodeRover's .py files were not downloaded):
  SWE-agent          steps = trajectory entries (= info.model_stats.api_calls); tokens = model_stats tokens_sent / received
  OpenHands 2.1      steps = assistant messages in the trajectory (no token counts in the file)
  AutoCodeRover v2.0 steps = assistant messages summed over every *_agent.json / review file of every attempt (no tokens)
  Agentless 1.5      steps = "Initializing a decoder model" lines in the instance log = LLM requests (each request may
                     return several samples; in the gpt-4o logs this equals the "Creating API request" count, the
                     Claude logs do not print API requests); tokens = summed prompt_tokens= / completion_tokens= of the
                     logged usage records (gpt-4o run only; the Claude run's logs carry no token counts)
No per-instance wall-clock time is recorded in any of these (left empty).
The truncated runs.csv folder name 20241202_agentless-1.5_claude-3.5-sonnet-20241022 is the exact folder name.
Run: python -I scripts/expanded/collect_I_swebench_repl.py"""
import glob, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
from common import RAW, runs, write_part, ann

EXP = os.path.join(RAW, "C_swebench_exp", "evaluation", "verified")
TRAJ = os.path.join(RAW, "I2_swebench_exp", "s3", "verified")
v = pd.read_parquet(glob.glob(os.path.join(RAW, "meta_swebv", "**", "*.parquet"), recursive=True)[0])
mini = set(pd.read_parquet(glob.glob(os.path.join(RAW, "meta_swebmini", "**", "*.parquet"), recursive=True)[0]).instance_id)
DIFF = dict(zip(v.instance_id, v.difficulty)); IDS = list(v.instance_id)
RE_PT, RE_CT = re.compile(r"prompt_tokens=(\d+)"), re.compile(r"completion_tokens=(\d+)")


def n_assistant(path):
    try:
        x = json.load(open(path))
    except Exception:
        return 0
    return sum(isinstance(m, dict) and m.get("role") == "assistant" for m in x) if isinstance(x, list) else 0


def per_instance(folder):
    d = os.path.join(TRAJ, folder, "trajs"); out = {}
    if "sweagent" in folder:
        for f in glob.glob(os.path.join(d, "*.traj")):
            j = json.load(open(f)); ms = j["info"].get("model_stats") or {}
            out[os.path.basename(f)[:-5]] = dict(steps=len(j["trajectory"]), tokens_in=ms.get("tokens_sent") or None,
                                                 tokens_out=ms.get("tokens_received") or None, cost_usd=ms.get("instance_cost"),
                                                 sdef="agent turns (trajectory entries)")
    elif "OpenHands" in folder:
        for f in glob.glob(os.path.join(d, "*.json")):
            out[os.path.basename(f)[:-5]] = dict(steps=n_assistant(f), sdef="assistant messages")
    elif "autocoderover" in folder:
        for iid in os.listdir(d):
            fs = [f for f in glob.glob(os.path.join(d, iid, "**", "*.json"), recursive=True)
                  if re.search(r"(_agent|review-patch_\d+-reproducer_\d+)\.json$", f)]
            out[iid] = dict(steps=sum(n_assistant(f) for f in fs), sdef="assistant messages (all agents, all attempts)")
    elif "agentless" in folder:
        for f in glob.glob(os.path.join(d, "*.log")):
            n = ti = to = 0
            with open(f, errors="replace") as fh:
                for line in fh:
                    if "Initializing a decoder model" in line:
                        n += 1
                    if "prompt_tokens=" in line:
                        ti += sum(int(x) for x in RE_PT.findall(line)); to += sum(int(x) for x in RE_CT.findall(line))
            out[os.path.basename(f)[:-4]] = dict(steps=n, tokens_in=ti or None, tokens_out=to or None, sdef="LLM requests (decoder-model inits in log)")
    return out


rows = []
for r in runs():
    if not r["section"].startswith("I. Paper: SWE-bench replication"):
        continue
    folder = r["run_id"].split("/")[-1]
    assert os.path.isdir(os.path.join(EXP, folder)), folder
    res = set(json.load(open(os.path.join(EXP, folder, "results", "results.json")))["resolved"])
    assert res <= set(IDS)
    per = per_instance(folder)
    assert set(per) <= set(IDS), folder
    for i in IDS:
        p = per.get(i, {})
        rows.append(dict(source_url=r["source_url"], run_id=r["run_id"], task_id=i, trial=1, score=int(i in res), steps=p.get("steps"),
                         tokens_in=p.get("tokens_in"), tokens_out=p.get("tokens_out"),
                         annotations=ann(folder=folder, difficulty=DIFF[i], repo=i.split("__")[0], in_verified_mini=int(i in mini),
                                         cost_usd=p.get("cost_usd"), steps=p.get("sdef"), no_traj=None if p else 1)))
    print(r["row"], folder, f"trajs={len(per)}", f"{100 * len(res) / 500:.2f}", r["reported_acc_pct"])
write_part("I2", rows)
