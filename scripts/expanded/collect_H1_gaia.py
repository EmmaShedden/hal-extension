"""Section H1: GAIA official leaderboard (gated HF gaia-benchmark/submissions_public). Needs an HF token whose account
accepted the dataset terms. Each runs.csv folder "<org>/<model>/" is confirmed with list_repo_files (folder names in
runs.csv are inferred, except Alita v2.1); its 2023_validation_scored_*.jsonl (latest if several) gives one line per
task with a bool/0-1 `score`. Run: python -I scripts/expanded/collect_H1_gaia.py"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from huggingface_hub import HfApi, hf_hub_download
from common import RAW, runs, write_part, ann

REPO = "gaia-benchmark/submissions_public"
api = HfApi()
files = api.list_repo_files(REPO, repo_type="dataset")
scored = [f for f in files if "2023_validation_scored" in f and f.endswith(".jsonl")]
norm = lambda s: "".join(ch for ch in s.lower() if ch.isalnum())
rows, miss = [], []
for r in runs():
    if "GAIA official" not in r["section"]:
        continue
    folder = r["run_id"].strip().rstrip("/")
    hits = sorted(f for f in scored if f.startswith(folder + "/"))
    if not hits:   # folder inferred from org/model names: fall back to a normalised match on the path
        hits = sorted(f for f in scored if norm(os.path.dirname(f)) == norm(folder))
    if not hits:
        miss.append(folder); print("H1 MISSING", r["row"], folder); continue
    fn = hits[-1]
    local = hf_hub_download(REPO, fn, repo_type="dataset", local_dir=os.path.join(RAW, "H1_gaia"))
    acc = []
    for line in open(local):
        if not line.strip():
            continue
        j = json.loads(line); s = j.get("score")
        s = 1 if s in (True, 1, "1", "True", "true") else 0
        acc.append(s)
        rows.append(dict(source_url=r["source_url"], run_id=r["run_id"], task_id=j["task_id"], trial=1, score=s,
                         annotations=ann(file=fn)))
    print("H1", r["row"], fn, len(acc), f"{100 * sum(acc) / max(1, len(acc)):.2f}", r["reported_acc_pct"])
write_part("H1", rows)
print("missing folders:", miss)
