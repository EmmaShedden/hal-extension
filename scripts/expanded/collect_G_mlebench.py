"""Section G: MLE-bench (openai/mle-bench runs/<group>/*grading_report*.json; group -> experiment from
runs/run_group_experiments.csv, whose committed copy is a conflicted LFS pointer, so the LFS object
f3bb9bf7... was fetched). One run per runs.csv row (experiment); each seed of a competition is a trial
(seed order = report created_at). score = any_medal over the 75-competition split; complexity from experiments/splits."""
import csv, glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RAW, runs, write_part, ann

G = os.path.join(RAW, "G_mlebench")
EXP = {165: "models-o1-preview-aide", 166: "scaffolding-gpt4o-aide", 167: "models-claude35sonnet-aide",
       168: "models-llama-3.1-405B-instruct-aide", 169: "o1-preview-R&D-Agent"}
groups = {}
for r in csv.reader(open(os.path.join(G, "rge_new.csv"))):
    groups.setdefault(r[0].strip(), []).append(r[1].strip())
split = set(open(os.path.join(G, "experiments", "splits", "split75.txt")).read().split())
cx = {c: k for k in ("low", "medium", "high") for c in open(os.path.join(G, "experiments", "splits", f"{k}.txt")).read().split()}
rows = []
for r in runs():
    if not r["section"].startswith("G."):
        continue
    reps = []
    for g in groups[EXP[int(r["row"])]]:
        for f in glob.glob(os.path.join(G, "runs", g, "*grading_report*.json")):
            for c in json.load(open(f))["competition_reports"]:
                c["_group"] = g; reps.append(c)
    reps = [c for c in reps if c["competition_id"] in split]
    reps.sort(key=lambda c: (c["competition_id"], c.get("created_at") or "", c["_group"]))
    k = {}
    for c in reps:
        cid = c["competition_id"]; k[cid] = k.get(cid, 0) + 1
        rows.append(dict(source_url=r["source_url"], run_id=r["run_id"], task_id=cid, trial=k[cid], score=int(bool(c.get("any_medal"))),
                         annotations=ann(run_group=c["_group"], complexity=cx.get(cid), gold=int(bool(c.get("gold_medal"))),
                                         silver=int(bool(c.get("silver_medal"))), bronze=int(bool(c.get("bronze_medal"))),
                                         valid_submission=int(bool(c.get("valid_submission"))), raw_score=c.get("score"))))
    n = sum(1 for c in reps); med = sum(bool(c.get("any_medal")) for c in reps)
    print(r["row"], EXP[int(r["row"])], "comps", len(k), "attempts", n, "seeds/comp", min(k.values()), max(k.values()),
          f"{100 * med / n:.1f}", r["reported_acc_pct"])
write_part("G", rows)
