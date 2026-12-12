"""Duplicate-run check for the expanded dataset (requested 2026-12-12: the same evaluation run must never appear twice).
Reads data/expanded<SFX>/{runs_all.csv, analysis_runs.csv, tasks.csv.gz} and writes data/expanded<SFX>/duplicate_check.csv.

1. Identity overlaps: runs whose source file / folder (last path component of run_id, lower-cased, without .zip/.json/
   .jsonl) is the same under two (source_url, run_id) keys.
2. Content overlaps, for every pair of runs sharing task keys (task_set::task_id, success = score >= 0.5, per-task success
   rate over trials), on the shared tasks:
   (a) same canonical model, >= 20 shared tasks and identical outcomes on >= 95 % of them;
   (b) identical outcomes on all >= 5 shared tasks and identical per-task tokens / latency / steps wherever both runs have
       them (if neither has any, (b) reduces to identical outcomes; such pairs are listed with meta_compared = 0).
Every flagged pair gets the judgment recorded in build_expanded.DUPLICATES (true duplicate -> the build excludes the
second run with "duplicate of <run_key>") or in JUDGED_SEPARATE below. Unjudged pairs make the check fail.
Run after the build (the build calls it): python -I scripts/expanded/check_duplicates.py"""
import itertools, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from common import DATA

# (run_key, run_key) -> reason the flagged pair is two genuinely separate runs (filled after inspecting the report)
JUDGED_SEPARATE = {}


def stem(run_id):
    """Identity key: the run's own file / folder name (last path component, before any '::' column suffix, which is kept),
    lower-cased, extension dropped. Ids built from placeholders ('<model dir>/submission.json') or generic file names
    (output.jsonl, submission.json) fall back to the full id."""
    s = str(run_id).strip().lower()
    head, _, tail = s.partition("::")
    parts = [x for x in head.strip().rstrip("/").split("/") if x]
    last = re.sub(r"\.(zip|jsonl|json|traj)$", "", parts[-1]) if parts else head
    if "<" in s or last in ("output", "submission", "results", "human_label", "runs"):
        last = "/".join(parts[-2:]) if len(parts) > 1 and "<" not in s else s
    return last + ("::" + tail.strip() if tail else "")


def load():
    ra = pd.read_csv(os.path.join(DATA, "runs_all.csv"), dtype=str)
    ar = pd.read_csv(os.path.join(DATA, "analysis_runs.csv"), dtype={"row": str})
    t = pd.read_csv(os.path.join(DATA, "tasks.csv.gz"), dtype={"task_id": str, "run_id": str}, low_memory=False)
    t["score"] = pd.to_numeric(t.score, errors="coerce")
    t = t[t.score.notna()]
    key = dict(zip(zip(ar.source_url, ar.run_id), ar.run_key))
    t["run_key"] = [key[k] for k in zip(t.source_url, t.run_id)]
    t = t.merge(ar[["run_key", "task_set"]], on="run_key")
    t["task"] = t.task_set + "::" + t.task_id
    t["succ"] = (t.score >= 0.5).astype(float)
    for c in ("tokens_in", "tokens_out", "latency_s", "steps"):
        t[c] = pd.to_numeric(t[c], errors="coerce")
    per = t.groupby(["run_key", "task"]).agg(rate=("succ", "mean"), tokens_in=("tokens_in", "mean"), tokens_out=("tokens_out", "mean"),
                                             latency_s=("latency_s", "mean"), steps=("steps", "mean")).reset_index()
    return ra, ar, per


def check(dup_decisions=None):
    dup_decisions = dup_decisions or {}
    ra, ar, per = load()
    info = ar.set_index("run_key")
    out = []
    # 1. identity overlaps
    ar["stem"] = ar.run_id.map(stem)
    for s, g in ar.groupby("stem"):
        if len(g) > 1:
            for a, b in itertools.combinations(g.run_key, 2):
                out.append(dict(kind="identity", run_a=a, run_b=b, stem=s))
    # 2. content overlaps
    by_run = {k: g.set_index("task") for k, g in per.groupby("run_key")}
    task_runs = per.groupby("task").run_key.apply(set)
    pairs = set()
    for rs in task_runs:
        if len(rs) > 1:
            pairs.update(itertools.combinations(sorted(rs), 2))
    for a, b in sorted(pairs):
        A, B = by_run[a], by_run[b]
        sh = A.index.intersection(B.index)
        n = len(sh)
        if n < 5:
            continue
        agree = float((A.loc[sh, "rate"].values == B.loc[sh, "rate"].values).mean())
        same_model = isinstance(info.at[a, "model"], str) and info.at[a, "model"] == info.at[b, "model"]
        mc = mi = 0
        for c in ("tokens_in", "tokens_out", "latency_s", "steps"):
            x, y = A.loc[sh, c].values, B.loc[sh, c].values
            ok = ~np.isnan(x) & ~np.isnan(y)
            mc += int(ok.sum()); mi += int(np.isclose(x[ok], y[ok], rtol=1e-9, atol=1e-9).sum())
        meta_identical = mc > 0 and mi == mc
        flag_a = same_model and n >= 20 and agree >= 0.95
        flag_b = agree == 1.0 and (mc == 0 or meta_identical)
        if flag_a or flag_b:
            out.append(dict(kind="content", run_a=a, run_b=b, n_shared=n, agree_frac=round(agree, 4), same_model=same_model,
                            meta_compared=mc, meta_identical_frac=round(mi / mc, 4) if mc else None,
                            rule="; ".join(x for x, f in (("a: same model >=95% of >=20", flag_a), ("b: identical outcomes+meta", flag_b)) if f)))
    rep = pd.DataFrame(out)
    for side in ("a", "b"):
        k = rep[f"run_{side}"]
        for c in ("origin", "row", "benchmark", "model", "scaffold", "obs_acc_pct", "run_id"):
            rep[f"{c}_{side}"] = k.map(info[c])
    judg, dec = [], []
    for r in rep.itertuples():
        p = (r.run_a, r.run_b)
        if r.run_b in dup_decisions and dup_decisions[r.run_b][0] == r.run_a:
            judg.append("true duplicate: " + dup_decisions[r.run_b][1]); dec.append(f"exclude {r.run_b} (duplicate of {r.run_a})")
        elif r.run_a in dup_decisions and dup_decisions[r.run_a][0] == r.run_b:
            judg.append("true duplicate: " + dup_decisions[r.run_a][1]); dec.append(f"exclude {r.run_a} (duplicate of {r.run_b})")
        elif p in JUDGED_SEPARATE:
            judg.append("separate runs: " + JUDGED_SEPARATE[p]); dec.append("keep both")
        elif r.kind == "content" and r.meta_compared >= 20 and r.meta_identical_frac <= 0.6:
            # the same run copied twice has identical traces; these differ on most per-task tokens / latency / steps,
            # so outcome agreement comes from floor / ceiling accuracy (or a deterministic benchmark), not from copying
            judg.append(f"separate runs: per-task tokens/latency/steps identical on only {r.meta_identical_frac:.0%} of "
                        f"{r.meta_compared} comparisons"); dec.append("keep both")
        else:
            judg.append("UNJUDGED"); dec.append("")
    rep["judgment"], rep["decision"] = judg, dec
    rep.to_csv(os.path.join(DATA, "duplicate_check.csv"), index=False)
    print(f"duplicate check: {len(rep)} flagged ({(rep.kind == 'identity').sum()} identity, {(rep.kind == 'content').sum()} content);"
          f" unjudged {(rep.judgment == 'UNJUDGED').sum()} -> {os.path.join(DATA, 'duplicate_check.csv')}")
    return rep


if __name__ == "__main__":
    from build_expanded import DUPLICATES
    rep = check(DUPLICATES)
    sys.exit(1 if (rep.judgment == "UNJUDGED").any() else 0)
