"""Shared helpers for the expanded-dataset collectors (scripts/expanded/collect_*.py).
Every collector writes data/expanded/parts/<section>.csv.gz in the tasks.csv schema below,
keyed to expanded_dataset/runs.csv by (source_url, run_id)."""
import csv, gzip, os, re
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = lambda *a: os.path.join(ROOT, *a)
RAW = P("data", "expanded", "raw")
COLS = ["source_url", "run_id", "task_id", "trial", "score", "latency_s", "tokens_in", "tokens_out", "steps", "annotations"]


def runs():
    with open(P("expanded_dataset", "runs.csv"), newline="") as f:
        return list(csv.DictReader(f))


def write_part(name, rows):
    os.makedirs(P("data", "expanded", "parts"), exist_ok=True)
    out = P("data", "expanded", "parts", f"{name}.csv.gz")
    with gzip.open(out, "wt", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore"); w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in COLS})
    print(f"wrote {out}: {len(rows)} rows")


def ann(**kw):
    return ";".join(f"{k}={v}" for k, v in kw.items() if v not in (None, ""))


def norm_model(s):
    """Loose model key for matching source strings: lowercase, drop provider/date suffixes, '.'->'-'."""
    s = s.lower().split("@")[0].split("/")[-1]
    s = re.sub(r"-20\d{6}$", "", s)
    s = s.replace(" ", "-").replace(".", "-").replace("_", "-")
    s = s.replace("-preview", "")
    s = re.sub(r"^claude-(\d)-(\d)-(sonnet|opus|haiku)", r"claude-\3-\1-\2", s)
    return s
