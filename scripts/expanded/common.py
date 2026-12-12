"""Shared helpers for the expanded-dataset collectors (scripts/expanded/collect_*.py).
Every collector writes data/expanded/parts/<section>.csv.gz in the tasks.csv schema below,
keyed to expanded_dataset/runs.csv by (source_url, run_id)."""
import csv, gzip, os, re
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = lambda *a: os.path.join(ROOT, *a)
# EXP_VARIANT (env): "" = all sources (incidental_sources/runs.csv, a superset of the dedicated list); "dedicated" = dedicated only.
# Raw downloads are shared (data/expanded/raw); parts and built tables go to data/expanded<suffix>.
VARIANT = os.environ.get("EXP_VARIANT", "")
assert VARIANT in ("", "dedicated"), VARIANT
SFX = "_dedicated" if VARIANT == "dedicated" else ""
RUNS_CSV = P("expanded_dataset", "dedicated_sources" if VARIANT == "dedicated" else "incidental_sources", "runs.csv")
DATA = P("data", "expanded" + SFX)
RAW = P("data", "expanded", "raw")
COLS = ["source_url", "run_id", "task_id", "trial", "score", "latency_s", "tokens_in", "tokens_out", "steps", "annotations"]


def runs():
    with open(RUNS_CSV, newline="") as f:
        return list(csv.DictReader(f))


def write_part(name, rows):
    os.makedirs(os.path.join(DATA, "parts"), exist_ok=True)
    out = os.path.join(DATA, "parts", f"{name}.csv.gz")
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


def reuse_dedicated_part(name, section_prefix):
    """Offline cache for collectors whose sources are slow network range reads (D: 2 GB Inspect zips, F: 1-9 GB OSWorld
    zips). For the all-sources variant, copy data/expanded_dedicated/parts/<name>.csv.gz (built by the same collector from
    the same runs) and re-key source_url by run_id to the current runs.csv. The per-task content is unchanged: the rows of
    these sections are identical in both runs.csv files apart from section D's source_url
    (https://epoch.ai/data/benchmarks.csv -> https://epoch.ai/benchmarks/swe-bench-verified). Used by `--from-dedicated`."""
    assert VARIANT == "", "only meaningful for the all-sources variant"
    url = {}
    for r in runs():
        if r["section"].startswith(section_prefix):
            assert url.setdefault(r["run_id"], r["source_url"]) == r["source_url"], r["run_id"]
    src = P("data", "expanded_dedicated", "parts", f"{name}.csv.gz")
    with gzip.open(src, "rt", newline="") as f:
        rows = list(csv.DictReader(f))
    ids = {r["run_id"] for r in rows}
    assert ids == set(url), (sorted(ids ^ set(url))[:5])
    changed = sum(r["source_url"] != url[r["run_id"]] for r in rows)
    for r in rows:
        r["source_url"] = url[r["run_id"]]
    print(f"{name}: reused {src} ({len(ids)} runs); source_url re-keyed on {changed} rows")
    write_part(name, rows)
