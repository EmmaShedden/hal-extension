"""Per-task tokens and LLM-call counts from HAL's per-call Weave logs (raw_logging_results), with the 2x double count
removed.

HAL's leaderboard notice (2026-10-05): "Nested trace spans counted the same API response twice, so affected models are
inflated by exactly 2x. Models logged as a single span are unaffected." In the traces this is a wrapper call (e.g.
litellm.completion) whose child is the provider call (e.g. openai.chat.completions.create). Weave rolls the child's
usage up into the parent's summary, so summing usage over every call counts the response twice. HAL's total_usage is
that sum (checked on scicode tool-calling DeepSeek-R1: all-call sum == total_usage, leaf sum ~ half).

Per task, both sums are written:
  tokens_in_all / tokens_out_all / n_calls_all   every logged call (what HAL reports; what section A stores)
  tokens_in / tokens_out / n_calls               only calls with no usage-bearing child (one per API response)
  nested_calls                                   calls that have a usage-bearing child (dropped from the dedup sums)
  nested_mismatch                                nested calls whose usage != the sum of their children's
Calls without a task id inherit it from their nearest tagged ancestor; the rest are counted per run in
`untagged_calls`.

Usage: [HAL_REVISION=<commit>] python -I extract_hal_tokens.py <zip_list.txt> <out_dir> <tmp_dir> [n_workers]
  writes <out_dir>/<zip stem>.csv.gz per zip (cached), then concatenate with --merge <out_dir> <out.csv.gz>
"""
import base64, csv, glob, gzip, json, os, sys, time, urllib.request, zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

BASE = "https://huggingface.co/datasets/agent-evals/hal_traces/resolve/%s/"
REVISION = os.environ.get("HAL_REVISION", "main")
COLS = ["source_file", "task_id", "tokens_in", "tokens_out", "n_calls", "tokens_in_all", "tokens_out_all",
        "n_calls_all", "nested_calls", "nested_mismatch", "untagged_calls", "hal_total_in", "hal_total_out"]
IN_KEYS = ("prompt_tokens", "input_tokens")
OUT_KEYS = ("completion_tokens", "output_tokens")


def decrypt(blob):
    kdf = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=base64.b64decode(blob["salt"]), iterations=480000)
    return json.loads(Fernet(base64.urlsafe_b64encode(kdf.derive(b"hal1234"))).decrypt(base64.b64decode(blob["encrypted_data"])))


def usage_of(c):
    """Sum input/output tokens over every per-model usage dict in a Weave call record."""
    u = (c.get("summary") or {}).get("usage") or c.get("usage") or {}
    ti = to = 0
    if isinstance(u, dict):
        for v in (u.values() if all(isinstance(v, dict) for v in u.values()) else [u]):
            if isinstance(v, dict):
                ti += sum(v.get(k) or 0 for k in IN_KEYS if isinstance(v.get(k), (int, float)))
                to += sum(v.get(k) or 0 for k in OUT_KEYS if isinstance(v.get(k), (int, float)))
    return ti, to


def summarise(name, d):
    calls = d.get("raw_logging_results") or []
    if isinstance(calls, dict):
        calls = calls.get("calls") or list(calls.values())
    calls = [c for c in calls if isinstance(c, dict)]
    byid = {c.get("id"): c for c in calls if c.get("id") is not None}
    use = {id(c): usage_of(c) for c in calls}
    kids = defaultdict(list)
    for c in calls:
        if c.get("parent_id") in byid:
            kids[c["parent_id"]].append(c)

    def task_of(c):
        seen = 0
        while c is not None and seen < 1000:
            t = c.get("weave_task_id") or (c.get("attributes") or {}).get("weave_task_id")
            if t is not None:
                return str(t)
            c = byid.get(c.get("parent_id")); seen += 1
        return None

    res = d.get("results") or {}
    tasks = set(map(str, res.get("successful_tasks") or [])) | set(map(str, res.get("failed_tasks") or []))
    raw = d.get("raw_eval_results")
    if isinstance(raw, dict):
        tasks |= set(map(str, raw))
    # tokens_in, tokens_out, n_calls, tokens_in_all, tokens_out_all, n_calls_all, nested_calls, nested_mismatch
    per = defaultdict(lambda: [0] * 8)
    untagged = 0
    for c in calls:
        t = task_of(c)
        if t is None:
            untagged += 1
            continue
        ti, to = use[id(c)]
        p = per[t]
        p[3] += ti; p[4] += to; p[5] += 1
        ks = [k for k in kids.get(c.get("id"), []) if any(use[id(k)])]
        if ks:
            p[6] += 1
            if (ti, to) != tuple(map(sum, zip(*(use[id(k)] for k in ks)))):
                p[7] += 1
        else:
            p[0] += ti; p[1] += to; p[2] += 1
    hal_in = hal_out = 0
    for v in (d.get("total_usage") or {}).values():
        if isinstance(v, dict):
            hal_in += sum(v.get(k) or 0 for k in IN_KEYS if isinstance(v.get(k), (int, float)))
            hal_out += sum(v.get(k) or 0 for k in OUT_KEYS if isinstance(v.get(k), (int, float)))
    return [[name, t] + (per[t] if t in per else [""] * 8) + [untagged, hal_in, hal_out] for t in sorted(tasks | set(per))]


def process(name, out_dir, tmp_dir):
    out = os.path.join(out_dir, name.replace(".zip", ".csv.gz"))
    if os.path.exists(out):
        return name, "cached"
    tmp = os.path.join(tmp_dir, name)
    for attempt in range(4):
        try:
            urllib.request.urlretrieve((BASE % REVISION) + name, tmp)
            break
        except Exception as e:
            if attempt == 3:
                return name, f"download failed: {e}"
            time.sleep(10 * (attempt + 1))
    try:
        rows = []
        with zipfile.ZipFile(tmp) as z:
            for m in z.namelist():
                blob = json.loads(z.read(m))
                d = decrypt(blob) if isinstance(blob, dict) and "encrypted_data" in blob else blob
                del blob
                if isinstance(d, dict) and "results" in d:
                    rows += summarise(name, d)
                del d
        with gzip.open(out + ".part", "wt", newline="") as f:
            w = csv.writer(f)
            w.writerow(COLS)
            w.writerows(rows)
        os.replace(out + ".part", out)
        return name, f"ok {len(rows)} tasks"
    except Exception as e:
        return name, f"error: {type(e).__name__}: {e}"
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def merge(out_dir, out_file):
    with gzip.open(out_file, "wt", newline="") as fo:
        w = csv.writer(fo)
        w.writerow(COLS)
        for f in sorted(glob.glob(os.path.join(out_dir, "*.csv.gz"))):
            r = csv.reader(gzip.open(f, "rt"))
            next(r)
            w.writerows(r)


if __name__ == "__main__":
    if sys.argv[1] == "--merge":
        merge(sys.argv[2], sys.argv[3])
        sys.exit(0)
    lst, out_dir, tmp_dir = sys.argv[1:4]
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(tmp_dir, exist_ok=True)
    names = open(lst).read().split()
    with ProcessPoolExecutor(n) as ex:
        futs = [ex.submit(process, x, out_dir, tmp_dir) for x in names]
        for i, fu in enumerate(as_completed(futs)):
            name, status = fu.result()
            print(f"[{i+1}/{len(futs)}] {status} {name}", flush=True)
