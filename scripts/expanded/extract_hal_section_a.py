"""Section A (HAL post-paper uploads): stream each zip from HF agent-evals/hal_traces, decrypt with hal-harness's
public password, and write one row per task: score, latency, summed tokens and LLM-call count (steps).

Usage: python -I extract_hal_section_a.py <zip_list.txt> <out_dir> <tmp_dir> [n_workers]
Writes <out_dir>/<zip stem>.csv.gz (cached per zip).
"""
import base64, csv, gzip, json, os, sys, time, urllib.request, zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

BASE = "https://huggingface.co/datasets/agent-evals/hal_traces/resolve/main/"
COLS = ["run_id", "task_id", "trial", "score", "latency_s", "tokens_in", "tokens_out", "steps", "annotations"]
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


def latency(v):
    if isinstance(v, dict):
        return v.get("total_time", "")
    return v if isinstance(v, (int, float)) else ""


def rows_for(name, d):
    res = d.get("results") or {}
    succ = set(map(str, res.get("successful_tasks") or []))
    fail = set(map(str, res.get("failed_tasks") or []))
    raw = d.get("raw_eval_results") or {}
    tasks = succ | fail | (set(map(str, raw)) if isinstance(raw, dict) else set())
    lat = res.get("latencies") or {}
    calls = d.get("raw_logging_results") or []
    if isinstance(calls, dict):
        calls = calls.get("calls") or list(calls.values())
    per = {}
    for c in calls:
        if not isinstance(c, dict):
            continue
        t = c.get("weave_task_id") or (c.get("attributes") or {}).get("weave_task_id")
        if t is None:
            continue
        p = per.setdefault(str(t), [0, 0, 0])
        ti, to = usage_of(c)
        p[0] += 1; p[1] += ti; p[2] += to
    out = []
    for t in sorted(tasks):
        p = per.get(t)
        out.append([name, t, 1, 1 if t in succ else 0, latency(lat.get(t)) if isinstance(lat, dict) else "",
                    p[1] if p else "", p[2] if p else "", p[0] if p else "", "steps=LLM calls;cost_flag_2x_possible=1"])
    return out


def process(name, out_dir, tmp_dir):
    out = os.path.join(out_dir, name.replace(".zip", ".csv.gz"))
    if os.path.exists(out):
        return name, "cached"
    tmp = os.path.join(tmp_dir, name)
    for attempt in range(4):
        try:
            urllib.request.urlretrieve(BASE + name, tmp); break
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
                    rows += rows_for(name, d)
                del d
        with gzip.open(out + ".part", "wt", newline="") as f:
            w = csv.writer(f); w.writerow(COLS); w.writerows(rows)
        os.replace(out + ".part", out)
        return name, f"ok {len(rows)} tasks"
    except Exception as e:
        return name, f"error: {type(e).__name__}: {e}"
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


if __name__ == "__main__":
    lst, out_dir, tmp_dir = sys.argv[1:4]
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    os.makedirs(out_dir, exist_ok=True); os.makedirs(tmp_dir, exist_ok=True)
    names = open(lst).read().split()
    with ProcessPoolExecutor(n) as ex:
        futs = [ex.submit(process, x, out_dir, tmp_dir) for x in names]
        for i, fu in enumerate(as_completed(futs)):
            name, status = fu.result()
            print(f"[{i+1}/{len(futs)}] {status} {name}", flush=True)
