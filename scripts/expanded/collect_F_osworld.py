"""Section F: OSWorld-Verified per-task results from HF xlangai/ubuntu_osworld_verified_trajs. Reads each zip's
central directory by HTTP range requests and fetches only <...>/<domain>/<task_id>/result.txt and traj.jsonl
(the zips are 1-9 GB, mostly screenshots). score = result.txt in [0,1]; steps = traj.jsonl lines;
latency = last minus first step timestamp where present; annotations = domain.
All-sources variant without network: `--from-dedicated` copies the dedicated part (common.reuse_dedicated_part)."""
import io, json, os, re, struct, sys, urllib.request, zlib
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if "--from-dedicated" in sys.argv:
    from common import reuse_dedicated_part
    reuse_dedicated_part("F", "F."); sys.exit(0)
import zipfile
from remote_zip import HTTPRangeFile
from common import runs, write_part, ann

BASE = "https://huggingface.co/datasets/xlangai/ubuntu_osworld_verified_trajs/resolve/main/"


def get_range(url, a, b):
    for k in range(5):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except Exception:
            if k == 4:
                raise


def member(url, zi):
    raw = get_range(url, zi.header_offset, zi.header_offset + 30 + 1024 + zi.compress_size)
    n, m = struct.unpack("<HH", raw[26:30]); data = raw[30 + n + m: 30 + n + m + zi.compress_size]
    return data if zi.compress_type == 0 else zlib.decompress(data, -15)


def tstamp(s):
    for f in ("%Y%m%d@%H%M%S%f", "%Y%m%d@%H%M%S"):
        try:
            return datetime.strptime(s, f).timestamp()
        except Exception:
            pass
    try:
        return datetime.fromisoformat(s).timestamp()
    except Exception:
        return None


rows = []
for r in runs():
    if not r["section"].startswith("F."):
        continue
    name = r["run_id"]
    hf = HTTPRangeFile(BASE + name); url = hf.url
    z = zipfile.ZipFile(io.BufferedReader(hf, buffer_size=1 << 22))
    res = {}
    for zi in z.infolist():
        mm = re.search(r"([^/]+)/([0-9a-f-]{36})/(result\.txt|traj\.jsonl)$", zi.filename)
        if mm:
            res.setdefault((mm.group(1), mm.group(2)), {})[mm.group(3)] = zi
    with ThreadPoolExecutor(32) as ex:
        def one(key):
            out = {}
            for k, zi in res[key].items():
                out[k] = member(url, zi).decode("utf-8", "replace")
            return key, out
        got = dict(ex.map(one, list(res)))
    acc = []
    for (dom, tid), f in sorted(got.items()):
        sc = None
        if "result.txt" in f:
            try:
                sc = float(f["result.txt"].strip())
            except ValueError:
                sc = None
        steps = lat = None
        if "traj.jsonl" in f:
            lines = [l for l in f["traj.jsonl"].splitlines() if l.strip()]
            steps = len(lines); ts = []
            for l in lines:
                try:
                    t = json.loads(l).get("action_timestamp")
                    if t:
                        ts.append(tstamp(t))
                except Exception:
                    pass
            ts = [t for t in ts if t]
            lat = (max(ts) - min(ts)) if len(ts) > 1 else None
        if sc is not None:
            acc.append(sc)
        rows.append(dict(source_url=r["source_url"], run_id=name, task_id=tid, trial=1, score=sc, latency_s=lat, steps=steps,
                         annotations=ann(domain=dom, steps="traj.jsonl lines", no_result=1 if sc is None else None)))
    print(r["row"], name, len(got), sum(1 for v in got.values() if "result.txt" in v), f"{100 * sum(acc) / max(1, len(acc)):.2f}", flush=True)
write_part("F", rows)
