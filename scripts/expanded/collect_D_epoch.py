"""Section D: Epoch AI SWE-bench Verified Inspect logs. Reads only summaries.json from each ~2 GB .eval zip by
HTTP range requests (scripts/remote_zip.py). logs.epoch.ai refused requests (HTTP 405) on 2026-12-07; the S3 URL in
the `logs` column of https://epoch.ai/data/benchmarks.csv served the files. Steps = Inspect message_count (all messages).
All-sources variant without network: `python -I scripts/expanded/collect_D_epoch.py --from-dedicated` copies the dedicated
part and re-keys source_url (common.reuse_dedicated_part)."""
import io, json, os, struct, sys, zipfile
import zstandard
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if "--from-dedicated" in sys.argv:
    from common import reuse_dedicated_part
    reuse_dedicated_part("D", "D."); sys.exit(0)
import pandas as pd
from remote_zip import HTTPRangeFile
from common import RAW, runs, write_part, ann

e = pd.read_csv(os.path.join(RAW, "D_epoch", "benchmarks.csv"))
e = e[(e.task == "SWE-Bench verified") & e.logs.notna()]


def read_member(z, name):
    """Read a zip member; Inspect writes zstd (method 93), which zipfile in Python < 3.14 cannot decompress."""
    zi = z.getinfo(name)
    if zi.compress_type != 93:
        return z.read(name)
    fp = z.fp; fp.seek(zi.header_offset); h = fp.read(30)
    n, m = struct.unpack("<HH", h[26:30]); fp.seek(zi.header_offset + 30 + n + m)
    return zstandard.ZstdDecompressor().stream_reader(io.BytesIO(fp.read(zi.compress_size))).read()


rows = []
for r in runs():
    if not r["section"].startswith("D."):
        continue
    stem = r["run_id"].split("…")[0].strip()
    hit = e[e.logs.str.contains("/" + stem, regex=False)]
    assert len(hit) == 1, (stem, len(hit))
    # the production bucket returns 403; the same object is public in the staging bucket
    url = hit.logs.iloc[0].replace("epoch-benchmarks-production-public", "epoch-benchmarks-staging-public"); full = url.rsplit("/", 1)[1].replace(".eval", "")
    z = zipfile.ZipFile(io.BufferedReader(HTTPRangeFile(url), buffer_size=1 << 20))
    S = json.loads(read_member(z, "summaries.json"))
    acc = []
    for s in S:
        v = next(iter(s["scores"].values()))["value"] if s.get("scores") else None
        # errored samples carry no score and Epoch's headline excludes them (GLM-5: 333/462 = 72.08 %); keep them unscored
        sc = None if s.get("error") else (1 if v in ("C", 1, 1.0, True) else 0)
        if sc is not None:
            acc.append(sc)
        mu = s.get("model_usage") or {}
        rows.append(dict(source_url=r["source_url"], run_id=r["run_id"], task_id=s["id"], trial=s.get("epoch", 1), score=sc,
                         latency_s=s.get("total_time"), tokens_in=sum(u.get("input_tokens") or 0 for u in mu.values()) or None,
                         tokens_out=sum(u.get("output_tokens") or 0 for u in mu.values()) or None, steps=s.get("message_count"),
                         annotations=ann(eval_id=full, steps="all messages", working_time_s=s.get("working_time"),
                                         repo=s["id"].split("__")[0], error=1 if s.get("error") else None)))
    print(r["row"], full, len(S), f"{100 * sum(acc) / len(acc):.2f}", r["reported_acc_pct"], flush=True)
write_part("D", rows)
