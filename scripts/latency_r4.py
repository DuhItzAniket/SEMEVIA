"""r4 release rule (3): server time per photo of the running container, measured on tune photos only.

Usage (container serving on localhost:8000 with 2 CPUs and SEMEVIA_TORCH_THREADS=2):
  python scripts/latency_r4.py --n 30
Posts the first N tune-partition photos once each (after 3 warm-up posts that are not counted) in production mode
and records the server's own timings.total_ms and the client wall time. Rule: server p50 <= 2000 ms.
Writes reports/latency_r4_<bundle>.json. Every value comes from live responses.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.manifest import read_manifest  # noqa: E402


def post(url: str, path: Path, mode: str) -> tuple[dict, float]:
    b = "semevialatency"
    body = (f"--{b}\r\nContent-Disposition: form-data; name=\"mode\"\r\n\r\n{mode}\r\n"
            f"--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{path.name}\"\r\n"
            f"Content-Type: image/jpeg\r\n\r\n").encode() + path.read_bytes() + f"\r\n--{b}--\r\n".encode()
    req = urllib.request.Request(url + "/predict", data=body, headers={"Content-Type": f"multipart/form-data; boundary={b}"})
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as r:
        out = json.loads(r.read())
    return out, (time.perf_counter() - t) * 1000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--data-root", default=os.environ.get("SEMEVIA_DATA_ROOT"))
    args = ap.parse_args()
    with urllib.request.urlopen(args.url + "/readyz", timeout=30) as r:
        ready = json.loads(r.read())
    if not ready.get("ready") or not ready.get("recognition"):
        raise SystemExit(f"service not ready with recognition: {ready}")
    idx = json.loads((ROOT / "artifacts/manifests/manifest_index.json").read_text(encoding="utf-8"))
    recs = read_manifest(ROOT / "artifacts/manifests" / idx["partitions"]["tune"]["file"])
    pm = ready["production_mode"]
    for r in recs[-3:]:                                    # warm-up, not counted
        post(args.url, Path(args.data_root) / r.rel_path, pm)
    rows = []
    for r in recs[: args.n]:
        out, ms = post(args.url, Path(args.data_root) / r.rel_path, pm)
        rows.append({"image_key": r.image_key, "status": out.get("status"), "client_ms": round(ms, 1),
                     "server_total_ms": (out.get("timings") or {}).get("total_ms"), "timings": out.get("timings")})
    srv = [x["server_total_ms"] for x in rows if x["server_total_ms"] is not None]
    cli = [x["client_ms"] for x in rows]
    q = lambda v, p: sorted(v)[min(len(v) - 1, int(round(p * (len(v) - 1))))]   # noqa: E731
    out = {"bundle_id": ready["bundle_id"], "url": args.url, "readyz": ready,
           "population": {"partition": "tune", "count": len(rows), "note": "first N tune photos; tune only"},
           "server_ms": {"p50": statistics.median(srv), "p95": q(srv, 0.95), "max": max(srv)},
           "client_ms": {"p50": statistics.median(cli), "p95": q(cli, 0.95)},
           "rule": "server p50 <= 2000 ms (container, 2 CPUs, SEMEVIA_TORCH_THREADS=2)",
           "passed": statistics.median(srv) <= 2000, "rows": rows,
           "created_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (ROOT / "reports" / f"latency_r4_{ready['bundle_id']}.json").write_text(json.dumps(out, indent=1) + "\n",
                                                                           encoding="utf-8", newline="\n")
    print(json.dumps({k: out[k] for k in ("bundle_id", "server_ms", "client_ms", "passed")}, indent=1))


if __name__ == "__main__":
    main()
