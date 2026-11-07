"""r4 stage C: release rules (2) and (3) on the promoted r4 bundle (NEXT.md, "Iteration v2 (r4) decision record").

Usage: python scripts/r4_stage_c.py
  (2) full pytest suite (JUnit counts: no failures or errors), `python -m src.release verify`, a container built from
      this checkout and serving the bundle (release folder mounted read-only: compose.r4-local.yaml), and the INT8
      hybrid head rebuilt byte-identical inside the Linux container (`src.release check-derived`, r3-int8 check 2);
  (3) server p50 <= 2.0 s per photo in that container (2 CPUs, SEMEVIA_TORCH_THREADS=2), on tune photos only
      (scripts/latency_r4.py).
Writes C:/semevia/r4_stage_c_result.json. Leaves the container running for later checks.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path("C:/semevia/r4_stage_c_result.json")
R: dict = {"started": time.strftime("%Y-%m-%dT%H:%M:%S")}
COMPOSE = ["docker", "compose", "-f", "compose.yaml", "-f", "compose.r4-local.yaml"]


def save():
    OUT.write_text(json.dumps(R, indent=1), encoding="utf-8")


def sh(name, cmd, timeout=None):
    t = time.time()
    print(f"=== {name} start {time.strftime('%H:%M:%S')}", flush=True)
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    R[name] = {"exit": r.returncode, "seconds": round(time.time() - t, 1), "tail": (r.stdout + r.stderr)[-1500:]}
    save()
    print(f"=== {name} exit {r.returncode} {time.strftime('%H:%M:%S')}", flush=True)
    return r


def main() -> None:
    jx = Path("C:/semevia/tmp/r4_full_suite_junit.xml")
    jx.unlink(missing_ok=True)
    sh("pytest_full", [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", f"--junitxml={jx}"], timeout=3600)
    ts = ET.parse(jx).getroot()
    ts = ts if ts.tag == "testsuite" else ts.find("testsuite")
    R["pytest_counts"] = {k: int(ts.get(k, 0)) for k in ("tests", "failures", "errors", "skipped")}
    R["pytest_ok"] = R["pytest_full"]["exit"] == 0 and R["pytest_counts"]["failures"] == 0 and R["pytest_counts"]["errors"] == 0
    R["verify_ok"] = sh("verify", [sys.executable, "-m", "src.release", "verify"]).returncode == 0
    save()
    if not (R["pytest_ok"] and R["verify_ok"]):
        raise SystemExit("=== STOP: tests or verify failed")

    env = dict(os.environ, SEMEVIA_PORT="8000", SEMEVIA_TORCH_THREADS="2")
    b = subprocess.run(COMPOSE + ["build"], cwd=ROOT, env=env, capture_output=True, text=True)
    R["docker_build"] = {"exit": b.returncode, "tail": (b.stdout + b.stderr)[-3000:]}
    save()
    if b.returncode != 0:
        raise SystemExit("=== STOP: docker build failed")
    subprocess.run(COMPOSE + ["down"], cwd=ROOT, env=env, capture_output=True, text=True)
    up = subprocess.run(COMPOSE + ["up", "-d"], cwd=ROOT, env=env, capture_output=True, text=True)
    R["docker_up"] = {"exit": up.returncode, "tail": (up.stdout + up.stderr)[-1500:]}
    save()
    ready, t0 = None, time.time()
    while time.time() - t0 < 900:
        try:
            with urllib.request.urlopen("http://localhost:8000/readyz", timeout=10) as r:
                ready = json.loads(r.read())
            if ready.get("ready"):
                break
        except Exception as exc:  # starting up
            ready = {"error": str(exc)}
        time.sleep(10)
    R["readyz"] = ready
    R["startup_seconds"] = round(time.time() - t0, 1)
    save()
    if not (ready and ready.get("ready") and ready.get("recognition")):
        logs = subprocess.run(["docker", "compose", "logs", "--tail", "80"], cwd=ROOT, capture_output=True, text=True)
        R["container_logs"] = (logs.stdout + logs.stderr)[-4000:]
        save()
        raise SystemExit("=== STOP: container not ready with recognition")
    cd = sh("check_derived_in_container", COMPOSE + ["exec", "-T", "semevia", "python", "-m", "src.release", "check-derived"])
    R["int8_linux_byte_identical"] = cd.returncode == 0 and "is not byte-identical" not in cd.stdout and "rebuilt" in cd.stdout
    lat = sh("latency", [sys.executable, "scripts/latency_r4.py", "--n", "30"], timeout=3600)
    rep = json.loads((ROOT / "reports" / f"latency_r4_{ready['bundle_id']}.json").read_text(encoding="utf-8")) \
        if lat.returncode == 0 else None
    R["latency"] = {k: rep[k] for k in ("server_ms", "client_ms", "passed")} if rep else None
    st = subprocess.run(["docker", "stats", "--no-stream", "--format", "{{json .}}"], capture_output=True, text=True)
    R["docker_stats"] = st.stdout.strip()[-1000:]
    R["rule_2_passed"] = bool(R["pytest_ok"] and R["verify_ok"] and ready.get("ready") and R["int8_linux_byte_identical"])
    R["rule_3_passed"] = bool(rep and rep["passed"])
    R["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    save()
    print(f"=== stageC done: rule 2 {'PASSED' if R['rule_2_passed'] else 'FAILED'}, rule 3 "
          f"{'PASSED' if R['rule_3_passed'] else 'FAILED'} (server p50 {rep['server_ms']['p50'] if rep else None} ms)", flush=True)


if __name__ == "__main__":
    main()
