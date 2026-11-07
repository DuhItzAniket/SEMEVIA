"""r4 stage D: freeze, final calibration, final bundle, then the single official test run (NEXT.md r4 record).

Usage: python scripts/r4_stage_d.py   (only after scripts/r4_stage_c.py passed rules 2 and 3)
  1. freeze on tune data (hybrid production mode, tune negatives, --open-set similarity rule)
  2. evaluate the untouched calibration partition with the frozen pipeline; final conformal calibration
  3. promote the final bundle (same heads, runtimes and detector variant as stage B) and verify it
  4. reload the container on the final bundle; /readyz must show the final calibration and the frozen fingerprint
  5. test split, each once: end-to-end run, the 7 stress conditions (+ robustness report), held-out negatives
Writes C:/semevia/r4_stage_d_result.json. The oracle study and the analysis/report run afterwards.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
OUT = Path("C:/semevia/r4_stage_d_result.json")
R: dict = {"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "steps": []}
COMPOSE = ["docker", "compose", "-f", "compose.yaml", "-f", "compose.r4-local.yaml"]
STRESS = ("clean", "bright_0.5", "bright_1.5", "down_0.50", "down_0.25", "occl_0.15", "occl_0.30")


def save():
    OUT.write_text(json.dumps(R, indent=1), encoding="utf-8")


def run(name, args, py=True, env=None):
    t = time.time()
    print(f"=== {name} start {time.strftime('%H:%M:%S')}", flush=True)
    r = subprocess.run(([PY] if py else []) + args, cwd=ROOT, env=env)
    R["steps"].append({"step": name, "exit": r.returncode, "seconds": round(time.time() - t, 1)})
    save()
    print(f"=== {name} exit {r.returncode} {time.strftime('%H:%M:%S')}", flush=True)
    if r.returncode != 0:
        R["stopped_at"] = name
        save()
        raise SystemExit(f"=== STOP at {name}")


def bundle():
    return json.loads((ROOT / "artifacts/release_manifest.json").read_text(encoding="utf-8"))["bundle_id"]


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--from-container", action="store_true",
                    help="resume after a completed freeze/final calibration/promote (skips steps 1-3; never repeats them)")
    args = ap.parse_args()
    c = json.loads(Path("C:/semevia/r4_stage_c_result.json").read_text(encoding="utf-8"))
    b = json.loads(Path("C:/semevia/r4_stage_b_result.json").read_text(encoding="utf-8"))
    if not (c.get("rule_2_passed") and c.get("rule_3_passed") and b.get("release_rule_1_passed")):
        raise SystemExit("=== STOP: release rules not all passed; r4 is not frozen or tested")
    rule = b["selection"]
    B = bundle()
    if args.from_container:
        fz0 = json.loads((ROOT / "artifacts/production_freeze.json").read_text(encoding="utf-8"))
        cal0 = json.loads((ROOT / "artifacts/calibration_final.json").read_text(encoding="utf-8"))
        if not (cal0.get("kind") == "final" and cal0.get("model_fingerprint") == fz0["model_fingerprint"]
                and fz0["backbone"] == b["tag"]):
            raise SystemExit("=== STOP: --from-container needs the r4 freeze and its final calibration in place")
        R["resumed_from_container"] = True
    else:
      run("freeze", ["scripts/freeze.py", "--mode", rule["production_mode"], "--negatives",
                   f"reports/negatives_tune_{B}.json", "--open-set"])
      run("evaluate_calibration", ["scripts/evaluate.py", "--partition", "calibration", "--resume", "--threads", "12"])
      run("calibrate_final", ["scripts/calibrate.py", "--final"])
    promote = ["scripts/promote_bundle.py", "--backbone", "C:/semevia/store/ensembles/ens_r4.pth",
               "--deep-artifact", rule["served_heads"]["deep"], "--hybrid-artifact", rule["served_heads"]["hybrid"],
               "--calibration", "artifacts/calibration_final.json", "--detector-variant", rule["detector"],
               "--hybrid-head", b["hybrid_head_runtime"], "--encoder-runtime", b["encoder_runtime"]]
    if rule["detector"] != "A":
        promote += ["--ft-detector", "C:/semevia/store/runs/detector/yolo11n_cars_r4/weights/best.pt"]
    if not args.from_container:
        run("promote_final", promote)
    run("verify", ["-m", "src.release", "verify"])
    R["final_bundle"] = bundle()
    save()

    env = dict(os.environ, SEMEVIA_PORT="8000", SEMEVIA_TORCH_THREADS="2")
    # the image bakes in artifacts/*.json (manifest, release config, calibration): rebuild so it serves the final bundle
    run("container_rebuild_reload", COMPOSE + ["up", "-d", "--build", "--force-recreate"], py=False, env=env)
    fz = json.loads((ROOT / "artifacts/production_freeze.json").read_text(encoding="utf-8"))
    ready, t0 = None, time.time()
    while time.time() - t0 < 900:
        try:
            with urllib.request.urlopen("http://localhost:8000/readyz", timeout=10) as r:
                ready = json.loads(r.read())
            if ready.get("ready"):
                break
        except Exception as exc:
            ready = {"error": str(exc)}
        time.sleep(10)
    R["readyz_final"] = ready
    ok = bool(ready and ready.get("ready") and ready.get("recognition") and ready.get("calibration_kind") == "final"
              and ready.get("bundle_id") == R["final_bundle"] and ready.get("model_fingerprint") == fz["model_fingerprint"][:12])
    R["container_final_ok"] = ok
    save()
    if not ok:
        raise SystemExit("=== STOP: container does not serve the final frozen bundle")

    # ---- the single official test run and the pre-registered test-split uses
    run("evaluate_test", ["scripts/evaluate.py", "--partition", "test", "--resume", "--confirm-frozen", "--threads", "12"])
    for cond in STRESS:
        run(f"stress_{cond}", ["scripts/evaluate.py", "--subset", "stress_test", "--condition", cond, "--resume",
                               "--confirm-frozen", "--threads", "12"])
    run("robustness_report", ["scripts/report_robustness.py", "--subset", "stress_test"])
    run("negatives_test", ["scripts/evaluate_negatives.py", "--partition", "test"])
    R["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    save()
    print("=== stageD done", flush=True)


if __name__ == "__main__":
    main()
