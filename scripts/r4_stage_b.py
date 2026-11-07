"""r4 stage B: from the tune selection to the release-rule check (NEXT.md, "Iteration v2 (r4) decision record").

Usage: python scripts/r4_stage_b.py --ensemble C:/semevia/store/ensembles/ens_r4.pth --ft-detector <best.pt>

Steps (each stops the run on failure unless noted):
  1. read reports/select_r4_tune.json (detector variant, production mode, served heads)
  2. archive the r3-int8 release records in artifacts/history/r3-int8/ and back up the release files it replaces
  3. development calibration for the served production head (tune only)
  4. promote the r4 bundle (sklearn heads, PyTorch encoder) with the selected detector variant
  5. export the ensemble encoder to ONNX FP32 and run the 815-crop acceptance (pass -> onnx_fp32 runtime)
  6. INT8 hybrid-head study and the tune[0:16] parity test (pass -> onnx_int8 head runtime)
  7. re-promote with the accepted runtimes and the development calibration
  8. official tune end-to-end evaluation and the tune negative suite
  9. release rule (1): tune end-to-end production top-1 >= 772/815
Writes C:/semevia/r4_stage_b_result.json. Never reads calibration, test or held-out negative data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
OUT = Path("C:/semevia/r4_stage_b_result.json")
RESULT: dict = {"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "steps": []}


def save():
    OUT.write_text(json.dumps(RESULT, indent=1), encoding="utf-8")


def run(name: str, args: list[str], check: bool = True) -> int:
    t = time.time()
    print(f"=== {name} start {time.strftime('%H:%M:%S')}", flush=True)
    r = subprocess.run([PY, *args], cwd=ROOT)
    RESULT["steps"].append({"step": name, "exit": r.returncode, "seconds": round(time.time() - t, 1)})
    save()
    print(f"=== {name} exit {r.returncode} {time.strftime('%H:%M:%S')}", flush=True)
    if check and r.returncode != 0:
        RESULT["stopped_at"] = name
        save()
        raise SystemExit(f"=== STOP at {name}")
    return r.returncode


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ensemble", required=True)
    ap.add_argument("--ft-detector", required=True)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--reuse-onnx-acceptance", action="store_true",
                    help="reuse reports/onnx_parity_r4_<tag>.json when it matches the ONNX file on disk (no re-export)")
    args = ap.parse_args()
    ens = Path(args.ensemble)
    tag = "ckpt_" + hashlib.sha256(ens.read_bytes()).hexdigest()[:12]
    sel = json.loads((ROOT / "reports/select_r4_tune.json").read_text(encoding="utf-8"))
    if sel["backbone_tag"] != tag:
        raise SystemExit("selection report is for another ensemble")
    rule = sel["rule"]
    pm, served, variant = rule["production_mode"], rule["served_heads"], rule["detector"]
    RESULT.update(tag=tag, selection=rule)
    save()

    # 2. archive r3-int8 records (in Git) and back up the release files r4 replaces (outside Git)
    hist = ROOT / "artifacts/history/r3-int8"
    hist.mkdir(parents=True, exist_ok=True)
    for f in ("release_config.json", "release_manifest.json", "production_freeze.json", "calibration_final.json",
              "development_calibration.json"):
        if (ROOT / "artifacts" / f).exists() and not (hist / f).exists():
            shutil.copyfile(ROOT / "artifacts" / f, hist / f)
    bk = Path("C:/semevia/store/backup_r3int8_release")
    bk.mkdir(parents=True, exist_ok=True)
    rel = ROOT / "artifacts/store/release"
    for p in list((rel / "heads").glob("*")) + [rel / n for n in ("encoder_fp32.onnx", "encoder_fp32.json")]:
        if p.is_file() and not (bk / p.name).exists():
            shutil.copyfile(p, bk / p.name)

    # 3-4. development calibration and first promote
    run("dev_calibration", ["scripts/calibrate.py", "--development", "--mode", pm, "--backbone", tag,
                            "--artifact", served[pm]])
    base = ["scripts/promote_bundle.py", "--backbone", str(ens), "--deep-artifact", served["deep"],
            "--hybrid-artifact", served["hybrid"], "--calibration", "artifacts/development_calibration.json",
            "--detector-variant", variant]
    if variant != "A":
        base += ["--ft-detector", args.ft_detector]
    run("promote_sklearn_torch", base + ["--hybrid-head", "sklearn", "--encoder-runtime", "torch"])

    # 5. ONNX encoder (issue #5)
    backbone = rel / f"backbone_{tag}.pth"
    par = ROOT / "reports" / f"onnx_parity_r4_{tag}.json"
    onnx_file = rel / "encoder_fp32.onnx"
    reuse = (args.reuse_onnx_acceptance and par.exists() and onnx_file.exists() and json.loads(par.read_text(encoding="utf-8"))
             .get("onnx_sha256") == hashlib.sha256(onnx_file.read_bytes()).hexdigest())
    if reuse:
        onnx_ok = bool(json.loads(par.read_text(encoding="utf-8"))["passed"])
        RESULT["steps"].append({"step": "onnx_acceptance_reused", "report": par.name, "passed": onnx_ok})
        save()
    elif args.reuse_onnx_acceptance:
        raise SystemExit("--reuse-onnx-acceptance: no parity report matching the current ONNX file")
    if not reuse:
      onnx_ok = run("onnx_export", ["-m", "src.models.export_onnx", "--backbone", str(backbone),
                                  "--out", str(rel / "encoder_fp32.onnx")], check=False) == 0
      if onnx_ok:
        onnx_ok = run("onnx_parity_815", ["scripts/onnx_parity_r4.py", "--backbone", str(backbone),
                                          "--onnx", str(rel / "encoder_fp32.onnx"),
                                          "--heads-report", f"reports/heads_tune_{tag}.json",
                                          "--threads", str(args.threads)], check=False) == 0
    RESULT["onnx_encoder_accepted"] = onnx_ok

    # 6. INT8 hybrid head (r3-int8 checks 1-3)
    int8_ok = run("int8_study", ["scripts/optimize_head.py", "--mode", "hybrid", "--backbone", tag], check=False) == 0
    side = Path(os.environ.get("SEMEVIA_ARTIFACT_STORE", "C:/semevia/store")) / "optimized" / f"head_hybrid_{tag}_int8.json"
    if int8_ok and side.exists():
        sd = json.loads(side.read_text(encoding="utf-8"))
        int8_ok = bool(sd.get("int8_passes_policy") and sd.get("fp32_parity_ok"))
    else:
        int8_ok = False
    enc_rt = "onnx_fp32" if onnx_ok else "torch"
    head_rt = "onnx_int8" if int8_ok else "sklearn"
    run("promote_runtimes", base + ["--hybrid-head", head_rt, "--encoder-runtime", enc_rt])
    if int8_ok:
        # A skipped test also exits 0, so the step must record exactly one passed test (read from the JUnit XML:
        # pytest.ini's -q plus another -q hides the "1 passed" summary line).
        import xml.etree.ElementTree as ET

        t0 = time.time()
        jx = Path("C:/semevia/tmp/int8_parity_junit.xml")
        jx.unlink(missing_ok=True)
        r = subprocess.run([PY, "-m", "pytest", "-p", "no:cacheprovider", f"--junitxml={jx}",
                            "tests/test_head_int8.py::test_int8_head_parity_on_real_tune_crops"],
                           cwd=ROOT, capture_output=True, text=True)
        ts = ET.parse(jx).getroot()
        ts = ts if ts.tag == "testsuite" else ts.find("testsuite")
        counts = {k: int(ts.get(k, 0)) for k in ("tests", "failures", "errors", "skipped")}
        int8_ok = r.returncode == 0 and counts == {"tests": 1, "failures": 0, "errors": 0, "skipped": 0}
        RESULT["steps"].append({"step": "int8_parity_tune16", "exit": r.returncode, "passed": int8_ok, "junit": counts,
                                "seconds": round(time.time() - t0, 1), "tail": r.stdout[-400:]})
        save()
        print(f"=== int8_parity_tune16 passed={int8_ok}", flush=True)
        if not int8_ok:
            head_rt = "sklearn"
            run("promote_runtimes_sklearn", base + ["--hybrid-head", "sklearn", "--encoder-runtime", enc_rt])
    RESULT.update(int8_head_accepted=int8_ok, encoder_runtime=enc_rt, hybrid_head_runtime=head_rt)
    save()

    # 8. official tune evaluation and tune negatives
    run("verify", ["-m", "src.release", "verify"])
    run("evaluate_tune", ["scripts/evaluate.py", "--partition", "tune", "--resume", "--threads", str(args.threads)])
    run("negatives_tune", ["scripts/evaluate_negatives.py", "--partition", "tune"])

    # 9. release rule (1)
    bundle = json.loads((ROOT / "artifacts/release_manifest.json").read_text(encoding="utf-8"))["bundle_id"]
    rep = json.loads((ROOT / "reports" / f"e2e_tune_{bundle}.json").read_text(encoding="utf-8"))
    num = rep["modes"][pm]["end_to_end_top1"]["numerator"]
    RESULT.update(bundle_id=bundle, tune_e2e_production_top1={"numerator": num, "denominator": 815},
                  release_rule_1_passed=num >= 772, finished=time.strftime("%Y-%m-%dT%H:%M:%S"))
    save()
    print(f"=== stageB done: tune e2e {pm} top-1 {num}/815, rule (1) {'PASSED' if num >= 772 else 'FAILED'}", flush=True)


if __name__ == "__main__":
    main()
