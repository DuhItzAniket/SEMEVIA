"""Extra analysis of the saved test predictions (no new inference, no new use of the test images).

Usage: python scripts/analyze_extra.py [--partition test] [--n-boot 2000]

Reads the per-image prediction rows that scripts/evaluate.py wrote for the current release bundle and produces:
  * bootstrap 95% confidence intervals for end-to-end top-1/top-5 of every mode, and for the paired deep-minus-hybrid
    difference (images resampled with replacement; seed fixed);
  * the most frequent confusion pairs of the production mode among correctly localised images, grouped into
    same family (another model year), same make, badge-engineered twins and different make;
  * reliability bins (accuracy vs confidence) for raw and temperature-scaled probabilities of the production mode;
  * with the r4 two-signal reject (calibration carries a similarity threshold): how many wrong top-1 answers of the
    production mode (correctly localised images) the probability rule and the reference-similarity rule stop.
The calibration is the release's (recognition_config()["calibration"]); it must be the final one for the current
backbone and the one the evaluator used for this report. Before writing anything, the end-to-end counts recomputed from the rows must equal those in
reports/e2e_<partition>_<bundle>.json, otherwise the script stops. Writes reports/extra_<partition>_<bundle>.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.evaluation.metrics import ece  # noqa: E402
from src.models.cache_io import store_dir  # noqa: E402
from src.models.heads import softmax  # noqa: E402
from src.release import recognition_config  # noqa: E402
from src.vision.coordinates import iou  # noqa: E402

MODES = ("classical", "deep", "hybrid")
TWINS = [("Chevrolet Express", "GMC Savana"), ("Chevrolet Tahoe", "GMC Yukon"), ("Chevrolet Traverse", "GMC Acadia"),
         ("Dodge Sprinter", "Mercedes-Benz Sprinter"), ("Ram C/V", "Dodge Caravan"), ("Ram C/V", "Chrysler Town and Country"),
         ("Chevrolet Avalanche", "Cadillac Escalade EXT")]


def ranked(z: np.ndarray) -> list[int]:
    return sorted(range(len(z)), key=lambda c: (-z[c], c))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--partition", default="test", choices=["tune", "calibration", "test"])
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261107)
    args = ap.parse_args()
    manifest = json.loads((ROOT / "artifacts/release_manifest.json").read_text(encoding="utf-8"))
    bundle = manifest["bundle_id"]
    idx = json.loads((ROOT / "artifacts/manifests/manifest_index.json").read_text(encoding="utf-8"))
    part = idx["partitions"][args.partition]
    rp = ROOT / "reports" / f"e2e_{args.partition}_{bundle}.json"
    if not rp.exists():
        raise SystemExit(f"no {rp.name}: run scripts/evaluate.py --partition {args.partition} for bundle {bundle} first")
    report = json.loads(rp.read_text(encoding="utf-8"))
    jl = store_dir() / "predictions" / report["predictions_file"]
    rows = [json.loads(line) for line in jl.read_text(encoding="utf-8").splitlines() if line.strip()]
    with open(ROOT / "artifacts/manifests" / part["file"], encoding="utf-8") as f:
        man = {r["image_key"]: r for r in csv.DictReader(f)}
    gts = {k: [float(r["left"]), float(r["top"]), float(r["right"]), float(r["bottom"])] for k, r in man.items()}
    classes = json.loads((ROOT / "artifacts/class_metadata.json").read_text(encoding="utf-8"))["classes"]
    rc = recognition_config()
    cal = json.loads((ROOT / rc["calibration"]).read_text(encoding="utf-8"))
    if cal.get("kind") != "final" or cal.get("backbone") != rc["backbone_tag"]:
        raise SystemExit(f"{rc['calibration']} is not the final calibration for backbone {rc['backbone_tag']} "
                         f"(kind {cal.get('kind')}, backbone {cal.get('backbone')}); run scripts/calibrate.py first")
    want_cal = report.get("passport_production_mode", {}).get("calibration_bundle")
    if want_cal is not None and want_cal != cal.get("bundle_id"):
        raise SystemExit(f"calibration {cal.get('bundle_id')} is not the one used by the report ({want_cal})")
    pm, T = cal["production_mode"], cal["temperature"]
    sv = rc.get("served_heads", {"deep": "deep", "hybrid": "hybrid"})
    heads_sha = {a["name"]: a["sha256"] for a in manifest["assets"]}
    if len(rows) != report["population"]["count"]:
        raise SystemExit("prediction rows do not match the report population")

    # per-image correctness for every mode (same rule as scripts/evaluate.py)
    hit1, hit5, box_ok = {m: np.zeros(len(rows), bool) for m in MODES}, {m: np.zeros(len(rows), bool) for m in MODES}, {}
    for m in MODES:
        box_key = "prop_box" if m == "classical" else "sel_box"
        ok = np.zeros(len(rows), bool)
        for i, r in enumerate(rows):
            b = r.get(box_key)
            if b is None or f"z_{m}" not in r:
                continue
            ok[i] = iou(b, gts[r["image_key"]]) >= 0.5
            if ok[i]:
                top = ranked(np.asarray(r[f"z_{m}"]))[:5]
                hit1[m][i] = top[0] == r["y"]
                hit5[m][i] = r["y"] in top
        box_ok[m] = ok
        for k, h in (("end_to_end_top1", hit1[m]), ("end_to_end_top5", hit5[m])):
            want = report["modes"][m][k]["numerator"]
            if int(h.sum()) != want:
                raise SystemExit(f"{m} {k}: recomputed {int(h.sum())} != report {want}; refusing to continue")

    rng = np.random.default_rng(args.seed)
    n = len(rows)
    idxs = rng.integers(0, n, size=(args.n_boot, n))
    boot = {}
    for m in MODES:
        for k, h in (("top1", hit1[m]), ("top5", hit5[m])):
            vals = h[idxs].mean(axis=1)
            boot[f"{m}_{k}"] = {"value": float(h.mean()), "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]}
    d = (hit1["deep"].astype(float) - hit1["hybrid"].astype(float))
    dv = d[idxs].mean(axis=1)
    boot["deep_minus_hybrid_top1"] = {"value": float(d.mean()), "ci95": [float(np.percentile(dv, 2.5)), float(np.percentile(dv, 97.5))],
                                      "includes_zero": bool(np.percentile(dv, 2.5) <= 0 <= np.percentile(dv, 97.5))}
    both = [r for r in rows if "z_deep" in r and "z_hybrid" in r]
    boot["deep_minus_hybrid_top1"]["top1_agreement"] = (
        float(np.mean([int(np.argmax(r["z_deep"])) == int(np.argmax(r["z_hybrid"])) for r in both])) if both else None)
    boot["deep_minus_hybrid_top1"]["scored_in_both"] = len(both)
    # served hybrid head with classical weight 0: the same fused model as the deep head (apart from INT8 rounding)
    boot["deep_minus_hybrid_top1"]["same_fused_model"] = bool(sv["hybrid"].endswith("_w0"))
    boot["deep_minus_hybrid_top1"]["same_head_file"] = bool(
        heads_sha.get("head_deep.joblib") and heads_sha.get("head_deep.joblib") == heads_sha.get("head_hybrid.joblib"))

    # confusion pairs of the production mode, among correctly localised images
    pairs = Counter()
    wrong = 0
    for i, r in enumerate(rows):
        if not box_ok[pm][i] or hit1[pm][i]:
            continue
        pred = ranked(np.asarray(r[f"z_{pm}"]))[0]
        pairs[(r["y"], pred)] += 1
        wrong += 1

    def kind(a: int, b: int) -> str:
        ca, cb = classes[a], classes[b]
        if ca["family"] == cb["family"]:
            return "same family, other model year"
        if any((x in ca["name"] and y in cb["name"]) or (y in ca["name"] and x in cb["name"]) for x, y in TWINS):
            return "badge-engineered twin"
        if ca["make"] == cb["make"]:
            return "same make, other model"
        return "different make"

    kinds = Counter()
    for (a, b), c in pairs.items():
        kinds[kind(a, b)] += c
    top_pairs = [{"true": classes[a]["name"], "predicted": classes[b]["name"], "count": c, "kind": kind(a, b)}
                 for (a, b), c in pairs.most_common(15)]

    # reliability of the production mode on correctly localised images
    conf_raw, conf_cal, corr = [], [], []
    for i, r in enumerate(rows):
        if not box_ok[pm][i]:
            continue
        z = np.asarray([r[f"z_{pm}"]])
        p_raw, p_cal = softmax(z)[0], softmax(z, T)[0]
        conf_raw.append(float(p_raw.max()))
        conf_cal.append(float(p_cal.max()))
        corr.append(bool(hit1[pm][i]))
    rel_raw, rel_cal = ece(np.array(conf_raw), np.array(corr)), ece(np.array(conf_cal), np.array(corr))

    # r4 two-signal reject on the production mode's wrong answers (correctly localised images, wrong top-1)
    open_set = None
    p_thr, s_thr = cal["reject"]["threshold"], cal["reject"].get("similarity_threshold")
    if s_thr is not None:
        wrong_rows = [r for i, r in enumerate(rows) if box_ok[pm][i] and not hit1[pm][i]]

        def pmax(r):
            return float(softmax(np.asarray([r[f"z_{pm}"]]), T)[0].max())

        def sim_ok(r):
            return (r.get("ref_sim") or -1.0) >= s_thr      # same expression as scripts/evaluate.py

        by_p = sum(pmax(r) < p_thr for r in wrong_rows)
        by_s = sum(pmax(r) >= p_thr and not sim_ok(r) for r in wrong_rows)
        open_set = {"population": "correctly localised images (box IoU >= 0.5) with a wrong production-mode top-1",
                    "probability_threshold": p_thr, "similarity_threshold": s_thr,
                    "wrong_top1": len(wrong_rows), "rejected_by_probability": int(by_p),
                    "rejected_by_similarity_only": int(by_s),
                    "accepted_wrong": int(len(wrong_rows) - by_p - by_s),
                    "missing_ref_sim": int(sum(r.get("ref_sim") is None for r in wrong_rows))}
    want_raw = report["passport_production_mode"]["calibration_matched_primary"]["ece_raw"]
    if abs(rel_raw["ece"] - want_raw) > 1e-6:
        raise SystemExit(f"raw ECE recomputed {rel_raw['ece']} != report {want_raw}")

    out = {"partition": args.partition, "bundle_id": bundle, "predictions_file": report["predictions_file"],
           "population": {"count": n, "manifest_sha256": part["sha256"]}, "production_mode": pm, "temperature": T,
           "calibration_bundle": cal.get("bundle_id"), "served_heads": sv,
           "hybrid_head_runtime": rc.get("hybrid_head_runtime", "sklearn"), "encoder_runtime": rc.get("encoder_runtime", "torch"),
           "consistency": "end-to-end top-1/top-5 numerators of all modes and the raw ECE equal those in "
                          f"reports/e2e_{args.partition}_{bundle}.json",
           "bootstrap": {"resamples": args.n_boot, "seed": args.seed, "method": "image-level percentile bootstrap", **boot},
           "confusions": {"mode": pm, "population": "correctly localised images (box IoU >= 0.5) with a wrong top-1",
                          "wrong": wrong, "by_kind": dict(kinds.most_common()), "top_pairs": top_pairs},
           "reliability": {"mode": pm, "population": "correctly localised images (box IoU >= 0.5)", "n": len(corr),
                           "raw": rel_raw, "calibrated": rel_cal}}
    if open_set is not None:
        out["open_set_on_errors"] = open_set
    path = ROOT / "reports" / f"extra_{args.partition}_{bundle}.json"
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in boot.items()}, indent=1))
    print("confusions by kind:", dict(kinds.most_common()))
    print("ECE raw %.4f calibrated %.4f" % (rel_raw["ece"], rel_cal["ece"]))
    if open_set is not None:
        print("open set on errors:", open_set)
    print("wrote", path.name)


if __name__ == "__main__":
    main()
