"""Evaluate a YOLO11n detector variant on a manifest partition (development: tune only).

Usage: python scripts/evaluate_detector.py --partition tune                                    (the release detector)
       python scripts/evaluate_detector.py --partition tune --variant A                        (stock COCO YOLO11n)
       python scripts/evaluate_detector.py --partition tune --variant B --ft-detector <best.pt>  (fine-tuned, r4)
       python scripts/evaluate_detector.py --partition tune --variant C --ft-detector <best.pt>  (COCO gate + refined boxes)
Variants (r4): A = stock COCO YOLO11n (configs/runtime.yaml), B = the fine-tuned single-class YOLO11n, C = A's vehicle
candidates with each box replaced by B's best box with IoU >= 0.5. "release" builds the detector exactly as the app does
(src.release.detector_config(), checksums from the release manifest). A fine-tuned file that is not in the manifest is
hashed here and checked against reports/select_r4_tune.json (ft_detector_sha256) when that report exists.
Writes reports/detector_<partition>.json for variant A (the r1-r3 file name) and reports/detector_<partition>_<B|C>.json
otherwise.
Images are used in their stored pixel frame (no EXIF), resized like the runtime when the long
edge exceeds the limit, and detections are mapped back to stored pixels. Results are written
incrementally (JSONL keyed by image) so an interrupted run resumes; the report refuses a
partial population.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import yaml  # noqa: E402
from PIL import Image  # noqa: E402

from src.data.manifest import read_manifest  # noqa: E402
from src.evaluation.metrics import coco_ap, localization, ratio  # noqa: E402
from src.evaluation.hardware import hardware_label  # noqa: E402
from src.models.cache_io import store_dir  # noqa: E402
from src.models.detector import select_target  # noqa: E402
from src.passport.calibration import detector_descriptor  # noqa: E402
from src.release import detector_config, load_manifest, sha256_file  # noqa: E402
from src.vision.coordinates import iou  # noqa: E402


def detector_variant(d: dict) -> str:
    """A (stock COCO YOLO11n, r1-r3), B (fine-tuned weights) or C (COCO gate + fine-tuned box refiner)."""
    desc = detector_descriptor(d)
    return "A" if desc is None else ("C" if desc.get("refine") else "B")


def output_name(partition: str, variant: str) -> str:
    return f"detector_{partition}.json" if variant == "A" else f"detector_{partition}_{variant}.json"


def detector_settings(args, cfg: dict, manifest: dict) -> tuple[dict, str | None]:
    """(detector settings, sha256 of the fine-tuned weights or None). An unreleased --ft-detector is added to the
    in-memory manifest copy with its own hash so detector_from_config can build it; the release manifest is untouched."""
    if args.variant == "release":
        if args.ft_detector:
            raise SystemExit("--ft-detector is for --variant B/C; the release variant uses the manifest's files")
        d = detector_config()
        ft = d.get("refine_weights") or (d["weights"] if Path(d["weights"]).name != "yolo11n.pt" else None)
        by_path = {a["path"]: a for a in manifest["assets"]}
        return d, (by_path[ft]["sha256"] if ft in by_path else None)
    d = dict(cfg["detector"])           # stock COCO YOLO11n (variant A)
    if args.variant == "A":
        if args.ft_detector:
            raise SystemExit("--ft-detector is not used by variant A")
        return d, None
    if not args.ft_detector:
        raise SystemExit(f"variant {args.variant} needs --ft-detector <fine-tuned YOLO11n best.pt>")
    ft = Path(args.ft_detector).resolve()
    if not ft.is_file():
        raise SystemExit(f"fine-tuned detector not found: {ft}")
    sha = sha256_file(ft)
    sel = ROOT / "reports/select_r4_tune.json"
    if sel.exists():
        want = json.loads(sel.read_text(encoding="utf-8")).get("ft_detector_sha256")
        if want and want != sha:
            raise SystemExit(f"{ft.name} sha256 {sha[:12]} is not the fine-tuned detector of "
                             f"reports/select_r4_tune.json ({want[:12]})")
    try:
        rel = ft.relative_to(ROOT).as_posix()
    except ValueError:
        rel = str(ft)
    if not any(a["path"] == rel for a in manifest["assets"]):
        manifest["assets"].append({"name": f"ft_detector_{sha[:12]}.pt", "path": rel, "sha256": sha})
    if args.variant == "B":
        d.update(weights=rel, vehicle_coco_classes={0: "car"})
    else:
        d.update(refine_weights=rel)
    return d, sha


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--partition", default="tune", choices=["tune", "train", "calibration"])
    ap.add_argument("--data-root", default=os.environ.get("SEMEVIA_DATA_ROOT"))
    ap.add_argument("--thresholds", nargs="+", type=float, default=[0.1, 0.25, 0.4, 0.55])
    ap.add_argument("--variant", choices=["release", "A", "B", "C"], default="release",
                    help="release: the detector the app builds; A/B/C: the r4 candidates")
    ap.add_argument("--ft-detector", default=None, help="fine-tuned YOLO11n weights (best.pt) for variants B and C")
    args = ap.parse_args()
    cfg = yaml.safe_load((ROOT / "configs/runtime.yaml").read_text(encoding="utf-8"))
    idx = json.loads((ROOT / "artifacts/manifests/manifest_index.json").read_text(encoding="utf-8"))
    part = idx["partitions"][args.partition]
    recs = read_manifest(ROOT / "artifacts/manifests" / part["file"])
    manifest = load_manifest()
    d, ft_sha = detector_settings(args, cfg, manifest)
    variant = detector_variant(d)
    fine_tuned = variant != "A"
    if fine_tuned and args.partition == "train":
        raise SystemExit("the train partition is the fine-tuned detector's training data; evaluate it on tune only")
    import torch

    from src.models.detector import detector_from_config

    torch.set_num_threads(4)
    det = detector_from_config(d, ROOT, manifest)
    out_dir = store_dir() / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    jl = out_dir / f"detector_{args.partition}_{part['sha256'][:10]}_{det.version.replace(':', '_')}.jsonl"
    done = {}
    if jl.exists():
        for line in jl.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done[r["image_key"]] = r
    max_long = cfg["upload"]["max_long_edge"]
    with open(jl, "a", encoding="utf-8") as f:
        for i, rec in enumerate(recs):
            if rec.image_key in done:
                continue
            with Image.open(Path(args.data_root) / rec.rel_path) as im:
                rgb = np.asarray(im.convert("RGB"))
            s = 1.0
            if max(rgb.shape[:2]) > max_long:
                s = max_long / max(rgb.shape[:2])
                rgb = np.asarray(Image.fromarray(rgb).resize((round(rgb.shape[1] * s), round(rgb.shape[0] * s)), Image.BILINEAR))
            t = time.perf_counter()
            cands, total, invalid = det.detect(rgb)
            ms = (time.perf_counter() - t) * 1000
            row = {"image_key": rec.image_key, "scale": s, "det_ms": round(ms, 2), "raw": total, "invalid": invalid,
                   "cands": [{"box": [v / s for v in c.box], "score": c.score, "cls": c.coco_class} for c in cands]}
            f.write(json.dumps(row) + "\n")
            done[rec.image_key] = row
            if (i + 1) % 100 == 0:
                print(f"{i + 1}/{len(recs)}", flush=True)
    rows = [done[r.image_key] for r in recs]
    if len(rows) != len(recs) or len({r["image_key"] for r in rows}) != len(recs):
        raise SystemExit("incomplete or duplicated detector rows")
    gts = [r.box for r in recs]

    # Generic vehicle AP: all retained vehicle-mapped detections, one category
    key_id = {r.image_key: k + 1 for k, r in enumerate(recs)}
    g = [{"image_id": key_id[r.image_key], "category_id": 1, "box": r.box} for r in recs]
    p = [{"image_id": key_id[row["image_key"]], "category_id": 1, "box": c["box"], "score": c["score"]}
         for row in rows for c in row["cands"]]
    ap_generic = coco_ap(g, p, [1])

    any_recall = sum(1 for row, gt in zip(rows, gts) if any(iou(c["box"], gt) >= 0.5 for c in row["cands"]))
    by_thr = {}
    for thr in args.thresholds:
        from src.models.detector import Detection

        sel = []
        for row in rows:
            cs = [Detection(c["box"], c["score"], c["cls"], True) for c in row["cands"]]
            s, _ = select_target(cs, thr)
            sel.append(s.box if s else None)
        by_thr[str(thr)] = localization(sel, gts)
    lat = np.array([r["det_ms"] for r in rows])
    report = {
        "population": {"partition": args.partition, "count": len(recs), "manifest_sha256": part["sha256"],
                       "frame": "stored pixels, no EXIF; runtime long-edge resize applied then boxes mapped back"},
        "detector": {"version": det.version, "variant": variant, "requested": args.variant,
                     "weights": Path(d["weights"]).name,
                     "refine_weights": Path(d["refine_weights"]).name if d.get("refine_weights") else None,
                     "fine_tuned_sha256": ft_sha,
                     "imgsz": d["imgsz"], "conf_floor": d["conf_floor"], "nms_iou": d["nms_iou"],
                     "max_det": d["max_det"], "vehicle_mapping": d["vehicle_coco_classes"]},
        "generic_vehicle_ap": ap_generic,
        "detector_recall_any_candidate_iou50": ratio(any_recall, len(recs)),
        "primary_target_by_threshold": by_thr,
        "latency_ms_detector_only": {"p50": float(np.percentile(lat, 50)), "p95": float(np.percentile(lat, 95)),
                                     "mean": float(lat.mean()), "hardware": hardware_label(4),
                                     "note": "detector call only, warm process, excludes decode/network"},
        "notes": ["Stanford Cars annotates one target vehicle per image; extra visible vehicles are unannotated, so "
                  "generic AP false positives include real but unlabelled vehicles.",
                  "Development population (tune). Final test evaluation happens in P6 after the configuration freeze."],
        "predictions_file": jl.name,
    }
    if fine_tuned:
        report["notes"].append(
            "Fine-tuned detector: trained on train-split Stanford boxes with the best epoch chosen on the tune split "
            "(validation = tune), so its tune AP is optimistic; trained only on the annotated targets, it suppresses "
            "unlabelled background cars, so its AP is not comparable with the stock COCO model's (variant A)."
            + (" Variant C keeps the COCO model's vehicle gate, classes and scores and only replaces the boxes."
               if variant == "C" else ""))
    out_path = ROOT / "reports" / output_name(args.partition, variant)
    out_path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("wrote", out_path.relative_to(ROOT))
    print(json.dumps({"AP50": ap_generic["AP50"], "AP50_95": ap_generic["AP50_95"],
                      "recall_any": any_recall / len(recs),
                      "primary_recall": {k: v["primary_recall_at_iou"]["value"] for k, v in by_thr.items()},
                      "missing": {k: v["missing"] for k, v in by_thr.items()},
                      "p50_ms": report["latency_ms_detector_only"]["p50"]}, indent=1))


if __name__ == "__main__":
    main()
