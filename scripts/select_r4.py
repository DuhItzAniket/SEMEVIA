"""r4 selection on the tune split: detector candidate (A/B/C) and fusion family, by the pre-registered rules.

Usage:
  python scripts/select_r4.py --ensemble-file <ens.pth> --ft-detector <best.pt> --heads-report reports/heads_tune_<tag>.json

One pass over the 815 tune images and the tune negative suite. For every image it runs the stock COCO detector
(A) and the fine-tuned single-class detector (B), builds candidate (C) (COCO selection, box refined by the
fine-tuned detector), crops each distinct box exactly as the runtime does, embeds it with the ensemble and scores
every fusion head in the heads report. Rules (NEXT.md, "Iteration v2 (r4)"): detector = highest tune end-to-end
top-1 of the fusion-(i) hybrid head among candidates with no more tune negatives reaching a target box than (A),
ties to the earlier letter; then the best hybrid and best deep variant on that detector (ties to (i)); hybrid is
production unless deep beats it by >= 0.5 pt. Writes reports/select_r4_tune.json; per-image rows are cached in the
store so a killed run resumes. Tune only: calibration, test and the held-out negatives are never read.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from src.data.manifest import read_manifest  # noqa: E402
from src.evaluation.metrics import end_to_end_topk, ranked  # noqa: E402
from src.models.cache_io import store_dir  # noqa: E402
from src.models.detector import VehicleDetector, select_target  # noqa: E402
from src.models.heads import canonical_logits  # noqa: E402
from src.vision.coordinates import crop_bounds, expand_box, iou  # noqa: E402

DETECTORS = ("A", "B", "C")


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def candidates_c(cands_a, cands_b):
    """Candidate C exactly as the runtime builds it (src.models.detector.refine_candidates): every COCO vehicle
    candidate keeps its gate, class and score, its box is refined by B, then the same target policy selects."""
    from src.models.detector import refine_candidates

    return refine_candidates(cands_a, [(d.box, d.score) for d in cands_b])


def family(name: str) -> str:
    return "ii" if name.endswith("_pool") or "_pool_w" in name else "i"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ensemble-file", required=True)
    ap.add_argument("--ft-detector", required=True)
    ap.add_argument("--heads-report", required=True)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--data-root", default=os.environ.get("SEMEVIA_DATA_ROOT"))
    ap.add_argument("--neg-root", default=os.environ.get("SEMEVIA_NEG_ROOT"))
    args = ap.parse_args()
    import torch

    from scripts.evaluate import load_image
    from src.models.backbone import load_encoder
    from src.vision.decode import decode_image
    from src.vision.features import extract_classical

    torch.set_num_threads(4)
    rt = yaml.safe_load((ROOT / "configs/runtime.yaml").read_text(encoding="utf-8"))
    d, thr, margin = rt["detector"], rt["target_policy"]["threshold"], rt["crop"]["margin"]
    det_a = VehicleDetector(ROOT / d["weights"], d["imgsz"], d["conf_floor"], d["nms_iou"], d["max_det"],
                            d["vehicle_coco_classes"], sha(ROOT / d["weights"]))
    det_b = VehicleDetector(args.ft_detector, d["imgsz"], d["conf_floor"], d["nms_iou"], d["max_det"], {0: "car"},
                            sha(args.ft_detector))
    tag = "ckpt_" + sha(args.ensemble_file)[:12]
    hrep = json.loads((ROOT / args.heads_report).read_text(encoding="utf-8"))
    if hrep["backbone"] != tag:
        raise SystemExit("heads report was fitted on a different backbone tag")
    names = [n for n in hrep["artifacts"] if n in ("deep", "hybrid") or "_pool" in n]
    heads = {}
    for n in names:
        a = hrep["artifacts"][n]
        p = store_dir() / a["path"].replace("\\", "/")
        if sha(p) != a["sha256"]:
            raise SystemExit(f"{n}: head file does not match its report hash")
        heads[n] = joblib.load(p)
    classical_rep = json.loads((ROOT / "reports/classical_tune.json").read_text(encoding="utf-8"))
    enc = load_encoder(args.ensemble_file).to(args.device)

    idx = json.loads((ROOT / "artifacts/manifests/manifest_index.json").read_text(encoding="utf-8"))
    part = idx["partitions"]["tune"]
    recs = read_manifest(ROOT / "artifacts/manifests" / part["file"])
    # The resume cache is keyed on everything that changes a row: heads (by sha), both detectors, encoder device and
    # the detector/crop/upload settings. Rows from any other setup live in another file and are never mixed.
    stamp = hashlib.sha256(json.dumps({"heads": {n: hrep["artifacts"][n]["sha256"] for n in names},
                                       "coco": sha(ROOT / d["weights"]), "ft": sha(args.ft_detector),
                                       "device": args.device, "detector": d, "thr": thr, "margin": margin,
                                       "upload": rt["upload"]}, sort_keys=True).encode()).hexdigest()[:12]
    cache = store_dir() / "predictions" / f"select_r4_tune_{tag}_{stamp}.jsonl"
    done = {}
    if cache.exists():
        raw = cache.read_bytes()
        good = raw[: raw.rfind(b"\n") + 1]                 # drop a final line cut off by a killed run
        if len(good) != len(raw):
            cache.write_bytes(good)
        for line in good.decode("utf-8").splitlines():
            r = json.loads(line)
            if all(n in t for t in r["top5"].values() for n in names):
                done[r["image_key"]] = r
    t0 = time.time()

    def score_box(rgb, box):
        h, w = rgb.shape[:2]
        l, t, r_, b = crop_bounds(expand_box(box, margin, w, h), w, h)
        crop = np.ascontiguousarray(rgb[t:b, l:r_])
        L = enc.embed([crop])
        H = extract_classical(crop, [l, t, r_, b], (w, h)).vector[None, :].astype(np.float64)
        X = np.concatenate([L, H], axis=1)
        return {n: ranked(canonical_logits(heads[n], X)[0], 5) for n in names}

    with open(cache, "a", encoding="utf-8") as f:
        for i, rec in enumerate(recs):
            if rec.image_key in done:
                continue
            rgb, s = load_image(Path(args.data_root) / rec.rel_path, rt["upload"]["max_long_edge"])
            ca, _, _ = det_a.detect(rgb)
            cb, _, _ = det_b.detect(rgb)
            sa, _ = select_target(ca, thr)
            sb, _ = select_target(cb, thr)
            sc, _ = select_target(candidates_c(ca, cb), thr)
            boxes = {"A": sa.box if sa else None, "B": sb.box if sb else None, "C": sc.box if sc else None}
            row = {"image_key": rec.image_key, "y": rec.class_id, "boxes": {}, "top5": {}}
            scored = {}
            for k in DETECTORS:
                bx = boxes[k]
                row["boxes"][k] = [v / s for v in bx] if bx is not None else None
                if bx is None:
                    continue
                key = tuple(round(v, 3) for v in bx)
                if key not in scored:
                    scored[key] = score_box(rgb, bx)
                row["top5"][k] = scored[key]
            f.write(json.dumps(row) + "\n")
            f.flush()
            done[rec.image_key] = row
            if (i + 1) % 25 == 0:
                print(f"{i + 1}/{len(recs)} {time.time() - t0:.0f}s", flush=True)
    rows = [done[r.image_key] for r in recs]
    gts, y = [r.box for r in recs], [r.class_id for r in recs]

    matrix = {}
    for k in DETECTORS:
        boxes = [r["boxes"][k] for r in rows]
        matrix[k] = {}
        for n in names:
            topk = [r["top5"].get(k, {}).get(n) for r in rows]
            matrix[k][n] = end_to_end_topk(boxes, gts, topk, y, 1)

    # tune negatives: how many photos get a selected target box under each detector candidate
    neg_items = list(csv.DictReader(open(ROOT / "artifacts/negative_manifests/negatives_tune.csv", encoding="utf-8")))
    up = rt["upload"]
    neg = {k: 0 for k in DETECTORS}
    neg_rows = []
    for it in neg_items:
        img = decode_image((Path(args.neg_root) / it["rel_path"]).read_bytes(), up["max_bytes"], up["max_pixels"],
                           up["max_long_edge"], up["allowed_formats"])
        ca = det_a.detect(img.rgb)[0]
        sa, _ = select_target(ca, thr)
        sb, _ = select_target(det_b.detect(img.rgb)[0], thr)
        got = {"A": sa is not None, "B": sb is not None, "C": sa is not None}
        for k in DETECTORS:
            neg[k] += int(got[k])
        neg_rows.append({"neg_id": it["neg_id"], "bucket": it["bucket"], **got})

    # pre-registered rules
    eligible = [k for k in DETECTORS if neg[k] <= neg["A"]]
    det_choice = max(eligible, key=lambda k: (matrix[k]["hybrid"]["numerator"], -DETECTORS.index(k)))
    row = matrix[det_choice]
    hyb = [n for n in names if n == "hybrid" or n.startswith("hybrid_pool")]
    dep = [n for n in names if n in ("deep", "deep_pool")]
    if not hyb or not dep:
        raise SystemExit("the heads report needs at least one hybrid and one deep candidate")
    best_h = max(hyb, key=lambda n: (row[n]["numerator"], family(n) == "i", -hyb.index(n)))
    best_d = max(dep, key=lambda n: (row[n]["numerator"], family(n) == "i", -dep.index(n)))
    gap = (row[best_d]["numerator"] - row[best_h]["numerator"]) / len(rows)
    production = best_d if gap >= 0.005 else best_h
    fam = family(production)
    if fam == "ii":
        best_h_ii = max([n for n in hyb if family(n) == "ii"], key=lambda n: (row[n]["numerator"], -hyb.index(n)))
        serve = {"deep": "deep_pool", "hybrid": best_h_ii}
    else:
        serve = {"deep": "deep", "hybrid": "hybrid"}
    out = {"population": {"partition": "tune", "count": len(rows), "manifest_sha256": part["sha256"]},
           "ensemble_file_sha256": sha(args.ensemble_file), "backbone_tag": tag,
           "ft_detector_sha256": sha(args.ft_detector), "coco_detector_sha256": sha(ROOT / d["weights"]),
           "heads_report": args.heads_report, "classical_head": classical_rep["artifact"], "encoder_device": args.device,
           "definitions": {"A": "stock COCO YOLO11n (r3)", "B": "fine-tuned single-class YOLO11n",
                           "C": "A's candidates with each box replaced by B's highest-scoring box with IoU >= 0.5 to it, then the target policy",
                           "metric": "end-to-end top-1 (box IoU >= 0.5 with the annotation AND class right; misses count)"},
           "end_to_end_top1": matrix, "tune_negatives_with_target_box": neg, "tune_negative_rows": neg_rows,
           "rule": {"eligible_detectors": eligible, "detector": det_choice, "best_hybrid": best_h, "best_deep": best_d,
                    "deep_minus_hybrid": round(gap, 5), "production_head": production,
                    "production_mode": "deep" if production in dep else "hybrid", "family": fam,
                    "served_heads": serve},
           "note": ("Tune chose the epochs, detector and fusion, so these numbers are optimistic; the release rule uses "
                    "the standard evaluate.py tune run of the chosen bundle."),
           "wall_seconds": round(time.time() - t0, 1)}
    (ROOT / "reports" / "select_r4_tune.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: {n: v["value"] for n, v in m.items()} for k, m in matrix.items()}, indent=1))
    print(json.dumps(out["rule"], indent=1), json.dumps(neg))


if __name__ == "__main__":
    main()
