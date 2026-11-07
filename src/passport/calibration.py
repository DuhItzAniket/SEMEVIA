"""Temperature, reject-threshold selection and final conformal scores (pure, fixture-tested).

* Temperature: one positive T minimising NLL on matched-primary tuning rows (runtime box IoU >= 0.5).
* Reject threshold: from a fixed grid, minimise negative false acceptance subject to known retention
  >= target; without a negative set, take the largest threshold meeting the retention target and say so.
* Final conformal scores: s = 1 - p_true on every calibration input through the frozen pipeline; an
  input with no usable detection/prediction gets the frozen uniform fallback (s = 1 - 1/196).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from src.models.heads import softmax


def nll(p: np.ndarray, y: np.ndarray) -> float:
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-300, None))))


def fit_temperature(z: np.ndarray, y: np.ndarray) -> float:
    z, y = np.asarray(z, dtype=np.float64), np.asarray(y)
    if len(y) == 0:
        raise ValueError("no rows to fit temperature")
    r = minimize_scalar(lambda lt: nll(softmax(z, float(np.exp(lt))), y), bounds=(np.log(0.05), np.log(20.0)),
                        method="bounded", options={"xatol": 1e-6})
    return float(np.exp(r.x))


def choose_reject_threshold(known_conf: np.ndarray, grid: list[float], retention_target: float,
                            neg_conf: np.ndarray | None = None) -> dict:
    known_conf = np.asarray(known_conf, dtype=np.float64)
    table = []
    for t in grid:
        row = {"threshold": t, "known_retention": float((known_conf >= t).mean())}
        if neg_conf is not None and len(neg_conf):
            row["negative_false_acceptance"] = float((np.asarray(neg_conf) >= t).mean())
        table.append(row)
    feasible = [r for r in table if r["known_retention"] >= retention_target]
    if not feasible:
        best = max(table, key=lambda r: (r["known_retention"], -r["threshold"]))
        return {"threshold": best["threshold"], "feasible": False, "table": table, "negatives_used": neg_conf is not None,
                "rule": "retention target infeasible; highest-retention grid value used"}
    if neg_conf is not None and len(neg_conf):
        best = min(feasible, key=lambda r: (r["negative_false_acceptance"], -r["known_retention"], r["threshold"]))
        rule = "minimise negative false acceptance subject to known retention >= target"
    else:
        best = max(feasible, key=lambda r: r["threshold"])
        rule = "no negative tuning set: largest threshold meeting the known-retention target"
    return {"threshold": best["threshold"], "feasible": True, "table": table, "negatives_used": neg_conf is not None, "rule": rule}


def final_conformal_scores(rows: list[dict], zkey: str, T: float, n_classes: int = 196) -> tuple[np.ndarray, int]:
    """rows: evaluator rows with 'y', 'sel_box' and raw logits under zkey. Returns scores and failure count."""
    scores, failures = [], 0
    for r in rows:
        if r.get("sel_box") is None or zkey not in r:
            scores.append(1.0 - 1.0 / n_classes)
            failures += 1
            continue
        p = softmax(np.array([r[zkey]], dtype=np.float64), T)[0]
        scores.append(1.0 - float(p[int(r["y"])]))
    s = np.array(scores)
    if not np.isfinite(s).all():
        raise ValueError("non-finite calibration scores")
    return s, failures


def detector_descriptor(d: dict | None = None) -> dict | None:
    """The detector variant of a release (r4 candidates B/C; default: src.release.detector_config()), or None for
    the r1-r3 setup (stock yolo11n.pt, COCO vehicle classes, no box refiner), which keeps older fingerprints
    unchanged."""
    if d is None:
        from src.release import detector_config

        d = detector_config()
    desc = {"weights": Path(d["weights"]).name, "refine": Path(d["refine_weights"]).name if d.get("refine_weights") else None,
            "classes": sorted(int(k) for k in d["vehicle_coco_classes"])}
    return None if desc == {"weights": "yolo11n.pt", "refine": None, "classes": [2, 5, 7]} else desc


def record_open_set(rec: dict | None) -> bool:
    """True when a freeze or calibration record carries the r4 similarity reject rule."""
    return bool(rec) and (rec.get("reject") or {}).get("similarity_threshold") is not None


def model_fingerprint(manifest: dict, production_mode: str, encoder_runtime: str, head_runtime: str = "sklearn",
                      open_set: bool = False, detector: dict | None = None) -> str:
    """Hash of every asset that changes predictions (detector, backbone, heads, ONNX encoder if used, INT8 hybrid
    head if used). With the default sklearn head the payload is exactly the earlier one, so older freezes verify.
    r4 additions, present only when used: the detector variant (configs/runtime.yaml) and, with the open-set rule,
    the reference index that decides acceptance."""
    from src.models.head_onnx import INT8_NAME, RUNTIMES

    if head_runtime not in RUNTIMES:
        raise ValueError(f"unknown head runtime {head_runtime}")
    keep = sorted((a["name"], a["sha256"]) for a in manifest["assets"]
                  if a["name"].endswith((".pt", ".pth", ".joblib"))
                  or (encoder_runtime == "onnx_fp32" and a["name"].endswith(".onnx") and a["name"] != INT8_NAME))
    payload = {"assets": keep, "mode": production_mode, "runtime": encoder_runtime}
    if head_runtime != "sklearn":
        int8 = [(a["name"], a["sha256"]) for a in manifest["assets"] if a["name"] == INT8_NAME]
        if len(int8) != 1:
            raise ValueError(f"head runtime {head_runtime} needs exactly one {INT8_NAME} asset in the manifest")
        payload = {"assets": sorted(keep + int8), "mode": production_mode, "runtime": encoder_runtime,
                   "head_runtime": head_runtime}
    det = detector_descriptor(detector)
    if det is not None:
        payload["detector"] = det
    if open_set:
        ref = [(a["name"], a["sha256"]) for a in manifest["assets"] if a["name"] == "reference_index.npz"]
        if len(ref) != 1:
            raise ValueError("the open-set rule needs exactly one reference_index.npz asset in the manifest")
        payload["reference_index"] = ref[0]
    return hashlib.sha256(json.dumps(payload).encode()).hexdigest()


def freeze_head_runtime(fz: dict) -> str:
    """Hybrid head runtime a freeze (or final calibration) was made with; files older than the INT8 head say sklearn."""
    return fz.get("hybrid_head_runtime", "sklearn")


def check_runtime_matches(rc: dict, fz: dict) -> None:
    """Refuse held-out work when the configured runtimes are not the frozen ones."""
    want = (fz.get("encoder_runtime", "torch"), freeze_head_runtime(fz))
    have = (rc.get("encoder_runtime", "torch"), rc.get("hybrid_head_runtime", "sklearn"))
    if want != have:
        raise SystemExit(f"configured runtime (encoder, hybrid head) {have} differs from the frozen {want}; refusing")


def check_rows_runtime(rows: list[dict], head_runtime: str, what: str) -> None:
    """Every row with hybrid logits must say which hybrid head produced them (rows without the field are sklearn)."""
    bad = sum(1 for r in rows if "z_hybrid" in r and r.get("hybrid_rt", "sklearn") != head_runtime)
    if bad:
        raise SystemExit(f"{what}: {bad} row(s) were scored by a different hybrid head runtime than {head_runtime}")


SIM_QUANTILES = (0.005, 0.01, 0.02, 0.03, 0.05, 0.10)   # r4 similarity grid: quantiles of correct tune positives


def choose_open_set(known_conf, known_sim, known_correct, neg_conf, neg_sim, p_grid, target: float = 0.95) -> dict:
    """r4 (issue #1): pick (probability threshold t, similarity threshold s) so that an input is accepted only if
    max calibrated probability >= t AND nearest-reference cosine >= s. Among pairs keeping >= target of the
    correctly classified tune positives, take the one accepting the fewest tune negatives; ties: higher retention,
    then lower t, then lower s. The similarity grid is "no similarity rule" plus fixed quantiles of the correct
    positives' similarities. Inputs without a detection have confidence 0 and cannot be accepted."""
    kc, ks = np.asarray(known_conf, float), np.asarray(known_sim, float)
    ok = np.asarray(known_correct, bool)
    nc, ns = np.asarray(neg_conf, float), np.asarray(neg_sim, float)
    s_grid = [-1.0] + [float(np.quantile(ks[ok], q)) for q in SIM_QUANTILES]
    table = []
    for t in p_grid:
        for sthr in s_grid:
            acc_k = (kc >= t) & (ks >= sthr)
            acc_n = (nc >= t) & (ns >= sthr)
            table.append({"threshold": t, "similarity_threshold": sthr,
                          "correct_retention": float(acc_k[ok].mean()), "known_retention": float(acc_k.mean()),
                          "negative_false_acceptance": float(acc_n.mean()) if len(nc) else None,
                          "negatives_accepted": int(acc_n.sum())})
    feasible = [r for r in table if r["correct_retention"] >= target]
    if not feasible:
        best = max(table, key=lambda r: (r["correct_retention"], -r["threshold"], -r["similarity_threshold"]))
        rule = "retention target infeasible; highest-retention pair used"
    else:
        best = min(feasible, key=lambda r: (r["negatives_accepted"], -r["correct_retention"], r["threshold"],
                                            r["similarity_threshold"]))
        rule = (f"fewest tune negatives accepted subject to >= {target:.0%} of correctly classified tune positives "
                "accepted; ties: higher retention, lower thresholds")
    return {"threshold": best["threshold"], "similarity_threshold": best["similarity_threshold"],
            "feasible": bool(feasible), "rule": rule, "table": table, "negatives_used": len(nc) > 0,
            "similarity_grid": {"quantiles_of_correct_tune_positives": list(SIM_QUANTILES), "values": s_grid}}
