"""SEMEVIA web service.

Detection is always live. Fine-grained recognition, the Passport and the Evidence Challenge
are served when the optional recognition bundle (backbone, heads, calibration) is present and
checksum-verified; otherwise responses state that recognition is unavailable and contain no
category output. Every response names the bundle, the backbone and the calibration kind
(development or final) it was produced with.
"""
from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
import secrets
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml
from fastapi import Body, FastAPI, File, Form, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = Path(__file__).parent / "static"
CFG = yaml.safe_load((ROOT / "configs" / "runtime.yaml").read_text(encoding="utf-8"))
SCHEMA_VERSION = "semevia.v1"
VERSION = "0.4.0-dev"
MAX_VEHICLES = 6          # all-vehicles mode: at most this many boxes are identified per photo
MODES = ("classical", "deep", "hybrid")

STATE: dict = {"ready": False, "reasons": ["starting"], "detector": None, "bundle": None, "warmup_ms": None,
               "predictor": None, "calibration": None, "cq": None, "hierarchy": None, "classes": None,
               "recognition_reason": "not loaded", "asset_sha": {}, "rc": {},
               "references": None, "references_reason": "not loaded", "encoder_version": None,
               "explain_encoder": None}


class RequestStore:
    """In-memory, request-scoped records with expiry. Never written to disk or logged."""

    def __init__(self, ttl: float, max_items: int = 64):
        self.ttl, self.max_items = ttl, max_items
        self._d: OrderedDict[str, dict] = OrderedDict()

    def put(self, rid: str, record: dict) -> None:
        self._expire()
        self._d[rid] = {"t": time.time(), **record}
        while len(self._d) > self.max_items:
            self._d.popitem(last=False)

    def get(self, rid: str) -> dict | None:
        self._expire()
        return self._d.get(rid)

    def _expire(self) -> None:
        now = time.time()
        for k in [k for k, v in self._d.items() if now - v["t"] > self.ttl]:
            del self._d[k]


STORE = RequestStore(ttl=CFG["server"]["request_ttl_seconds"])
ADMISSION = {"active": 0, "waiting": 0}
SEM = asyncio.Semaphore(CFG["server"]["max_active_jobs"])


def _jpeg(rgb: np.ndarray, quality: int = 85) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", optimize=False)
    return buf.getvalue()


def _load_recognition(manifest: dict, status: dict) -> None:
    from src.models.inference import Predictor
    from src.passport.conformal import ConformalQuantile
    from src.passport.hierarchy import Hierarchy

    from src.release import recognition_config

    rc = recognition_config()
    STATE["rc"] = rc
    by_path = {a["path"]: a for a in manifest["assets"]}
    head_rt = rc.get("hybrid_head_runtime", "sklearn")
    needed = [rc["backbone"], *rc["heads"].values(), rc["calibration"]] + ([rc["head_int8"]] if head_rt != "sklearn" else [])
    missing = [p for p in needed if p not in by_path or status.get(by_path[p]["name"]) != "ok"]
    if missing:
        STATE["recognition_reason"] = "recognition bundle not present in this build: " + ", ".join(Path(m).name for m in missing)
        return
    cal = json.loads((ROOT / rc["calibration"]).read_text(encoding="utf-8"))
    head_sha = by_path[rc["heads"][cal["production_mode"]]]["sha256"]
    if cal["head_sha256"] != head_sha:
        STATE["recognition_reason"] = "calibration does not match the production head; recognition disabled"
        return
    if cal.get("kind") == "final" and cal.get("hybrid_head_runtime", "sklearn") != head_rt:
        STATE["recognition_reason"] = "calibration was made for a different hybrid head runtime; recognition disabled"
        return
    if head_rt != "sklearn" and cal.get("kind") == "final" and cal.get("head_int8_sha256") != by_path[rc["head_int8"]]["sha256"]:
        STATE["recognition_reason"] = "calibration does not match the INT8 hybrid head; recognition disabled"
        return
    runtime = os.environ.get("SEMEVIA_ENCODER_RUNTIME", rc.get("encoder_runtime", "torch"))
    if runtime == "onnx_fp32" and (rc["onnx_encoder"] not in by_path or status.get(by_path[rc["onnx_encoder"]]["name"]) != "ok"):
        runtime = "torch"   # optimized encoder not in this build; fall back to the verified PyTorch encoder
    if cal.get("kind") == "final" and cal.get("model_fingerprint"):
        from src.passport.calibration import model_fingerprint, record_open_set

        try:
            fp = model_fingerprint(manifest, cal["production_mode"], runtime, head_rt, record_open_set(cal))
        except ValueError as exc:
            STATE["recognition_reason"] = f"cannot verify the calibrated pipeline: {exc}; recognition disabled"
            return
        if fp != cal["model_fingerprint"]:
            STATE["recognition_reason"] = "model files or runtimes differ from the calibrated pipeline; recognition disabled"
            return
    pred = Predictor.from_config(rc, ROOT, int(os.environ.get("SEMEVIA_TORCH_THREADS", CFG["server"]["torch_threads"])),
                                 encoder_runtime=runtime)
    from src.models.inference import CropInput

    dummy = np.full((160, 240, 3), 110, np.uint8)
    for m in pred.modes:  # real warmup of every mode before readiness
        pred.score_crops(m, [CropInput(dummy, [0, 0, 240, 160], (240, 160))])
    STATE["predictor"] = pred
    if pred.model is None and pred.has_encoder:
        # ONNX encoder runtime: Grad-CAM needs the PyTorch networks; load them now so memory is known at readiness.
        from src.models.backbone import load_encoder

        STATE["explain_encoder"] = load_encoder(ROOT / rc["backbone"])
    STATE["calibration"] = cal
    STATE["cq"] = ConformalQuantile(cal["alpha"], cal["n"], cal["k"], cal["quantile_mode"], cal["q"])
    STATE["hierarchy"] = Hierarchy.load()
    STATE["classes"] = STATE["hierarchy"].classes
    STATE["asset_sha"] = {a["name"]: a["sha256"][:12] for a in manifest["assets"]}
    STATE["recognition_reason"] = None
    # Reference index: optional; disabled unless present, verified and version-matched to the encoder
    from src.models.backbone import preprocess_version
    from src.passport.references import load_index

    suffix = "" if pred.encoder_runtime == "torch" else f"|{pred.encoder_runtime}"
    feature_name = rc.get("feature_name", "effb0_pool1280")
    prep = pred.preprocess_version if len(pred.sizes) > 1 else preprocess_version(pred.input_size)
    STATE["encoder_version"] = f"{feature_name}_{rc['backbone_tag']}|{prep}|{rc['precision']}" + suffix
    from src.passport.references import reference_version

    # The ONNX FP32 encoder is exported through a parity gate, so it shares the PyTorch embedding version.
    STATE["ref_version"] = reference_version(rc, pred)
    ref = rc.get("reference_index")
    if ref and ref in by_path and status.get(by_path[ref]["name"]) == "ok":
        idx = load_index(ROOT / ref)
        if idx["embedding_version"] == STATE["ref_version"]:
            STATE["references"] = idx
            STATE["references_reason"] = None
        else:
            STATE["references_reason"] = "reference index built with a different encoder version"
    else:
        STATE["references_reason"] = "reference index not present in this build"
    if (cal.get("reject") or {}).get("similarity_threshold") is not None and STATE["references"] is None:
        # The frozen open-set rule cannot be applied without its reference index: refuse recognition (fail closed).
        STATE["predictor"] = None
        STATE["recognition_reason"] = ("the calibrated open-set rule needs the reference index, which is unavailable: "
                                       + str(STATE["references_reason"]))


def _load_models() -> None:
    import torch

    from src.models.detector import VehicleDetector
    from src.release import asset_status, load_manifest, verify

    torch.set_num_threads(int(os.environ.get("SEMEVIA_TORCH_THREADS", CFG["server"]["torch_threads"])))
    manifest = load_manifest()
    problems = verify(manifest)
    if problems:
        STATE["reasons"] = problems
        return
    status = asset_status(manifest)
    from src.release import detector_config

    det_cfg = detector_config()
    asset = next(a for a in manifest["assets"] if a["name"] == "yolo11n.pt")
    from src.models.detector import detector_from_config

    det = detector_from_config(det_cfg, ROOT, manifest)
    t = time.perf_counter()
    det.detect(np.full((480, 640, 3), 127, np.uint8))  # real warmup inference before readiness
    _load_recognition(manifest, status)
    STATE["warmup_ms"] = round((time.perf_counter() - t) * 1000, 1)
    STATE.update(detector=det, bundle=manifest["bundle_id"], ready=True, reasons=[])


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        await run_in_threadpool(_load_models)
    except Exception as exc:  # readiness reports the failure; the process stays alive for diagnosis
        STATE.update(ready=False, reasons=[f"model load failed: {type(exc).__name__}: {exc}"])
    yield


app = FastAPI(title="SEMEVIA", version=VERSION, lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def _class_entry(cid: int, score: float) -> dict:
    c = STATE["classes"][cid]
    return {"class_id": cid, "original_class_id": cid + 1, "name": c["name"], "make": c["make"],
            "family": c["family"], "model": c["model"], "year": c["year"], "score": round(float(score), 6)}


def _envelope(rid: str, status: str, mode: str, error: dict | None = None) -> dict:
    cal = STATE["calibration"]
    recog = STATE["predictor"] is not None
    return {
        "schema_version": SCHEMA_VERSION, "request_id": rid, "status": status,
        "created_at": datetime.now(timezone.utc).isoformat(), "active_mode": mode,
        "production_mode": cal["production_mode"] if cal else None, "error": error, "input": None,
        "detection": {"state": "unavailable"},
        "prediction": {"available": False, "unavailable_reason": STATE["recognition_reason"], "top5": [],
                       "probabilities": None, "classifier_score": None, "calibrated": False,
                       "temperature": None, "score_type": None},
        "passport": {"decision_state": "unavailable", "reason_codes": ["classifier_not_available"] if not recog else [],
                     "accepted_identity": None, "candidate_set": [], "candidate_count": 0},
        "challenge": {"state": "unavailable" if not recog else "not_requested"},
        "references": {"state": "unavailable", "reason": STATE["references_reason"], "items": []},
        "cnn_diagnostic": ({"state": "see explain", "reason": "Grad-CAM heat map on request: POST /explain"} if recog
                           else {"state": "unavailable", "reason": "recognition unavailable"}),
        "explain": {"state": "unavailable" if not recog else "not_requested"},
        "processing": {},
        "model_status": {"recognition": recog, "backbone": STATE["rc"]["backbone_status"] if recog else None,
                         "calibration_kind": cal["kind"] if cal else None,
                         "calibration_warning": cal.get("warning") if cal else None},
        "provenance": {"bundle_id": STATE["bundle"], "app_version": VERSION,
                       "detector": STATE["detector"].version if STATE["detector"] else None,
                       "assets": STATE["asset_sha"], "calibration_bundle": cal["bundle_id"] if cal else None,
                       "head_runtime": STATE["predictor"].head_runtime if recog else None},
        "timings": {},
    }


def _error(rid: str, status: str, mode: str, code: str, message: str, http: int) -> JSONResponse:
    return JSONResponse(status_code=http, content=_envelope(rid, status, mode, {"code": code, "message": message}))


def _apply_novelty(pp: dict, emb, is_prod: bool) -> None:
    """r4 open-set rule (issue #1): with a frozen similarity threshold, an input whose embedding is farther from every
    curated training reference than the threshold is rejected even when its top probability is high."""
    cal = STATE["calibration"]
    sim_thr = (cal.get("reject") or {}).get("similarity_threshold") if cal else None
    if emb is None or STATE["references"] is None:
        return
    from src.passport.references import max_similarity

    sim = max_similarity(STATE["references"], emb)
    pp["nearest_reference_similarity"] = None if sim is None else round(sim, 4)
    pp["similarity_threshold"] = sim_thr
    if is_prod and sim_thr is not None and (sim is None or sim < sim_thr) \
            and pp["decision_state"] not in ("rejected", "detection_failed"):
        pp["decision_state"] = "rejected"
        pp["accepted_identity"] = None
        pp["reason_codes"] = list(pp.get("reason_codes") or []) + ["far_from_training_references"]


def _identify_vehicles(img, cands: list, sel_i, thr: float, mode: str, primary: dict | None, images: dict) -> list:
    """All-vehicles mode: identify every vehicle box above the target threshold (largest first, at most
    MAX_VEHICLES), with the same crop policy, head and calibration as the primary target. The primary target's
    numbers are reused, not recomputed."""
    from src.models.heads import softmax
    from src.models.inference import CropInput
    from src.passport.decision import make_passport
    from src.vision.coordinates import box_area, crop_bounds, expand_box

    pr, cal = STATE["predictor"], STATE["calibration"]
    from src.vision.coordinates import iou

    ranked_i = sorted([i for i, d in enumerate(cands) if d.score >= thr], key=lambda i: (-box_area(cands[i].box), i))
    if sel_i is not None and sel_i in ranked_i:          # the primary target always survives de-duplication
        ranked_i.remove(sel_i)
        ranked_i.insert(0, sel_i)
    order = []
    for i in ranked_i:   # the detector runs NMS per COCO class; one car can come back as car and truck
        if all(iou(cands[i].box, cands[k].box) < 0.6 for k in order):
            order.append(i)
    order = sorted(order[:MAX_VEHICLES], key=lambda i: (-box_area(cands[i].box), i))
    todo, cins, out = [], [], []
    for i in order:
        if i == sel_i and primary is not None:
            continue
        box = expand_box(cands[i].box, CFG["crop"]["margin"], img.width, img.height)
        l, t, r, b = crop_bounds(box, img.width, img.height)
        crop = np.ascontiguousarray(img.rgb[t:b, l:r])
        todo.append((i, crop))
        cins.append(CropInput(crop, [float(l), float(t), float(r), float(b)], (img.width, img.height)))
    Z, E = {}, {}
    if cins:
        L = pr.learned(cins) if pr.has_encoder else None
        hcX, _ = pr.classical(cins)
        for j, ((i, crop), z) in enumerate(zip(todo, pr.score_features(mode, L, hcX))):
            Z[i] = z
            E[i] = L[j] if L is not None else None
            images[f"vehicle_{i}.jpg"] = _jpeg(crop, 85)
    is_prod = mode == cal["production_mode"]
    T = cal["temperature"] if is_prod else 1.0
    for i in order:
        d = cands[i]
        if i == sel_i and primary is not None:
            p = np.asarray(primary["p"])
            images.setdefault(f"vehicle_{i}.jpg", images.get("crop.jpg", b""))
        else:
            p = softmax(Z[i][None, :], T)[0]
        if is_prod:
            pp = make_passport(p, True, {"bundle_id": cal["bundle_id"], "kind": cal["kind"], "alpha": cal["alpha"],
                                          "q": cal["q"], "n": cal["n"], "quantile_mode": cal["quantile_mode"]},
                               STATE["cq"], cal["reject"]["threshold"], STATE["hierarchy"])
        else:
            pp = make_passport(p, True, None, None, None, STATE["hierarchy"])
        _apply_novelty(pp, primary.get("emb") if (i == sel_i and primary is not None) else E.get(i), is_prod)
        top = sorted(range(196), key=lambda c: (-p[c], c))[:3]
        spec = pp.get("specificity") or {}
        out.append({"index": i, "primary": i == sel_i, "box": d.box, "detector_score": round(d.score, 4),
                    "coco_class": d.coco_class, "top3": [_class_entry(c, p[c]) for c in top],
                    "decision_state": pp["decision_state"], "candidate_count": pp.get("candidate_count"),
                    "supported_answer": spec.get("label") if pp["decision_state"] == "ambiguous" else None,
                    "calibrated": is_prod, "crop_url": None})
    return out


def _run_pipeline(data: bytes, rid: str, mode: str, t_queue: float, all_vehicles: bool = False) -> dict:
    from src.models.detector import select_target
    from src.models.heads import softmax
    from src.models.inference import CropInput
    from src.passport.decision import make_passport
    from src.vision.coordinates import crop_bounds, expand_box
    from src.vision.decode import decode_image
    from src.vision.proposals import propose

    up = CFG["upload"]
    timings = {"queue_ms": round(t_queue * 1000, 1)}
    t0 = time.perf_counter()
    img = decode_image(data, up["max_bytes"], up["max_pixels"], up["max_long_edge"], up["allowed_formats"])
    timings["decode_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    t1 = time.perf_counter()
    cands, total, invalid = STATE["detector"].detect(img.rgb)
    thr = CFG["target_policy"]["threshold"]
    sel, sel_i = select_target(cands, thr)
    timings["detection_ms"] = round((time.perf_counter() - t1) * 1000, 1)
    pred_ok = STATE["predictor"] is not None and mode in STATE["predictor"].modes

    resp = _envelope(rid, "ok", mode)
    resp["input"] = {"sha256": img.sha256, "width": img.width, "height": img.height,
                     "orientation_applied": img.orientation_applied,
                     "resized_from": list(img.original_size) if img.resized else None, "crop_sha256": None,
                     "format": img.source_format}
    images = {"display.jpg": _jpeg(img.rgb)}
    resp["detection"] = {
        "state": "detected" if sel else "no_vehicle", "source": "yolo11n",
        "selected_box": sel.box if sel else None, "selected_index": sel_i,
        "detector_score": sel.score if sel else None, "candidate_count": len(cands),
        "candidates": [{"box": d.box, "score": round(d.score, 4), "coco_class": d.coco_class} for d in cands],
        "raw_detection_count": total, "invalid_box_count": invalid,
        "selection_rule": CFG["target_policy"]["rule"], "threshold": thr, "detector_version": STATE["detector"].version,
    }
    target_box = sel.box if sel else None
    if mode == "classical" and pred_ok:
        # Fully classical path: ROI from the contour proposal baseline, not from YOLO.
        t2 = time.perf_counter()
        props = propose(img.rgb)
        timings["proposal_ms"] = round((time.perf_counter() - t2) * 1000, 1)
        # When no contour box passes the filters, the app analyses the whole image instead of stopping, and says so.
        # The evaluated baseline (propose, eval section 2) is unchanged: there a missing proposal counts as a failure.
        whole = [0.0, 0.0, float(img.width), float(img.height)]
        resp["detection"]["classical_proposal"] = {
            "state": "proposed" if props else "no_proposal",
            "box": props[0].box if props else whole, "score": props[0].score if props else None,
            "fallback": None if props else "whole_image",
            "rule": "contour proposal: bounded area/edge-support score (not a probability)"}
        target_box = props[0].box if props else whole

    rec: dict = {"images": images, "mode": mode}
    if target_box is None:
        resp["status"] = "no_vehicle"
        if mode == "classical" and pred_ok:
            resp["detection"]["state"] = "no_vehicle"
        resp["passport"] = make_passport(None, False, None, None, None, STATE["hierarchy"]) if pred_ok else resp["passport"]
        resp["challenge"] = {"state": "unavailable", "reason": "no target"}
        resp["explain"] = {"state": "unavailable", "reason": "no target"}
    else:
        box = expand_box(target_box, CFG["crop"]["margin"], img.width, img.height)
        l, t, r, b = crop_bounds(box, img.width, img.height)
        crop = np.ascontiguousarray(img.rgb[t:b, l:r])
        images["crop.jpg"] = _jpeg(crop, 90)
        resp["input"]["crop_sha256"] = hashlib.sha256(crop.tobytes()).hexdigest()
        resp["processing"] = {"crop_bounds": [l, t, r, b], "crop_margin": CFG["crop"]["margin"]}
        if pred_ok:
            t3 = time.perf_counter()
            cin = CropInput(crop, [float(l), float(t), float(r), float(b)], (img.width, img.height))
            pr = STATE["predictor"]
            L = pr.learned([cin]) if pr.has_encoder else None   # one embedding: head + references
            hcX, hc = pr.classical([cin], want_views=True)
            z = pr.score_features(mode, L, hcX)[0]
            timings["features_and_classifier_ms"] = round((time.perf_counter() - t3) * 1000, 1)
            if STATE["references"] is not None and L is not None:
                from src.passport.references import query

                refs = query(STATE["references"], L[0], STATE["ref_version"])
                for it in refs["items"]:
                    it.update(name=STATE["classes"][it["class_id"]]["name"], thumbnail=None,
                              thumbnail_reason="Stanford Cars images are licensed for non-commercial research only; identifier and label only")
                refs["agrees_with_best_guess"] = [it["class_id"] == int(np.argmax(z)) for it in refs["items"]]
                resp["references"] = refs
            cal = STATE["calibration"]
            is_prod = mode == cal["production_mode"]
            T = cal["temperature"] if is_prod else 1.0
            p = softmax(z[None, :], T)[0]
            order = sorted(range(196), key=lambda c: (-p[c], c))
            resp["prediction"] = {
                "available": True, "unavailable_reason": None,
                "score_type": (f"calibrated softmax ({cal.get('kind', 'unknown')} calibration temperature)" if is_prod
                               else "uncalibrated softmax (comparison mode)"),
                "calibrated": is_prod, "temperature": T if is_prod else None,
                "top5": [_class_entry(c, p[c]) for c in order[:5]],
                "probabilities": [round(float(v), 6) for v in p], "classifier_score": round(float(p[order[0]]), 6)}
            if is_prod:
                pp = make_passport(p, True, {"bundle_id": cal["bundle_id"], "kind": cal["kind"], "alpha": cal["alpha"],
                                              "q": cal["q"], "n": cal["n"], "quantile_mode": cal["quantile_mode"]},
                                   STATE["cq"], cal["reject"]["threshold"], STATE["hierarchy"])
            else:
                pp = make_passport(p, True, None, None, None, STATE["hierarchy"])
            if pp.get("accepted_identity") is not None:
                pp["accepted_identity"] = _class_entry(pp["accepted_identity"], p[pp["accepted_identity"]])
            pp["candidates"] = [_class_entry(c, p[c]) for c in pp["candidate_set"]]
            _apply_novelty(pp, L[0] if L is not None else None, is_prod)
            resp["passport"] = pp
            if pp["decision_state"] in ("rejected", "inadequate"):
                resp["status"] = "uncertain"
            v = hc[0].views
            images.update({"gray.png": _png(v["gray"]), "edges.png": _png(v["edges"]), "contours.png": _png(v["contours"])})
            resp["processing"]["measurements"] = hc[0].measurements
            zo = sorted(range(196), key=lambda c: (-z[c], c))
            rec.update(crop=crop, cin_box=cin.box, image_size=cin.image_size, logits=z, class_a=zo[0], class_b=zo[1],
                       top_prob_class=order[0])
            resp["challenge"] = {"state": "not_requested", "class_a": int(zo[0]), "class_b": int(zo[1])}
            resp["explain"] = {"state": "not_requested" if mode in ("deep", "hybrid") else "unavailable",
                               "reason": None if mode in ("deep", "hybrid") else "the classical model has no learned branch"}
            if all_vehicles and mode in ("deep", "hybrid"):
                t4 = time.perf_counter()
                resp["vehicles"] = _identify_vehicles(img, cands, sel_i, thr, mode,
                                                      {"p": p, "emb": L[0] if L is not None else None}, images)
                timings["all_vehicles_ms"] = round((time.perf_counter() - t4) * 1000, 1)
        else:
            resp["challenge"] = {"state": "unavailable", "reason": STATE["recognition_reason"] or f"mode {mode} unavailable"}
            resp["explain"] = {"state": "unavailable", "reason": STATE["recognition_reason"] or f"mode {mode} unavailable"}
    resp["processing"]["images"] = {k: f"/request-image/{rid}/{k}" for k in images}
    for v in resp.get("vehicles") or []:
        v["crop_url"] = f"/request-image/{rid}/vehicle_{v['index']}.jpg"
    if "vehicles" not in resp:
        resp["vehicles_state"] = "not_requested" if not all_vehicles else "not_available_for_this_result"
    timings["total_ms"] = round((time.perf_counter() - t0) * 1000 + timings["queue_ms"], 1)
    resp["timings"] = timings
    STORE.put(rid, rec)
    return resp


def _run_challenge(rid: str) -> dict:
    from src.models.inference import CropInput
    from src.passport.challenge import run_challenge

    rec = STORE.get(rid)
    if rec is None:
        return {"request_id": rid, "state": "failed", "reason": "expired", "message": "This result has expired. Re-analyze the image."}
    if "challenge_result" in rec:
        return rec["challenge_result"]
    if "crop" not in rec:
        return {"request_id": rid, "state": "unavailable", "reason": "no recognized target for this request"}
    crop = rec["crop"]
    h, w = crop.shape[:2]
    if w < 3 or h < 2:
        return {"request_id": rid, "state": "unavailable", "reason": "crop_too_small"}
    pred = STATE["predictor"]

    def score(variants):
        return pred.score_crops(rec["mode"], [CropInput(v, rec["cin_box"], rec["image_size"]) for v in variants])[0]

    res = run_challenge(crop, score, rec["class_a"], rec["class_b"], rec["logits"])
    variants = res.pop("variants")
    for i, v in enumerate(variants):
        rec["images"][f"challenge_{i}.jpg"] = _jpeg(v, 90)
        res["cells"][i]["image_url"] = f"/request-image/{rid}/challenge_{i}.jpg"
        res["cells"][i]["new_top1_entry"] = _class_entry(res["cells"][i]["new_top1"], res["cells"][i]["new_top1_prob"])
    res.update(request_id=rid, mode=rec["mode"], class_a_entry=_class_entry(res["class_a"], 0)["name"],
               class_b_entry=_class_entry(res["class_b"], 0)["name"], reason=None)
    rec["challenge_result"] = res
    return res


def _explain_encoder():
    """Grad-CAM needs the PyTorch encoder; with the ONNX runtime it is loaded on first use (verified file)."""
    pr = STATE["predictor"]
    if pr.model is not None:
        return pr.model
    if STATE["explain_encoder"] is None:
        from src.models.backbone import load_encoder

        STATE["explain_encoder"] = load_encoder(ROOT / STATE["rc"]["backbone"])
    return STATE["explain_encoder"]


def _run_explain(rid: str) -> dict:
    from src.passport.gradcam import gradcam, learned_gradient, overlay

    rec = STORE.get(rid)
    if rec is None:
        return {"request_id": rid, "state": "failed", "reason": "expired", "message": "This result has expired. Re-analyze the image."}
    if "explain_result" in rec:
        return rec["explain_result"]
    if "crop" not in rec or rec["mode"] not in ("deep", "hybrid"):
        return {"request_id": rid, "state": "unavailable", "reason": "no learned model for this result",
                "message": "The heat map needs the deep or hybrid model and a detected vehicle."}
    t0 = time.perf_counter()
    enc = _explain_encoder()
    cls = int(rec["top_prob_class"])
    g, center = learned_gradient(STATE["predictor"].heads[rec["mode"]], int(sum(enc.dims)), cls, with_center=True)
    res = gradcam(enc, rec["crop"], g, center)
    blend, rgba = overlay(rec["crop"], res["map"])
    rec["images"]["heat_overlay.jpg"] = _jpeg(blend, 90)
    rec["images"]["heat.png"] = _png(rgba)
    out = {"request_id": rid, "state": "complete", "method": "Grad-CAM", "mode": rec["mode"],
           "class": _class_entry(cls, 0) | {"score": None}, "members": res["members"],
           "share_definition": res["share_definition"],
           "overlay_url": f"/request-image/{rid}/heat_overlay.jpg", "heat_url": f"/request-image/{rid}/heat.png",
           "duration_ms": round((time.perf_counter() - t0) * 1000, 1),
           "note": ("Where the learned networks found evidence for the top answer (gradient of its logit). "
                    "Hand-crafted features are not mapped here; the Evidence Challenge measures them causally.")}
    rec["explain_result"] = out
    return out


async def _admit(fn, *args):
    if ADMISSION["waiting"] >= CFG["server"]["max_queue"]:
        return None
    t_enq = time.perf_counter()
    ADMISSION["waiting"] += 1
    try:
        await SEM.acquire()
    finally:
        ADMISSION["waiting"] -= 1
    ADMISSION["active"] += 1
    try:
        if fn is _run_pipeline:   # queue time is passed before the optional all-vehicles flag
            return await run_in_threadpool(fn, *args[:3], time.perf_counter() - t_enq, *args[3:])
        return await run_in_threadpool(fn, *args)
    finally:
        ADMISSION["active"] -= 1
        SEM.release()


@app.get("/healthz")
def healthz():
    return {"status": "alive", "version": VERSION}


@app.get("/readyz")
def readyz():
    if STATE["ready"]:
        cal = STATE["calibration"]
        return {"ready": True, "bundle_id": STATE["bundle"], "warmup_ms": STATE["warmup_ms"],
                "detector": STATE["detector"].version,
                "recognition": STATE["predictor"] is not None, "recognition_reason": STATE["recognition_reason"],
                "modes": STATE["predictor"].modes if STATE["predictor"] else [],
                "production_mode": cal["production_mode"] if cal else None,
                "calibration_kind": cal["kind"] if cal else None,
                "backbone": STATE["rc"]["backbone_status"] if STATE["predictor"] else None,
                "references": STATE["references"] is not None, "references_reason": STATE["references_reason"],
                "encoder_runtime": STATE["predictor"].encoder_runtime if STATE["predictor"] else None,
                "encoder_precision": STATE["rc"]["precision"] if STATE["predictor"] else None,
                "head_runtime": STATE["predictor"].head_runtime if STATE["predictor"] else None,
                "head_int8_sha256": (STATE["asset_sha"].get("head_hybrid_int8.onnx")
                                     if STATE["predictor"] and STATE["predictor"].int8_session is not None else None),
                "model_fingerprint": cal["model_fingerprint"][:12] if cal and cal.get("model_fingerprint") else None,
                "members": (STATE["predictor"].model.names if STATE["predictor"] and STATE["predictor"].model is not None
                            else STATE["rc"].get("members")) if STATE["predictor"] else None,
                "features": {"explain": STATE["predictor"] is not None, "all_vehicles": STATE["predictor"] is not None,
                             "max_vehicles": MAX_VEHICLES},
                "app_version": VERSION}
    return JSONResponse(status_code=503, content={"ready": False, "reasons": STATE["reasons"]})


@app.post("/predict")
async def predict(file: UploadFile = File(...), mode: str = Form(""), all_vehicles: str = Form("")):
    from src.vision.decode import DecodeError

    rid = secrets.token_urlsafe(12)
    mode = mode if mode in MODES else CFG["recognition"]["default_mode"]
    if not STATE["ready"]:
        return _error(rid, "error", mode, "not_ready", "The service is still starting. Retry in a moment.", 503)
    max_bytes = CFG["upload"]["max_bytes"]
    data = await file.read(max_bytes + 1)
    if len(data) > max_bytes:
        return _error(rid, "invalid_image", mode, "file_too_large",
                      f"File exceeds {max_bytes // (1024 * 1024)} MB. Choose a smaller image.", 413)
    try:
        out = await _admit(_run_pipeline, data, rid, mode, all_vehicles.lower() in ("1", "true", "yes", "on"))
    except DecodeError as e:
        return _error(rid, "invalid_image", mode, e.code, e.message, 413 if e.code == "file_too_large" else 400)
    except Exception as exc:
        return _error(rid, "error", mode, "internal_error",
                      f"Analysis failed ({type(exc).__name__}). Retry or choose another image.", 500)
    if out is None:
        return _error(rid, "busy", mode, "busy", "The server is busy. Retry in a few seconds.", 503)
    return out


@app.post("/challenge")
async def challenge(payload: dict = Body(...)):
    rid = str(payload.get("request_id", ""))
    if not STATE["ready"] or STATE["predictor"] is None:
        return JSONResponse(status_code=503, content={"request_id": rid, "state": "unavailable", "reason": "not_ready",
                                                      "message": "Recognition is not available right now; the original result is unchanged."})
    try:
        out = await _admit(_run_challenge, rid)
    except Exception as exc:
        return JSONResponse(status_code=500, content={"request_id": rid, "state": "failed", "reason": "internal_error",
                                                      "message": f"Challenge failed ({type(exc).__name__}); the original result is unchanged."})
    if out is None:
        return JSONResponse(status_code=503, content={"request_id": rid, "state": "failed", "reason": "busy",
                                                      "message": "The server is busy. Retry the challenge in a few seconds."})
    code = 200 if out["state"] == "complete" else (404 if out.get("reason") == "expired" else 409)
    return JSONResponse(status_code=code, content=out)


@app.post("/explain")
async def explain(payload: dict = Body(...)):
    rid = str(payload.get("request_id", ""))
    if not STATE["ready"] or STATE["predictor"] is None:
        return JSONResponse(status_code=503, content={"request_id": rid, "state": "unavailable", "reason": "not_ready",
                                                      "message": "Recognition is not available right now."})
    try:
        out = await _admit(_run_explain, rid)
    except Exception as exc:
        return JSONResponse(status_code=500, content={"request_id": rid, "state": "failed", "reason": "internal_error",
                                                      "message": f"Heat map failed ({type(exc).__name__})."})
    if out is None:
        return JSONResponse(status_code=503, content={"request_id": rid, "state": "failed", "reason": "busy",
                                                      "message": "The server is busy. Retry in a few seconds."})
    code = 200 if out["state"] == "complete" else (404 if out.get("reason") == "expired" else 409)
    return JSONResponse(status_code=code, content=out)


@app.get("/request-image/{rid}/{name}")
def request_image(rid: str, name: str):
    rec = STORE.get(rid)
    if rec is None or name not in rec["images"]:
        return JSONResponse(status_code=404, content={"error": {"code": "expired", "message": "This result has expired. Re-analyze the image."}})
    media = "image/png" if name.endswith(".png") else "image/jpeg"
    return Response(content=rec["images"][name], media_type=media, headers={"Cache-Control": "no-store"})


@app.get("/benchmarks")
def benchmarks():
    """Saved evaluation reports for the served bundle, with their populations; not per-upload accuracy."""
    bundle = STATE.get("bundle") or ""
    from src.release import recognition_config

    tag = recognition_config().get("backbone_tag") or ""
    names = [f"e2e_test_{bundle}.json", f"robustness_stress_test_{bundle}.json", f"heads_tune_{tag}.json",
             "classical_tune.json", "detector_tune.json", f"optimization_head_hybrid_{tag}.json"]
    out = {"bundle_id": bundle, "note": "Official test results exist only for the bundle frozen before the test run; "
                                         "tune files are selection-set diagnostics. Full write-up: eval_P5_T35.md in the repository.",
           "reports": {}}
    for name in names:
        p = ROOT / "reports" / name
        if p.exists():
            out["reports"][name] = json.loads(p.read_text(encoding="utf-8"))
    return out


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")
