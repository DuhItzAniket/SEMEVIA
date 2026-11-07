"""r4 ONNX encoder acceptance (issue #5): PyTorch vs ONNX FP32 on all 815 tune annotation crops.

Usage:
  python scripts/onnx_parity_r4.py --backbone <release backbone .pth> --onnx <encoder_fp32.onnx> --heads-report reports/heads_tune_<tag>.json --heads deep hybrid

Pass rule (NEXT.md, "Iteration v2 (r4)"): max absolute embedding difference <= 1e-3 AND, for every listed head,
identical argmax on every crop. Writes reports/onnx_parity_r4_<tag>.json. Both runtimes run on CPU.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402
import numpy as np  # noqa: E402

from src.models.cache_io import cache_meta, load_cache, store_dir  # noqa: E402
from src.models.heads import canonical_logits  # noqa: E402


def main() -> None:
    import os

    import onnxruntime as ort
    import torch
    import yaml

    from src.data.crops import annotation_crop, load_rgb
    from src.data.manifest import read_manifest
    from src.models.backbone import crop_to_tensor, load_encoder

    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--heads-report", required=True)
    ap.add_argument("--heads", nargs="+", default=None,
                    help="heads-report keys to check; default: the served heads in reports/select_r4_tune.json")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--data-root", default=os.environ.get("SEMEVIA_DATA_ROOT"))
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    tag = "ckpt_" + hashlib.sha256(Path(args.backbone).read_bytes()).hexdigest()[:12]
    enc = load_encoder(args.backbone)
    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    sess = ort.InferenceSession(args.onnx, so, providers=["CPUExecutionProvider"])
    names = [i.name for i in sess.get_inputs()]
    idx = json.loads((ROOT / "artifacts/manifests/manifest_index.json").read_text(encoding="utf-8"))
    recs = read_manifest(ROOT / "artifacts/manifests" / idx["partitions"]["tune"]["file"])
    margin = yaml.safe_load((ROOT / "configs/features.yaml").read_text(encoding="utf-8"))["crops"]["margin"]
    sel_path = ROOT / "reports" / "select_r4_tune.json"
    served = list(json.loads(sel_path.read_text(encoding="utf-8"))["rule"]["served_heads"].values()) if sel_path.exists() else None
    if args.heads is None:
        if served is None:
            raise SystemExit("no --heads given and no reports/select_r4_tune.json to read the served heads from")
        args.heads = served
    rep = json.loads((ROOT / args.heads_report).read_text(encoding="utf-8"))
    if rep["backbone"] != tag:
        raise SystemExit(f"heads report is for {rep['backbone']}, not this backbone {tag}")
    for h in args.heads:
        if hashlib.sha256((store_dir() / rep["artifacts"][h]["path"].replace("\\", "/")).read_bytes()).hexdigest() \
                != rep["artifacts"][h]["sha256"]:
            raise SystemExit(f"head {h} does not match its report hash")
    heads = {h: joblib.load(store_dir() / rep["artifacts"][h]["path"].replace("\\", "/")) for h in args.heads}
    kc, _, Hc, _ = load_cache(cache_meta("classical", "tune", "annotation", idx))
    if [str(k) for k in kc] != [r.image_key for r in recs]:
        raise SystemExit("classical tune cache is not row-aligned with the tune manifest")
    Et, Eo = [], []
    t0 = time.time()
    for i, r in enumerate(recs):
        crop, _ = annotation_crop(load_rgb(Path(args.data_root) / r.rel_path), r.box, margin)
        xs = enc.inputs([crop])
        Et.append(enc.embed_inputs(xs).numpy()[0])
        Eo.append(sess.run(None, {n: x.numpy() for n, x in zip(names, xs)})[0][0])
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{len(recs)} {time.time() - t0:.0f}s", flush=True)
    Et, Eo = np.array(Et, np.float64), np.array(Eo, np.float64)
    diff = float(np.abs(Et - Eo).max())
    agree = {}
    for h, head in heads.items():
        zt = canonical_logits(head, np.concatenate([Et, Hc], 1))
        zo = canonical_logits(head, np.concatenate([Eo, Hc], 1))
        agree[h] = {"same_argmax": int((zt.argmax(1) == zo.argmax(1)).sum()), "of": len(recs),
                    "max_abs_logit_diff": float(np.abs(zt - zo).max())}
    ok = diff <= 1e-3 and all(a["same_argmax"] == a["of"] for a in agree.values())
    out = {"backbone_tag": tag, "onnx_sha256": hashlib.sha256(Path(args.onnx).read_bytes()).hexdigest(),
           "population": {"partition": "tune", "count": len(recs), "crops": "annotation"},
           "max_abs_embedding_diff": diff, "heads": agree, "served_heads": served,
           "checked_heads_are_served": served is not None and set(served) <= set(args.heads), "rule": "max abs embedding diff <= 1e-3 and all argmax equal",
           "passed": bool(ok), "threads": args.threads, "wall_seconds": round(time.time() - t0, 1)}
    (ROOT / "reports" / f"onnx_parity_r4_{tag}.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8",
                                                                 newline="\n")
    print(json.dumps(out, indent=1))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
