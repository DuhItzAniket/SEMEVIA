"""Compute versioned feature caches for manifest partitions.

Usage:
  python scripts/cache_features.py --features classical --partitions train tune --crop annotation

Each cache stores image keys, labels and vectors plus a JSON sidecar with the manifest hash,
crop policy, feature version and config hash. Consumers refuse caches whose sidecar does not
match the current configuration (see src/models/cache_io.py).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.data.manifest import read_manifest  # noqa: E402
from src.models.cache_io import cache_meta, cache_paths, save_cache, store_dir  # noqa: E402

_DATA_ROOT: Path | None = None


def _init(data_root: str) -> None:
    global _DATA_ROOT
    _DATA_ROOT = Path(data_root)


def _classical_job(args):
    rel, box, margin = args
    from src.data.crops import annotation_crop, load_rgb
    from src.vision.features import extract_classical

    rgb = load_rgb(_DATA_ROOT / rel)
    crop, cbox = annotation_crop(rgb, box, margin)
    return extract_classical(crop, cbox, (rgb.shape[1], rgb.shape[0])).vector


def _learned_cache(recs, data_root: Path, margin: float, backbone: str, batch: int = 32,
                   device: str = "cpu") -> np.ndarray:
    """Pooled embeddings of deterministic annotation crops: 1280-d for EfficientNet-B0, the members' embeddings
    joined in file order for an ensemble file. Runs in FP32 (no autocast) on CPU, or on CUDA when asked."""
    from concurrent.futures import ThreadPoolExecutor

    import torch

    from src.data.crops import annotation_crop, load_rgb
    from src.models.backbone import load_encoder

    torch.set_num_threads(4)
    if device == "cuda":       # strict FP32 (no TF32), so CUDA caches match the CPU runtime as closely as possible
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    enc = load_encoder(backbone).to(device)
    print(f"  encoder input sizes {enc.sizes} on {device}", flush=True)

    def prep(r):
        rgb = load_rgb(data_root / r.rel_path)
        crop, _ = annotation_crop(rgb, r.box, margin)
        return enc.inputs([crop])

    out = []
    with ThreadPoolExecutor(4) as pool:
        for s in range(0, len(recs), batch):
            per = list(pool.map(prep, recs[s:s + batch]))
            xs = [torch.cat([p[i] for p in per]) for i in range(len(enc.sizes))]
            out.append(enc.embed_inputs(xs).numpy().astype(np.float32))
            if (s // batch) % 20 == 0:
                print(f"  {s + len(per)}/{len(recs)}", flush=True)
    return np.concatenate(out)


def _register(backbone: str) -> None:
    """Record the tag's input size (and, for v2 encoders, feature name and preprocessing) for cache metadata."""
    from src.models.backbone import EMBED_DIMS, backbone_input_size, encoder_sizes, preprocess_version
    from src.models.cache_io import register_backbone_size

    if backbone == "imagenet_frozen":
        register_backbone_size("imagenet_frozen", 224)
        return
    import torch

    ck = torch.load(backbone, map_location="cpu", weights_only=False)
    sizes = encoder_sizes(backbone)
    if isinstance(ck, dict) and ck.get("format") == "semevia.ensemble.v1":
        archs = [m["arch"] for m in ck["members"]]
        name = f"ens{len(archs)}_pool{sum(EMBED_DIMS[a] for a in archs)}"
    else:
        arch = (ck.get("config") or {}).get("backbone") or ck.get("arch") or "efficientnet_b0"
        name = "effb0_pool1280" if arch == "efficientnet_b0" else f"{arch}_pool{EMBED_DIMS[arch]}"
    register_backbone_size(backbone_tag(backbone), backbone_input_size(backbone),
                           "+".join(preprocess_version(s) for s in sizes), name)


def load_backbone(backbone: str):
    """'imagenet_frozen' = torchvision ImageNet weights (development only, NOT fine-tuned);
    otherwise a path to a training checkpoint (e.g. best_finetuned.pt)."""
    import torch

    from src.models.backbone import build_model

    if backbone == "imagenet_frozen":
        return build_model(196, pretrained=True).eval()
    from src.models.backbone import model_from_checkpoint

    return model_from_checkpoint(torch.load(backbone, map_location="cpu", weights_only=False))


def backbone_tag(backbone: str) -> str:
    if backbone == "imagenet_frozen":
        return "imagenet_frozen"
    import hashlib

    return "ckpt_" + hashlib.sha256(Path(backbone).read_bytes()).hexdigest()[:12]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", choices=["classical", "learned"], default="classical")
    ap.add_argument("--backbone", default="imagenet_frozen", help="imagenet_frozen or path to a training checkpoint")
    ap.add_argument("--partitions", nargs="+", default=["train", "tune"])
    ap.add_argument("--crop", choices=["annotation"], default="annotation")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu",
                    help="encoder device for learned caches (r1-r3 caches were CPU; recorded in the cache metadata)")
    ap.add_argument("--data-root", default=os.environ.get("SEMEVIA_DATA_ROOT"))
    args = ap.parse_args()
    if not args.data_root or not Path(args.data_root).is_dir():
        raise SystemExit("set SEMEVIA_DATA_ROOT or --data-root")
    idx = json.loads((ROOT / "artifacts/manifests/manifest_index.json").read_text(encoding="utf-8"))
    import yaml

    margin = yaml.safe_load((ROOT / "configs/features.yaml").read_text(encoding="utf-8"))["crops"]["margin"]
    if args.features == "learned":
        # Record the encoder input size first: cache_meta() below reads it into preprocess_version.
        _register(args.backbone)
    for part in args.partitions:
        btag = backbone_tag(args.backbone) if args.features == "learned" else None
        meta = cache_meta(args.features, part, args.crop, idx, btag)
        npz, _ = cache_paths(meta)
        if npz.exists():
            print(f"skip {part}: cache exists {npz.name}")
            continue
        recs = read_manifest(ROOT / "artifacts/manifests" / idx["partitions"][part]["file"])
        t = time.time()
        if args.features == "learned":
            X = _learned_cache(recs, Path(args.data_root), margin, args.backbone, device=args.device)
        else:
            jobs = [(r.rel_path, r.box, margin) for r in recs]
            with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.data_root,)) as ex:
                X = np.stack(list(ex.map(_classical_job, jobs, chunksize=32)))
        if not np.isfinite(X).all():
            raise SystemExit("non-finite features")
        meta.update(count=len(recs), elapsed_s=round(time.time() - t, 1), dim=int(X.shape[1]))
        if args.features == "learned" and args.device != "cpu":
            meta["device"] = args.device
        save_cache(meta, [r.image_key for r in recs], np.array([r.class_id for r in recs]), X)
        print(f"{part}: {X.shape} in {meta['elapsed_s']} s -> {npz}")
    print("store:", store_dir())
    if args.features == "learned":
        print("backbone tag:", backbone_tag(args.backbone))


if __name__ == "__main__":
    main()
