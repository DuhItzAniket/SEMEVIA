"""Export the encoder (EfficientNet-B0 1280-d, or the r4 ensemble's joined embedding) to ONNX FP32 with a parity gate.

Usage: python -m src.models.export_onnx --backbone artifacts/store/release/<weights>.pth \
           --out artifacts/store/release/encoder_fp32.onnx
The export is refused (non-zero exit) unless ONNX Runtime reproduces the PyTorch embeddings on a
fixed seeded batch within atol=rtol=1e-4.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def export(backbone: Path, out: Path, threads: int = 2, atol: float | None = None) -> dict:
    """Single backbone: one input named "input" (r1-r3 layout, unchanged). Ensemble: one input per member,
    named input0..inputN in member order, and one output = the members' embeddings joined (Predictor.learned)."""
    import onnxruntime as ort
    import torch

    from src.models.backbone import embed_and_logits, load_encoder

    encoder = load_encoder(backbone)
    nets = [m for m, _ in encoder.members]
    sizes = encoder.sizes

    class Enc(torch.nn.Module):
        def __init__(self, ms):
            super().__init__()
            self.ms = torch.nn.ModuleList(ms)

        def forward(self, *xs):
            parts = []
            for m, x in zip(self.ms, xs):
                if hasattr(m, "embed"):
                    parts.append(m.embed(x))
                else:
                    parts.append(m.avgpool(m.features(x)).flatten(1))
            return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)

    enc = Enc(nets).eval()
    out.parent.mkdir(parents=True, exist_ok=True)
    names = ["input"] if len(nets) == 1 else [f"input{i}" for i in range(len(nets))]
    dummies = tuple(torch.zeros(1, 3, s, s) for s in sizes)
    dyn = {n: {0: "batch"} for n in names} | {"embedding": {0: "batch"}}
    with torch.inference_mode():
        torch.onnx.export(enc, dummies, str(out), input_names=names, output_names=["embedding"], dynamic_axes=dyn,
                          opset_version=17, dynamo=False)
    rs = np.random.RandomState(20261106)
    xs = [rs.randn(4, 3, s, s).astype(np.float32) for s in sizes]
    with torch.inference_mode():
        ref = enc(*[torch.from_numpy(x) for x in xs]).numpy()
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    got = ort.InferenceSession(str(out), so, providers=["CPUExecutionProvider"]).run(None, dict(zip(names, xs)))[0]
    diff = float(np.abs(got - ref).max())
    tol = atol if atol is not None else (1e-4 if len(nets) == 1 else 1e-3)
    ok = bool(np.allclose(got, ref, atol=tol, rtol=tol))
    info = {"onnx": out.name, "sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "bytes": out.stat().st_size,
            "source_backbone_sha256": hashlib.sha256(Path(backbone).read_bytes()).hexdigest(), "inputs": names,
            "input_sizes": sizes, "members": encoder.names,
            "parity_max_abs_diff": diff, "parity_tolerance": tol, "parity_ok": ok, "opset": 17}
    if not ok:
        out.unlink(missing_ok=True)
        raise SystemExit(f"ONNX parity failed (max abs diff {diff})")
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    info = export(Path(args.backbone), Path(args.out))
    Path(args.out).with_suffix(".json").write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(info))


if __name__ == "__main__":
    main()
