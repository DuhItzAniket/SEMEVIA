"""Authoritative crop inference shared by the app, evaluation and the Evidence Challenge.

score_crops(mode, crops) recomputes every branch the mode's head uses (learned embedding and/or
handcrafted features) for each crop, so challenge variants are scored by exactly the deployed
pipeline. Modes: classical (handcrafted head), deep (matched learned-only head), hybrid (fused).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.models.heads import canonical_logits
from src.vision.features import extract_classical

MODES = ("classical", "deep", "hybrid")


@dataclass
class CropInput:
    crop: np.ndarray                 # HxWx3 uint8 RGB
    box: list[float]                 # crop location in the source image (canonical ltrb)
    image_size: tuple[int, int]      # (w, h) of the source image


class Predictor:
    def __init__(self, heads: dict[str, Path], backbone: str | Path, torch_threads: int = 2,
                 encoder_runtime: str = "torch", onnx_encoder: str | Path | None = None,
                 hybrid_head_runtime: str = "sklearn", head_int8: str | Path | None = None):
        import joblib
        import torch

        torch.set_num_threads(torch_threads)
        self.heads = {m: joblib.load(p) for m, p in heads.items()}
        unknown = set(self.heads) - set(MODES)
        if unknown:
            raise ValueError(f"unknown modes {unknown}")
        if encoder_runtime not in ("torch", "onnx_fp32"):
            raise ValueError("encoder_runtime must be torch or onnx_fp32")
        from src.models.head_onnx import RUNTIMES

        if hybrid_head_runtime not in RUNTIMES:
            raise ValueError(f"hybrid_head_runtime must be one of {RUNTIMES}")
        self.int8_session = None
        if hybrid_head_runtime == "onnx_int8":
            if "hybrid" not in self.heads or head_int8 is None or not Path(head_int8).is_file():
                raise ValueError("onnx_int8 hybrid head needs the hybrid joblib (fusion transform) and the INT8 ONNX file")
            from src.models.head_onnx import session

            self.int8_session = session(Path(head_int8), torch_threads)
        self.hybrid_head_runtime = hybrid_head_runtime
        self.backbone_spec = str(backbone)
        self.encoder_runtime = encoder_runtime
        self.input_size = 224
        self.model = None          # the Encoder (one backbone or the r4 ensemble) when the torch runtime is used
        self.session = None
        self.sizes = [224]
        if any(m in self.heads for m in ("deep", "hybrid")):
            from src.models.backbone import encoder_sizes

            self.sizes = encoder_sizes(backbone)
            self.input_size = max(self.sizes)
            if encoder_runtime == "onnx_fp32":
                import onnxruntime as ort

                so = ort.SessionOptions()
                so.intra_op_num_threads = torch_threads
                self.session = ort.InferenceSession(str(onnx_encoder), so, providers=["CPUExecutionProvider"])
                self.onnx_inputs = [i.name for i in self.session.get_inputs()]
            else:
                from src.models.backbone import load_encoder

                self.model = load_encoder(backbone)

    @classmethod
    def from_config(cls, rc: dict, root: Path, torch_threads: int, encoder_runtime: str | None = None) -> "Predictor":
        """The release's predictor as configured (recognition_config): one place that resolves both runtimes."""
        return cls({m: Path(root) / p for m, p in rc["heads"].items()}, Path(root) / rc["backbone"], torch_threads,
                   encoder_runtime=encoder_runtime or rc.get("encoder_runtime", "torch"),
                   onnx_encoder=Path(root) / rc["onnx_encoder"] if rc.get("onnx_encoder") else None,
                   hybrid_head_runtime=rc.get("hybrid_head_runtime", "sklearn"),
                   head_int8=Path(root) / rc["head_int8"] if rc.get("head_int8") else None)

    @property
    def head_runtime(self) -> dict[str, str]:
        return {m: (self.hybrid_head_runtime if m == "hybrid" else "sklearn") for m in self.modes}

    def _logits(self, mode: str, X: np.ndarray) -> np.ndarray:
        if mode == "hybrid" and self.int8_session is not None:
            from src.models.head_onnx import row_wise_logits

            return row_wise_logits(self.int8_session, self.heads["hybrid"][:-1].transform(X))
        return canonical_logits(self.heads[mode], X)

    @property
    def has_encoder(self) -> bool:
        return self.model is not None or self.session is not None

    @property
    def modes(self) -> list[str]:
        return [m for m in MODES if m in self.heads]

    @property
    def preprocess_version(self) -> str:
        from src.models.backbone import preprocess_version

        return "+".join(preprocess_version(s) for s in self.sizes)

    def learned(self, crops: list[CropInput]) -> np.ndarray:
        import torch

        from src.models.backbone import crop_to_tensor

        if self.session is not None:
            # One ONNX input per member, named input (single backbone) or input0..inputN (ensemble), member order.
            by_size: dict[int, np.ndarray] = {}
            feed = {}
            for name, s in zip(self.onnx_inputs, self.sizes):
                if s not in by_size:
                    by_size[s] = torch.stack([crop_to_tensor(c.crop, s) for c in crops]).numpy()
                feed[name] = by_size[s]
            return self.session.run(None, feed)[0].astype(np.float64)
        return self.model.embed([c.crop for c in crops])

    def classical(self, crops: list[CropInput], want_views: bool = False):
        res = [extract_classical(c.crop, c.box, c.image_size, want_views=want_views) for c in crops]
        return np.stack([r.vector for r in res]).astype(np.float64), res

    def score_features(self, mode: str, learned: np.ndarray | None, hc: np.ndarray) -> np.ndarray:
        """Score precomputed branch features (used by batch evaluation to avoid recomputing)."""
        X = hc if mode == "classical" else np.concatenate([learned, hc], axis=1)
        z = self._logits(mode, X)
        if not np.isfinite(z).all():
            raise RuntimeError("non-finite logits")
        return z

    def score_crops(self, mode: str, crops: list[CropInput], want_views: bool = False) -> tuple[np.ndarray, list]:
        if mode not in self.heads:
            raise KeyError(f"mode {mode} not available")
        hc, hc_res = self.classical(crops, want_views)
        if mode == "classical":
            X = hc
        else:
            X = np.concatenate([self.learned(crops), hc], axis=1)
        z = self._logits(mode, X)
        if not np.isfinite(z).all():
            raise RuntimeError("non-finite logits")
        return z, hc_res


def _load_backbone(spec):
    """The network of a single-backbone file (r1-r3 tooling such as scripts/optimize.py); not for ensembles."""
    from src.models.backbone import load_encoder

    enc = load_encoder(spec)
    if enc.is_ensemble:
        raise ValueError("an ensemble file has several networks; use load_encoder")
    return enc.members[0][0]
