"""EfficientNet-B0 backbone with a 196-class head, plus freezing helpers.

The same deterministic crop preprocessing (`crop_to_tensor`) is used for validation,
feature caching and inference so every consumer sees identical inputs.
"""
from __future__ import annotations

import hashlib

import numpy as np
import torch
import torchvision
from PIL import Image

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
PREPROCESS_VERSION = "crop_squash224_bilinear_imagenetnorm_v1"   # the 224 px version (r1, r2)


def preprocess_version(size: int = 224) -> str:
    """Version string of crop_to_tensor at a given square input size (224 gives PREPROCESS_VERSION)."""
    return f"crop_squash{int(size)}_bilinear_imagenetnorm_v1"


_SIZE_CACHE: dict = {}


def backbone_input_size(spec) -> int:
    """Input size a backbone was trained at: 'input_size' in a released backbone file, config['input_size'] in a
    training checkpoint, else 224 (torchvision ImageNet weights and every bundle before r3)."""
    spec = str(spec)
    if spec == "imagenet_frozen":
        return 224
    if spec not in _SIZE_CACHE:
        import torch

        ck = torch.load(spec, map_location="cpu", weights_only=False)
        size = 224
        if isinstance(ck, dict):
            size = ck.get("input_size") or (ck.get("config") or {}).get("input_size") or 224
        _SIZE_CACHE[spec] = int(size)
    return _SIZE_CACHE[spec]


def encoder_sizes(spec) -> list[int]:
    """Input size of every member, in member order (one entry for a single backbone)."""
    spec = str(spec)
    if spec == "imagenet_frozen":
        return [224]
    key = ("sizes", spec)
    if key not in _SIZE_CACHE:
        ck = torch.load(spec, map_location="cpu", weights_only=False)
        if isinstance(ck, dict) and ck.get("format") == ENSEMBLE_FORMAT:
            _SIZE_CACHE[key] = [int(m["input_size"]) for m in ck["members"]]
        else:
            _SIZE_CACHE[key] = [backbone_input_size(spec)]
    return _SIZE_CACHE[key]


ARCHS = ("efficientnet_b0", "convnext_base", "efficientnet_v2_s", "dinov2_vitb14")
EMBED_DIMS = {"efficientnet_b0": 1280, "convnext_base": 1024, "efficientnet_v2_s": 1280, "dinov2_vitb14": 1536}
# DINOv2 ViT-B/14 (facebook/dinov2-base, Apache-2.0) architecture, so a checkpoint rebuilds without the Hugging Face hub.
DINOV2_BASE = {"hidden_size": 768, "num_hidden_layers": 12, "num_attention_heads": 12, "mlp_ratio": 4, "patch_size": 14,
               "image_size": 518, "layerscale_value": 1.0, "layer_norm_eps": 1e-6, "qkv_bias": True,
               "use_swiglu_ffn": False, "hidden_act": "gelu"}


class _DinoBody(torch.nn.Module):
    """DINOv2 encoder returning [CLS token, mean of patch tokens] (1536-d), the standard DINOv2 linear-probe feature."""

    def __init__(self, pretrained: bool, drop_path: float = 0.0):
        super().__init__()
        from transformers import Dinov2Config, Dinov2Model

        if pretrained:
            self.vit = Dinov2Model.from_pretrained("facebook/dinov2-base", drop_path_rate=drop_path)
        else:
            self.vit = Dinov2Model(Dinov2Config(**DINOV2_BASE, drop_path_rate=drop_path))

    def forward(self, x):
        h = self.vit(pixel_values=x).last_hidden_state
        return torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=1)


class Net(torch.nn.Module):
    """Uniform layout for the v2 backbones: `features` maps an image batch to a pooled embedding and
    `classifier` (dropout + linear) maps the embedding to class logits."""

    def __init__(self, arch: str, body: torch.nn.Module, num_classes: int, dropout: float):
        super().__init__()
        self.arch = arch
        self.embed_dim = EMBED_DIMS[arch]
        self.features = body
        self.classifier = torch.nn.Sequential(torch.nn.Dropout(dropout), torch.nn.Linear(self.embed_dim, num_classes))

    def embed(self, x):
        return self.features(x)

    def forward(self, x):
        return self.classifier(self.features(x))


def build_model(num_classes: int = 196, pretrained: bool = True, arch: str = "efficientnet_b0",
                drop_path: float = 0.0, dropout: float = 0.2) -> torch.nn.Module:
    """efficientnet_b0 keeps the original torchvision layout (r1-r3 checkpoints); the v2 archs use Net."""
    if arch == "efficientnet_b0":
        weights = torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        m = torchvision.models.efficientnet_b0(weights=weights)
        m.classifier[1] = torch.nn.Linear(m.classifier[1].in_features, num_classes)
        return m
    if arch == "convnext_base":
        m = torchvision.models.convnext_base(weights="IMAGENET1K_V1" if pretrained else None,
                                             stochastic_depth_prob=drop_path)
        body = torch.nn.Sequential(m.features, m.avgpool, m.classifier[0], torch.nn.Flatten(1))
    elif arch == "efficientnet_v2_s":
        m = torchvision.models.efficientnet_v2_s(weights="IMAGENET1K_V1" if pretrained else None,
                                                 stochastic_depth_prob=drop_path)
        body = torch.nn.Sequential(m.features, m.avgpool, torch.nn.Flatten(1))
    elif arch == "dinov2_vitb14":
        body = _DinoBody(pretrained, drop_path)
    else:
        raise ValueError(f"unknown backbone arch {arch!r}; expected one of {ARCHS}")
    return Net(arch, body, num_classes, dropout)


def model_from_checkpoint(ck: dict) -> torch.nn.Module:
    """Rebuild a training checkpoint's network (any arch) and load its weights, in eval mode."""
    cfg = ck.get("config") or {}
    m = build_model(cfg.get("num_classes", 196), pretrained=False, arch=cfg.get("backbone", "efficientnet_b0"))
    m.load_state_dict(ck["model"])
    return m.eval()


def set_trainable(model: torch.nn.Module, prefixes: list[str]) -> list[str]:
    names = []
    for n, p in model.named_parameters():
        p.requires_grad = any(n == pre or n.startswith(pre + ".") for pre in prefixes)
        if p.requires_grad:
            names.append(n)
    return names


def train_mode_respecting_freeze(model: torch.nn.Module, prefixes: list[str]) -> None:
    """Train mode for trainable blocks; frozen blocks (incl. their BatchNorm stats) stay in eval."""
    model.train()
    for n, mod in model.named_modules():
        if n and not any(n == pre or n.startswith(pre + ".") or pre.startswith(n + ".") for pre in prefixes):
            if not any(pre.startswith(n + ".") for pre in prefixes):
                mod.eval()


def param_digest(model: torch.nn.Module, prefix: str) -> str:
    h = hashlib.sha256()
    for n, p in model.named_parameters():
        if n.startswith(prefix):
            h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def crop_to_tensor(crop_rgb: np.ndarray, size: int = 224) -> torch.Tensor:
    im = Image.fromarray(crop_rgb).resize((size, size), Image.BILINEAR)
    x = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1)
    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)
    return (x - mean) / std


@torch.inference_mode()
def embed_and_logits(model: torch.nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (pooled embedding, logits) for a batch, in eval mode (1280-d for EfficientNet-B0)."""
    model.eval()
    if hasattr(model, "embed"):
        f = model.embed(x)
    else:
        f = model.avgpool(model.features(x)).flatten(1)
    return f, model.classifier(f)


# ---------------------------------------------------------------------------------------------------------------
# Encoders (v2): one object for a single backbone or for the r4 three-member ensemble.
# An ensemble file holds every member's weights, arch and input size; its embedding is the members' pooled
# embeddings joined in file order, so heads, caches, bundles and fingerprints treat it as one backbone file.
ENSEMBLE_FORMAT = "semevia.ensemble.v1"


class Encoder:
    """Crop images -> embedding rows. members: list of (network, input_size). Inference only, CPU or CUDA."""

    def __init__(self, members: list, names: list[str] | None = None):
        self.members = [(m.eval(), int(s)) for m, s in members]
        for m, _ in self.members:              # inference only (Grad-CAM differentiates activations, not weights)
            m.requires_grad_(False)
        self.names = names or [getattr(m, "arch", "efficientnet_b0") for m, _ in self.members]
        self.device = torch.device("cpu")

    @property
    def is_ensemble(self) -> bool:
        return len(self.members) > 1

    @property
    def sizes(self) -> list[int]:
        return [s for _, s in self.members]

    @property
    def dims(self) -> list[int]:
        return [EMBED_DIMS.get(n, 1280) for n in self.names]

    @property
    def preprocess_version(self) -> str:
        return "+".join(preprocess_version(s) for s in self.sizes)

    def to(self, device) -> "Encoder":
        self.device = torch.device(device)
        self.members = [(m.to(self.device), s) for m, s in self.members]
        return self

    def inputs(self, crops_rgb: list[np.ndarray]) -> list[torch.Tensor]:
        """One normalised batch per distinct member input size, in member order."""
        cache: dict[int, torch.Tensor] = {}
        out = []
        for s in self.sizes:
            if s not in cache:
                cache[s] = torch.stack([crop_to_tensor(c, s) for c in crops_rgb])
            out.append(cache[s])
        return out

    @torch.inference_mode()
    def embed_inputs(self, xs: list[torch.Tensor]) -> torch.Tensor:
        parts = [embed_and_logits(m, x.to(self.device))[0].float().cpu() for (m, _), x in zip(self.members, xs)]
        return torch.cat(parts, dim=1)

    def embed(self, crops_rgb: list[np.ndarray]) -> np.ndarray:
        return self.embed_inputs(self.inputs(crops_rgb)).numpy().astype(np.float64)

    def member_classifiers(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """(W, b) of each member's own 196-class linear layer, for logit pooling."""
        out = []
        for m, _ in self.members:
            lin = m.classifier[-1]
            out.append((lin.weight.detach().cpu().double().numpy(), lin.bias.detach().cpu().double().numpy()))
        return out


def make_ensemble_file(checkpoints: list, out_path) -> dict:
    """Pack fine-tuned training checkpoints (best_finetuned.pt) into one ensemble file (weights + arch + size)."""
    from pathlib import Path

    members = []
    for p in checkpoints:
        p = Path(p)
        ck = torch.load(p, map_location="cpu", weights_only=False)
        cfg, st = ck["config"], ck["state"]
        if st.get("finetune_epochs_completed", 0) < 1:
            raise SystemExit(f"{p}: no completed fine-tuning epoch")
        members.append({"arch": cfg["backbone"], "input_size": int(cfg["input_size"]), "run_name": cfg["run_name"],
                        "num_classes": int(cfg["num_classes"]), "model": ck["model"],
                        "source_checkpoint_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                        "best_ft_tune_top1": st.get("best_ft_top1"),
                        "finetune_epochs_completed": st.get("finetune_epochs_completed")})
    payload = {"format": ENSEMBLE_FORMAT, "members": members, "input_size": max(m["input_size"] for m in members)}
    torch.save(payload, out_path)
    return {k: v for k, v in payload.items() if k != "members"} | {
        "members": [{k: v for k, v in m.items() if k != "model"} for m in members]}


def load_encoder(spec) -> Encoder:
    """'imagenet_frozen', a training checkpoint, a released backbone file (B0 or one v2 arch), or an ensemble file."""
    spec = str(spec)
    if spec == "imagenet_frozen":
        return Encoder([(build_model(196, pretrained=True), 224)])
    ck = torch.load(spec, map_location="cpu", weights_only=False)
    if isinstance(ck, dict) and ck.get("format") == ENSEMBLE_FORMAT:
        mem = []
        for m in ck["members"]:
            net = build_model(m["num_classes"], pretrained=False, arch=m["arch"])
            net.load_state_dict(m["model"])
            mem.append((net, m["input_size"]))
        return Encoder(mem, [m["arch"] for m in ck["members"]])
    if isinstance(ck, dict) and "config" in ck and "model" in ck:
        return Encoder([(model_from_checkpoint(ck), int(ck["config"].get("input_size", 224)))])
    if isinstance(ck, dict) and "model" in ck:
        net = build_model(196, pretrained=False, arch=ck.get("arch", "efficientnet_b0"))
        net.load_state_dict(ck["model"])
        return Encoder([(net, int(ck.get("input_size", 224)))])
    # torchvision ImageNet EfficientNet-B0 state dict: features only (the 196-class classifier is unused)
    net = build_model(196, pretrained=False)
    missing, unexpected = net.load_state_dict({k: v for k, v in ck.items() if not k.startswith("classifier")}, strict=False)
    if any(not k.startswith("classifier") for k in missing) or unexpected:
        raise RuntimeError("backbone weights do not match EfficientNet-B0 features")
    return Encoder([(net, 224)])
