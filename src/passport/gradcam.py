"""Grad-CAM heat maps for any SEMEVIA head over one backbone or the r4 ensemble.

The deep and hybrid heads are affine in the learned embedding (standardise -> linear, or log-linear pooling), so
the gradient of the class logit with respect to the embedding is exact and constant: g = dz_c / de. For each
member network, the surrogate g_k . e_k is back-propagated to that member's last spatial feature map (CNN), or to
the token map entering its last transformer block (ViT, so both the CLS half and the patch-mean half of the
embedding are mapped), giving Grad-CAM weights alpha = mean spatial gradient per channel and
cam = ReLU(sum_c alpha_c A_c). Gradients are taken only with respect to that map (never the weights). Member maps
are resized to the crop, scaled to [0, 1] and averaged with weights equal to each member's share of the positive
evidence g_k . (e_k - c_k) (c = the head's centring vector), so the map reflects the class score the user sees.
Hand-crafted features are treated as constants (they have no spatial gradient); the Evidence Challenge measures
their effect causally instead.
"""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image


def learned_gradient(head, n_learned: int, class_id: int, with_center: bool = False):
    """d logit[class_id] / d (raw learned embedding), exact for the affine SEMEVIA heads. With with_center, also
    the centring vector c such that the learned branch contributes g . (e - c) to the logit."""
    from src.models.heads import FusionFeatures, PoolFeatures

    fuse, lin = head[0], head[-1]
    row = int(np.where(np.asarray(lin.classes_) == class_id)[0][0])
    w = np.asarray(lin.coef_[row], dtype=np.float64)
    if isinstance(fuse, PoolFeatures):
        g, c = w[:n_learned].copy(), np.zeros(n_learned)
    elif isinstance(fuse, FusionFeatures) and fuse.use_learned:
        g, c = w[:n_learned] / fuse.learned_scaler_.scale_, fuse.learned_scaler_.mean_.astype(np.float64)
    else:
        raise ValueError("head has no learned branch")
    return (g, c) if with_center else g


def _member_cam(net, x: torch.Tensor, g: torch.Tensor, c: torch.Tensor) -> tuple[np.ndarray, float]:
    """(cam HxW in [0,1], signed contribution g . (e - c)) for one member and its slice of the head gradient."""
    arch = getattr(net, "arch", "efficientnet_b0")
    if arch == "dinov2_vitb14":
        vit = net.features.vit
        with torch.no_grad():
            H = vit(pixel_values=x, output_hidden_states=True).hidden_states[-2]   # input of the last block
        H = H.detach().requires_grad_(True)
        with torch.enable_grad():
            o = vit.encoder.layer[-1](H)
            o = o[0] if isinstance(o, (tuple, list)) else o
            h = vit.layernorm(o)
            e = torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=1)
            s = ((e[0] - c) * g).sum()
            (gr,) = torch.autograd.grad(s, H)
        tok, gr = H[0, 1:].detach(), gr[0, 1:]
        cam = torch.relu((tok * gr.mean(0)).sum(1))
        side = int(round(cam.numel() ** 0.5))
        cam = cam.reshape(side, side)
    else:
        with torch.no_grad():
            A = net.features(x) if arch == "efficientnet_b0" else net.features[0](x)
        A = A.detach().requires_grad_(True)
        with torch.enable_grad():
            e = net.avgpool(A).flatten(1) if arch == "efficientnet_b0" else net.features[1:](A)
            s = ((e[0] - c) * g).sum()
            (gr,) = torch.autograd.grad(s, A)
        cam = torch.relu((A[0].detach() * gr[0].mean((1, 2))[:, None, None]).sum(0))
    cam = cam.float().numpy()
    if cam.max() > 0:
        cam = cam / cam.max()
    return cam, float(s.item())


def gradcam(encoder, crop: np.ndarray, g_full: np.ndarray, center: np.ndarray | None = None) -> dict:
    """Combined map (crop-sized float array in [0, 1]) plus each member's share of the positive class evidence."""
    xs = encoder.inputs([crop])
    h, w = crop.shape[:2]
    center = np.zeros_like(g_full) if center is None else center
    maps, contribs, off = [], [], 0
    for (net, _), x, d in zip(encoder.members, xs, encoder.dims):
        g = torch.from_numpy(g_full[off:off + d].astype(np.float32))
        c = torch.from_numpy(center[off:off + d].astype(np.float32))
        off += d
        cam, contrib = _member_cam(net, x.to(next(net.parameters()).device), g, c)
        big = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR), np.float32) / 255
        maps.append(big)
        contribs.append(contrib)
    pos = [max(v, 0.0) for v in contribs]
    wsum = sum(pos)
    weights = [v / wsum for v in pos] if wsum > 0 else [1.0 / len(pos)] * len(pos)
    definition = ("share of positive evidence g.(e - c) for the shown class, per member network" if wsum > 0 else
                  "equal weights: no member network had positive evidence for the shown class")
    combo = sum(m * wt for m, wt in zip(maps, weights))
    if combo.max() > 0:
        combo = combo / combo.max()
    return {"map": combo,
            "members": [{"arch": n, "share": round(wt, 3), "contribution": round(v, 4)}
                        for n, wt, v in zip(encoder.names, weights, contribs)],
            "share_definition": definition}


def _turbo(v: np.ndarray) -> np.ndarray:
    """Turbo-like colour ramp for v in [0, 1] (polynomial fit), HxW -> HxWx3 uint8."""
    v = np.clip(v, 0, 1)[..., None]
    r = 0.13572 + v * (4.6154 + v * (-42.6603 + v * (132.1311 + v * (-152.9424 + v * 59.2864))))
    g = 0.09140 + v * (2.1942 + v * (4.8430 + v * (-14.1850 + v * (4.2773 + v * 2.8296))))
    b = 0.10667 + v * (12.6419 + v * (-60.5820 + v * (110.3628 + v * (-89.9031 + v * 27.3482))))
    return (np.clip(np.concatenate([r, g, b], -1), 0, 1) * 255).astype(np.uint8)


def overlay(crop: np.ndarray, cam: np.ndarray, floor: float = 0.15) -> tuple[np.ndarray, np.ndarray]:
    """(blended RGB uint8, RGBA heat layer uint8). Weak responses below `floor` stay transparent."""
    heat = _turbo(cam)
    a = np.clip((cam - floor) / (1 - floor), 0, 1) ** 0.8 * 0.7
    blend = (crop.astype(np.float32) * (1 - a[..., None]) + heat.astype(np.float32) * a[..., None]).astype(np.uint8)
    rgba = np.concatenate([heat, (a / 0.7 * 235)[..., None].astype(np.uint8)], -1)
    return blend, rgba
