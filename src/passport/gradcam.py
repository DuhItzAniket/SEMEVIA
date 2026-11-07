"""Grad-CAM heat maps for any SEMEVIA head over one backbone or the r4 ensemble.

The deep and hybrid heads are affine in the learned embedding (standardise -> linear, or log-linear pooling), so
the gradient of the class logit with respect to the embedding is exact and constant: g = dz_c / de. For each
member network, the surrogate g_k . e_k is back-propagated to that member's last spatial feature map (CNN) or last
token layer (ViT), giving Grad-CAM weights alpha = mean spatial gradient per channel and cam = ReLU(sum_c alpha_c
A_c). Member maps are resized to the crop, scaled to [0, 1] and averaged with weights equal to each member's share of
|g . e|, so the map reflects the class score the user actually sees. Hand-crafted features are treated as
constants (they have no spatial gradient); the Evidence Challenge measures their effect causally instead.
"""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image


def learned_gradient(head, n_learned: int, class_id: int) -> np.ndarray:
    """d logit[class_id] / d (raw learned embedding), exact for the affine SEMEVIA heads."""
    from src.models.heads import FusionFeatures, PoolFeatures

    fuse, lin = head[0], head[-1]
    row = int(np.where(np.asarray(lin.classes_) == class_id)[0][0])
    w = np.asarray(lin.coef_[row], dtype=np.float64)
    if isinstance(fuse, PoolFeatures):
        return w[:n_learned].copy()
    if isinstance(fuse, FusionFeatures) and fuse.use_learned:
        return w[:n_learned] / fuse.learned_scaler_.scale_
    raise ValueError("head has no learned branch")


def _member_cam(net, x: torch.Tensor, g: torch.Tensor) -> tuple[np.ndarray, float]:
    """(cam HxW in [0,1], contribution |g . e|) for one member network and its slice g of the head gradient."""
    arch = getattr(net, "arch", "efficientnet_b0")
    with torch.enable_grad():
        if arch == "dinov2_vitb14":
            h = net.features.vit(pixel_values=x).last_hidden_state
            h.retain_grad()
            e = torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=1)
            s = (e[0] * g).sum()
            s.backward()
            tok, gr = h[0, 1:].detach(), h.grad[0, 1:]
            alpha = gr.mean(0)
            cam = torch.relu((tok * alpha).sum(1))
            side = int(round(cam.numel() ** 0.5))
            cam = cam.reshape(side, side)
        else:
            if arch == "efficientnet_b0":
                A = net.features(x)
                rest = lambda a: net.avgpool(a).flatten(1)          # noqa: E731
            else:
                A = net.features[0](x)
                rest = lambda a: net.features[1:](a)                # noqa: E731
            A.retain_grad()
            e = rest(A)
            s = (e[0] * g).sum()
            s.backward()
            alpha = A.grad[0].mean((1, 2))
            cam = torch.relu((A[0].detach() * alpha[:, None, None]).sum(0))
    cam = cam.float().numpy()
    if cam.max() > 0:
        cam = cam / cam.max()
    return cam, float(abs(s.item()))


def gradcam(encoder, crop: np.ndarray, g_full: np.ndarray) -> dict:
    """Combined map (crop-sized float array in [0, 1]) plus each member's share of the class score."""
    xs = encoder.inputs([crop])
    h, w = crop.shape[:2]
    maps, weights, off = [], [], 0
    for (net, _), x, d, name in zip(encoder.members, xs, encoder.dims, encoder.names):
        g = torch.from_numpy(g_full[off:off + d].astype(np.float32))
        off += d
        net.zero_grad(set_to_none=True)
        cam, contrib = _member_cam(net, x.clone(), g)
        big = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR), np.float32) / 255
        maps.append(big)
        weights.append(contrib)
    wsum = sum(weights) or 1.0
    combo = sum(m * (wt / wsum) for m, wt in zip(maps, weights))
    if combo.max() > 0:
        combo = combo / combo.max()
    return {"map": combo, "members": [{"arch": n, "share": round(wt / wsum, 3)} for n, wt in zip(encoder.names, weights)]}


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
