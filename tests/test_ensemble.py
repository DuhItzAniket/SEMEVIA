"""r4 ensemble encoder, logit-pooling head and multi-arch backbones (random weights; no data or downloads)."""
import numpy as np
import pytest
import torch

from src.models.backbone import (EMBED_DIMS, build_model, embed_and_logits, encoder_sizes, load_encoder,
                                 make_ensemble_file)
from src.models.heads import FusionFeatures, canonical_logits, pooled_head


def _fake_checkpoint(path, arch, size, seed):
    torch.manual_seed(seed)
    m = build_model(196, pretrained=False, arch=arch)
    torch.save({"model": m.state_dict(), "config": {"backbone": arch, "input_size": size, "run_name": f"t_{arch}",
                                                     "num_classes": 196},
                "state": {"finetune_epochs_completed": 1, "best_ft_top1": 0.5}}, path)
    return m.eval()


@pytest.fixture(scope="module")
def ensemble(tmp_path_factory):
    d = tmp_path_factory.mktemp("ens")
    nets = [_fake_checkpoint(d / "a.pt", "efficientnet_v2_s", 96, 1), _fake_checkpoint(d / "b.pt", "dinov2_vitb14", 70, 2)]
    make_ensemble_file([d / "a.pt", d / "b.pt"], d / "ens.pth")
    return d / "ens.pth", nets


def test_ensemble_embedding_is_members_joined_in_order(ensemble):
    path, nets = ensemble
    enc = load_encoder(path)
    assert enc.is_ensemble and enc.sizes == [96, 70] == encoder_sizes(path)
    assert enc.dims == [EMBED_DIMS["efficientnet_v2_s"], EMBED_DIMS["dinov2_vitb14"]]
    crops = [(np.random.RandomState(i).rand(50, 80, 3) * 255).astype(np.uint8) for i in range(2)]
    e = enc.embed(crops)
    assert e.shape == (2, sum(enc.dims)) and np.isfinite(e).all()
    xs = enc.inputs(crops)
    for k, (net, x) in enumerate(zip(nets, xs)):
        f, _ = embed_and_logits(net, x)
        off = sum(enc.dims[:k])
        np.testing.assert_allclose(e[:, off:off + enc.dims[k]], f.double().numpy(), rtol=1e-5, atol=1e-5)


def test_member_classifiers_reproduce_member_logits(ensemble):
    path, nets = ensemble
    enc = load_encoder(path)
    crops = [(np.random.RandomState(5).rand(60, 60, 3) * 255).astype(np.uint8)]
    e = enc.embed(crops)
    off = 0
    for (W, b), net, x, d in zip(enc.member_classifiers(), nets, enc.inputs(crops), enc.dims):
        _, z = embed_and_logits(net, x)
        np.testing.assert_allclose(e[:, off:off + d] @ W.T + b, z.double().numpy(), rtol=1e-4, atol=1e-4)
        off += d


def test_pooled_head_equals_mean_of_tempered_member_logits():
    rng = np.random.RandomState(0)
    dims, C = [3, 4], 196
    wb = [(rng.randn(C, d), rng.randn(C)) for d in dims]
    temps = [0.5, 2.0]
    e = rng.randn(7, sum(dims))
    z = canonical_logits(pooled_head(wb, temps, dims), np.concatenate([e, rng.randn(7, 1816)], 1))
    ref = ((e[:, :3] @ wb[0][0].T + wb[0][1]) / 0.5 + (e[:, 3:] @ wb[1][0].T + wb[1][1]) / 2.0) / 2
    np.testing.assert_allclose(z, ref, atol=1e-10)


def test_fusion_features_n_learned_and_old_pickles():
    rng = np.random.RandomState(1)
    X = rng.randn(300, 40 + 1816)
    f = FusionFeatures(True, ("lbp", "hsv"), 8, "per_feature", n_learned=40).fit(X)
    assert f.transform(X).shape[1] == 40 + 8
    del f.__dict__["n_learned"]          # a head pickled before r4 has no n_learned attribute
    assert f._n == 1280


def test_multi_arch_forward_shapes():
    for arch, size in (("efficientnet_v2_s", 64), ("dinov2_vitb14", 56)):
        m = build_model(196, pretrained=False, arch=arch).eval()
        f, z = embed_and_logits(m, torch.zeros(1, 3, size, size))
        assert f.shape == (1, EMBED_DIMS[arch]) and z.shape == (1, 196)


_GRADCAM_CHILD = r"""
import sys, numpy as np
sys.path.insert(0, sys.argv[2])
from src.models.backbone import load_encoder
from src.passport.gradcam import gradcam
enc = load_encoder(sys.argv[1])
crop = (np.random.RandomState(3).rand(40, 70, 3) * 255).astype(np.uint8)
g = np.random.RandomState(4).randn(sum(enc.dims))
out = gradcam(enc, crop, g, np.zeros_like(g))
assert out["map"].shape == (40, 70) and 0 <= out["map"].min() and out["map"].max() <= 1
e = enc.embed([crop])[0]
off = 0
for mem, d in zip(out["members"], enc.dims):
    assert abs(mem["contribution"] - float(g[off:off + d] @ e[off:off + d])) < 1e-2 * (1 + abs(mem["contribution"]))
    off += d
assert all(p.grad is None and not p.requires_grad for m, _ in enc.members for p in m.parameters())
print("GRADCAM_OK", flush=True)
"""


def test_gradcam_uses_activation_gradients_only_and_matches_affine_head(ensemble):
    """Runs in a child process so the autograd pass cannot affect other tests; the child must print its verdict and
    exit cleanly. (Hiding the GPU with CUDA_VISIBLE_DEVICES=-1 makes torch 2.14.1 crash at interpreter exit on this
    Windows laptop, so the child inherits the normal environment; Grad-CAM itself runs on the CPU.)"""
    import os
    import subprocess
    import sys
    from pathlib import Path

    path, _ = ensemble
    env = dict(os.environ, HF_HUB_OFFLINE="1")
    r = subprocess.run([sys.executable, "-c", _GRADCAM_CHILD, str(path), str(Path(__file__).resolve().parents[1])],
                       capture_output=True, text=True, env=env, timeout=600)
    assert "GRADCAM_OK" in r.stdout and r.returncode == 0, r.stdout + r.stderr


def test_dinov2_gradcam_target_carries_the_cls_gradient():
    """The CLS half of the DINOv2 embedding must reach the token map (target = input of the last block)."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    child = r"""
import sys, torch
sys.path.insert(0, sys.argv[1])
from src.models.backbone import build_model
m = build_model(196, pretrained=False, arch="dinov2_vitb14").eval(); m.requires_grad_(False)
vit = m.features.vit
x = torch.randn(1, 3, 56, 56)
with torch.no_grad():
    H = vit(pixel_values=x, output_hidden_states=True).hidden_states[-2]
H = H.detach().requires_grad_(True)
o = vit.encoder.layer[-1](H); o = o[0] if isinstance(o, (tuple, list)) else o
w = torch.randn(768)
cls_only = (vit.layernorm(o)[0, 0] * w).sum()      # CLS output: reaches patch tokens only through the last attention
(g,) = torch.autograd.grad(cls_only, H)
assert float(g[0, 1:].abs().sum()) > 0
print("CLS_OK", flush=True)
"""
    env = dict(os.environ, HF_HUB_OFFLINE="1")
    r = subprocess.run([sys.executable, "-c", child, str(Path(__file__).resolve().parents[1])],
                       capture_output=True, text=True, env=env, timeout=600)
    assert "CLS_OK" in r.stdout and r.returncode == 0, r.stdout + r.stderr


def test_pooled_hybrid_head_on_full_rows():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    rng = np.random.RandomState(7)
    dims, C = [3, 5], 196
    wb = [(rng.randn(C, d), rng.randn(C)) for d in dims]
    hc = rng.randn(400, 1816)
    cp = make_pipeline(StandardScaler(), LogisticRegression(max_iter=30)).fit(hc, np.arange(400) % C)
    e = rng.randn(400, sum(dims))
    X = np.concatenate([e, hc], 1)
    z = canonical_logits(pooled_head(wb, [1.0, 2.0], dims, cp, 0.1), X)
    deep = canonical_logits(pooled_head(wb, [1.0, 2.0], dims), X)
    np.testing.assert_allclose(z, deep + 0.1 * canonical_logits(cp, hc), atol=1e-9)


def test_pooled_head_slices_transform_for_the_int8_path():
    rng = np.random.RandomState(9)
    dims = [3, 4]
    head = pooled_head([(rng.randn(196, d), rng.randn(196)) for d in dims], [1.0, 1.0], dims)
    X = rng.randn(5, sum(dims) + 1816)
    F = head[:-1].transform(X)              # used by the INT8 runtime and scripts/optimize_head.py
    np.testing.assert_allclose(F @ head[-1].coef_.T + head[-1].intercept_, canonical_logits(head, X), atol=1e-10)
