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


def test_gradcam_uses_activation_gradients_only_and_matches_affine_head(ensemble):
    from src.passport.gradcam import gradcam

    path, _ = ensemble
    enc = load_encoder(path)
    crop = (np.random.RandomState(3).rand(40, 70, 3) * 255).astype(np.uint8)
    g = np.random.RandomState(4).randn(sum(enc.dims))
    out = gradcam(enc, crop, g, np.zeros_like(g))
    assert out["map"].shape == (40, 70) and 0 <= out["map"].min() and out["map"].max() <= 1
    e = enc.embed([crop])[0]
    off = 0
    for mem, d in zip(out["members"], enc.dims):     # signed contribution equals g_k . e_k
        assert abs(mem["contribution"] - float(g[off:off + d] @ e[off:off + d])) < 1e-2 * (1 + abs(mem["contribution"]))
        off += d
    assert all(p.grad is None and not p.requires_grad for m, _ in enc.members for p in m.parameters())
