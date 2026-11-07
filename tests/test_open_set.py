"""r4 open-set rule (issue #1): probability AND nearest-reference similarity."""
import numpy as np

from src.passport.calibration import choose_open_set
from src.passport.references import max_similarity


def test_open_set_prefers_the_pair_that_stops_negatives_while_keeping_positives():
    rng = np.random.RandomState(0)
    n = 400
    known_conf = rng.uniform(0.6, 1.0, n)
    known_sim = rng.uniform(0.45, 0.9, n)
    correct = np.ones(n, bool)
    # negatives: confident (probability alone cannot stop them) but far from every training reference
    neg_conf = np.full(20, 0.95)
    neg_sim = np.full(20, 0.30)
    r = choose_open_set(known_conf, known_sim, correct, neg_conf, neg_sim, [0.1, 0.5])
    assert r["feasible"]
    assert r["similarity_threshold"] > 0.30          # a similarity rule was chosen
    row = next(t for t in r["table"] if t["threshold"] == r["threshold"]
               and t["similarity_threshold"] == r["similarity_threshold"])
    assert row["negatives_accepted"] == 0 and row["correct_retention"] >= 0.95


def test_open_set_without_useful_similarity_keeps_the_plain_rule():
    known_conf = np.linspace(0.5, 1, 100)
    known_sim = np.linspace(0.5, 0.9, 100)
    r = choose_open_set(known_conf, known_sim, np.ones(100, bool), np.array([0.0]), np.array([-1.0]), [0.1, 0.3])
    assert r["similarity_threshold"] == -1.0 and r["threshold"] == 0.1


def test_max_similarity():
    idx = {"emb": np.eye(3, dtype=np.float16)}
    assert abs(max_similarity(idx, np.array([0, 2.0, 0])) - 1.0) < 1e-6
    assert max_similarity(idx, np.zeros(3)) is None


def test_fingerprint_unchanged_for_r3_and_pins_reference_index_for_open_set():
    import json
    from pathlib import Path

    import pytest

    from src.passport.calibration import detector_descriptor, model_fingerprint, record_open_set

    m = json.loads(Path("artifacts/release_manifest.json").read_text(encoding="utf-8"))
    assert detector_descriptor() is None                         # this branch's runtime.yaml is still the r3 detector
    base = model_fingerprint(m, "hybrid", "torch")
    assert model_fingerprint(m, "hybrid", "torch", open_set=False) == base
    with_ref = model_fingerprint(m, "hybrid", "torch", open_set=True)
    assert with_ref != base
    m2 = json.loads(json.dumps(m))
    for a in m2["assets"]:
        if a["name"] == "reference_index.npz":
            a["sha256"] = "0" * 64
    assert model_fingerprint(m2, "hybrid", "torch", open_set=True) != with_ref
    assert model_fingerprint(m2, "hybrid", "torch") == base
    m3 = {"assets": [a for a in m["assets"] if a["name"] != "reference_index.npz"]}
    with pytest.raises(ValueError):
        model_fingerprint(m3, "hybrid", "torch", open_set=True)
    assert record_open_set({"reject": {"similarity_threshold": 0.4}}) and not record_open_set({"reject": {"threshold": 0.5}})
