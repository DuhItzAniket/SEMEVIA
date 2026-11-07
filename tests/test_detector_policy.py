from src.models.detector import Detection, select_target


def _d(box, score):
    return Detection(box=box, score=score, coco_class="car", vehicle=True)


def test_largest_box_above_threshold_wins():
    small_conf = _d([0, 0, 10, 10], 0.95)
    big = _d([0, 0, 50, 50], 0.40)
    below = _d([0, 0, 100, 100], 0.10)
    sel, i = select_target([small_conf, big, below], threshold=0.25)
    assert sel is big and i == 1


def test_no_candidate_above_threshold():
    sel, i = select_target([_d([0, 0, 10, 10], 0.2)], threshold=0.25)
    assert sel is None and i is None


def test_tie_on_area_prefers_higher_score():
    a, b = _d([0, 0, 10, 10], 0.5), _d([5, 5, 15, 15], 0.6)
    assert select_target([a, b], 0.25)[0] is b


def test_refine_candidates_replaces_box_keeps_gate_and_score():
    from src.models.detector import Detection, refine_candidates

    cands = [Detection(box=[10, 10, 110, 60], score=0.9, coco_class="car", vehicle=True),
             Detection(box=[300, 300, 320, 320], score=0.4, coco_class="truck", vehicle=True)]
    ft = [([12, 11, 108, 62], 0.95), ([14, 12, 100, 58], 0.99), ([0, 0, 5, 5], 0.99)]
    out = refine_candidates(cands, ft)
    assert out[0].box == [14, 12, 100, 58] and out[0].score == 0.9 and out[0].coco_class == "car"
    assert out[1].box == [300, 300, 320, 320]          # no fine-tuned box overlaps: COCO box kept
    assert len(out) == len(cands)
