"""Assemble eval_P5_<TeamID>.md from saved report files, in the PS5 metric order.

Usage: python scripts/report.py --team-id T35 --usns "USN1,USN2" [--out eval_P5_T35.md] [--allow-pending] [--readme]

Every number is read from a reports/*.json or artifacts/*.json file and printed with its population
and source file. Reports are selected by the release bundle and backbone tag recorded in
artifacts/release_manifest.json / release_config.json, never by "latest file". Final (official test)
sections stay "pending" until the P6 test reports for the current bundle exist. Nothing is typed in by hand.

r4 (three-member ensemble, NEXT.md "Iteration v2 (r4) decision record") adds: per-member training table
(reports/training/<run>_summary.json), detector/fusion selection matrix (reports/select_r4_tune.json),
fine-tuned detector run (reports/training/detector_yolo11n_cars_r4_*), release-rule box
(reports/r4_release_rule.json = stage B, r4_stage_c_result.json = stage C, latency_r4_<bundle>.json), ONNX encoder acceptance
(onnx_parity_r4_<tag>.json) and the two-signal open-set reject rule. A freeze or final calibration that
belongs to another backbone is ignored (with a warning), and a missing source renders as "pending" or
"not run" with the reason; required r4 sources that are missing stop the script with a clear message.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PENDING = "pending (official test run after the P5 freeze, P6)"
PENDING_R4 = ("pending (r4 reaches the test split only after its freeze and only if its pre-registered release rule "
              "passes; see Model iterations)")
# Pairs of Stanford Cars makes/models sold as badge-engineered twins (same vehicle, different badge).
TWINS = [("Chevrolet Express", "GMC Savana"), ("Chevrolet Tahoe", "GMC Yukon"), ("Chevrolet Traverse", "GMC Acadia"),
         ("Dodge Sprinter", "Mercedes-Benz Sprinter"), ("Ram C/V", "Dodge Caravan"), ("Ram C/V", "Chrysler Town and Country"),
         ("Chevrolet Avalanche", "Cadillac Escalade EXT")]
MODES = ("classical", "deep", "hybrid")
ARCH = {"efficientnet_b0": "EfficientNet-B0", "convnext_base": "ConvNeXt-Base",
        "efficientnet_v2_s": "EfficientNetV2-S", "dinov2_vitb14": "DINOv2 ViT-B/14"}
DET = {"A": "stock COCO YOLO11n", "B": "YOLO11n fine-tuned on the train-split Stanford boxes",
       "C": "COCO YOLO11n vehicle gate with boxes refined by the fine-tuned YOLO11n"}
DET_RUN = "detector_yolo11n_cars_r4"          # reports/training/<DET_RUN>_{summary.json,results.csv}
R4_RECORD = "Iteration v2 (r4) decision record"


def read(rel: str):
    p = ROOT / rel
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def find(pattern: str):
    """Exactly one match or None; several matches are an error (ambiguous source)."""
    files = sorted(glob.glob(str(ROOT / "reports" / pattern)))
    if len(files) > 1:
        raise SystemExit(f"ambiguous report source for {pattern}: {[Path(f).name for f in files]}")
    return (json.loads(Path(files[0]).read_text(encoding="utf-8")), Path(files[0]).name) if files else (None, None)


def pct(v):
    return "n/a" if v is None else f"{100 * v:.1f}%"


def frac(r):
    """A {numerator, denominator, value} ratio as '75.6% (616/815)'."""
    if r is None or r.get("value") is None:
        return "n/a"
    n = r["numerator"]
    n = f"{n:.0f}" if isinstance(n, float) and float(n).is_integer() else (f"{n:.1f}" if isinstance(n, float) else n)
    return f"{pct(r['value'])} ({n}/{r['denominator']})"


def manifest_rows(name: str) -> dict:
    with open(ROOT / "artifacts/manifests" / name, encoding="utf-8") as f:
        return {r["image_key"]: r for r in csv.DictReader(f)}


def mb(b):
    return f"{b / 1e6:.1f} MB" if b >= 1e5 else f"{b / 1e3:.1f} KB"


def history_configs() -> list[str]:
    """artifacts/history/<iteration>/release_config.json in iteration order (r3 before r3-int8, r10 after r9)."""
    def key(f):
        n = Path(f).parent.name
        m = re.match(r"r(\d+)", n)
        return (int(m.group(1)) if m else 10 ** 6, n)

    return sorted(glob.glob(str(ROOT / "artifacts/history/*/release_config.json")), key=key)


def fig(name: str) -> str | None:
    """Cite a figure only if make_figures.py produced it (it removes stale ones)."""
    return f"reports/figures/{name}" if (ROOT / "reports/figures" / name).exists() else None


# --- r4 helpers (H1-H10 of the r4 report plan) ----------------------------------------------------------
def served_heads(rc: dict) -> dict:
    return rc.get("served_heads") or {"deep": "deep", "hybrid": "hybrid"}


def iteration_name(rc: dict, hist: list) -> str:
    """A new backbone tag gives r{max+1}; the same tag as the last history entry plus the INT8 head gives <last>-int8."""
    names, tags = [h[0] for h in hist], [h[1].get("backbone_tag") for h in hist]
    nums = [int(m.group(1)) for m in (re.match(r"r(\d+)", n) for n in names) if m]
    if rc.get("backbone_tag") not in tags:
        return f"r{1 + max(nums)}" if nums else ("r1" if not names else "current")
    if rc.get("hybrid_head_runtime") == "onnx_int8" and names and not names[-1].endswith("-int8"):
        return f"{names[-1]}-int8"
    return "current"


def current_freeze(rc: dict, freeze, cal):
    """Ignore a freeze / final calibration that belongs to another backbone or fingerprint (e.g. r3-int8's while r4
    is promoted on development calibration)."""
    tag = rc.get("backbone_tag", "imagenet_frozen")
    if freeze and freeze.get("backbone") != tag:
        print(f"WARNING artifacts/production_freeze.json is for {freeze.get('backbone')}, not {tag}; ignored")
        freeze = None
    if cal and (not freeze or cal.get("backbone") != tag or cal.get("model_fingerprint") != freeze.get("model_fingerprint")):
        print(f"WARNING artifacts/calibration_final.json (backbone {cal.get('backbone')}) does not match the current "
              f"freeze; ignored")
        cal = None
    return freeze, cal


def det_variant(freeze, sel=None, sel_cur=False) -> str:
    """A/B/C from the freeze's detector_variant (absent = A); without a freeze, from the release's detector config."""
    if freeze is not None:
        dv = freeze.get("detector_variant")
        return "A" if not dv else ("C" if dv.get("refine") else "B")
    try:
        from src.passport.calibration import detector_descriptor

        dv = detector_descriptor()
        return "A" if not dv else ("C" if dv.get("refine") else "B")
    except Exception:  # noqa: BLE001 - src not importable: fall back to the tune selection
        return sel["rule"]["detector"] if (sel and sel_cur) else "A"


def member_runs(rc: dict) -> list[str]:
    return re.findall(r"\((\w+), (?:\d+ fine-tuning|tune top-1)", rc.get("backbone_status", ""))


def train_configs() -> dict:
    import yaml

    out = {}
    for cf in sorted(glob.glob(str(ROOT / "configs/train*.yaml"))):
        c = yaml.safe_load(Path(cf).read_text(encoding="utf-8")) or {}
        if c.get("run_name"):
            out[c["run_name"]] = c
    return out


def member_summaries(rc: dict) -> list:
    """(summary, file name, training config) per member run named in backbone_status; repo files only."""
    cfgs, out = train_configs(), []
    for rn in member_runs(rc):
        p = ROOT / f"reports/training/{rn}_summary.json"
        if not p.exists():
            raise SystemExit(f"missing {p.relative_to(ROOT)}: copy the run's summary.json (C:\\semevia\\store\\runs\\{rn}\\"
                             f"summary.json) to reports/training/{rn}_summary.json first")
        s = json.loads(p.read_text(encoding="utf-8"))
        if s.get("smoke") or s.get("run_name") != rn:
            raise SystemExit(f"{p.relative_to(ROOT)}: smoke run or mismatched run_name ({s.get('run_name')})")
        out.append((s, p.name, cfgs.get(rn, {})))
    return out


def member_sizes(heads) -> list[int]:
    return [int(x) for x in re.findall(r"squash(\d+)", (heads or {}).get("preprocess_version", ""))]


def r4_oracle_preregistered() -> bool:
    """True when the r4 decision record in NEXT.md lists the ground-truth-crop oracle study among its test uses."""
    p = ROOT / "NEXT.md"
    if not p.exists():
        return False
    t = p.read_text(encoding="utf-8")
    i = t.find(f"## {R4_RECORD}")
    if i < 0:
        return False
    j = t.find("\n## ", i + 1)
    return "ground-truth-crop oracle" in " ".join(t[i:j if j > 0 else None].split())


def r4_record_dates() -> tuple[str | None, str | None]:
    """(date the r4 decision record was written, date the oracle study was added to it), read from NEXT.md."""
    p = ROOT / "NEXT.md"
    if not p.exists():
        return None, None
    t = p.read_text(encoding="utf-8")
    i = t.find(f"## {R4_RECORD}")
    if i < 0:
        return None, None
    j = t.find("\n## ", i + 1)
    sec = " ".join(t[i:j if j > 0 else None].split())
    w = re.search(r"written (\d{4}-\d{2}-\d{2})", sec)
    a = re.search(r"ground-truth-crop oracle.*?added to this record on (\d{4}-\d{2}-\d{2})", sec)
    return (w.group(1) if w else None), (a.group(1) if a else None)


def oracle_test_use_text(orc: dict, orc_f: str, n_earlier: int, cite: bool = True) -> str:
    """Disclosure of the current bundle's ground-truth-crop test run as a test-split use."""
    written, added = r4_record_dates()
    pre = orc.get("preregistered_in")
    return (f"The ground-truth-crop oracle study of this bundle ("
            + (f"`reports/{orc_f}`, " if cite else "") + f"{orc['population']['count']:,} test images) is a further use of the test split, ground-truth-crop test use number {n_earlier + 1}"
            + (f"; it is pre-registered in NEXT.md \"{pre}\"" if pre else "; it has no pre-registration record")
            + (f", added to that record on {added} as an amendment to the record written {written}, before any r4 test "
               f"number existed" if added and written else "")
            + "; no decision depends on it.")


def bb_label(rc: dict) -> str:
    """An archived release's backbone label, with its epoch count spelled out: the count in backbone_status is the best
    (released) fine-tuning epoch, not the number of epochs fine-tuned (reports/training/<run>_summary.json)."""
    lab = rc.get("backbone_status", "")
    m = re.search(r"\((\w+), (\d+) fine-tuning epoch\(s\)", lab)
    p = ROOT / f"reports/training/{m.group(1)}_summary.json" if m else None
    if not (p and p.exists()):
        return lab
    s = json.loads(p.read_text(encoding="utf-8"))
    best = member_info(s, {})["best_ep"]
    if best != int(m.group(2)):
        raise SystemExit(f"{rc.get('bundle_id')}: backbone label epoch {m.group(2)} != best fine-tuning epoch {best} "
                         f"in {p.relative_to(ROOT)}")
    return lab.replace(m.group(0), f"({m.group(1)}, best fine-tuning epoch {best} of "
                                   f"{s['finetune_epochs_completed']} completed")


def oracle_absent_text(bundle: str, readme: bool = False) -> str:
    if r4_oracle_preregistered():
        return ("standard protocol (ground-truth car crop): pending (pre-registered in NEXT.md as part of this iteration's "
                "test use; not run yet)" if readme else
                f"Standard protocol (ground-truth crop): pending (pre-registered in NEXT.md \"{R4_RECORD}\" as part of this "
                f"iteration's test use; no `reports/oracle_test_{bundle}.json` yet; the earlier runs are for superseded "
                f"bundles, see Model iterations).")
    return ("standard protocol (ground-truth car crop): not run for this iteration (not part of its pre-registered test "
            "use)" if readme else
            "Standard protocol (ground-truth crop): not run for this iteration (not part of its pre-registered test "
            "use); the last such run is for a superseded bundle (see Model iterations).")


def active_sim(d) -> float | None:
    """The similarity threshold of a reject record when it can reject anything. The open-set grid's first value, -1.0
    ("no similarity rule"), accepts every cosine, so a record carrying -1.0 is a probability-only rule."""
    s = (d or {}).get("similarity_threshold")
    return s if s is not None and s > -1.0 else None


def sim_searched_none(d) -> bool:
    """The record comes from the open-set search, which chose no similarity threshold (-1.0)."""
    return (d or {}).get("similarity_threshold") is not None and active_sim(d) is None


def heads_identical(heads, sv: dict) -> bool:
    a = (heads or {}).get("artifacts", {})
    return sv["hybrid"] in a and sv["deep"] in a and a[sv["hybrid"]]["sha256"] == a[sv["deep"]]["sha256"]


def head_family(heads, name: str) -> str:
    sp = (((heads or {}).get("heads") or {}).get(name) or {}).get("spec") or {}
    return "ii" if ("fusion" in sp or "pool" in name) else "i"


def weights_label(w) -> str:
    if not w:
        return "unknown weights"
    if str(w).upper().startswith("IMAGENET"):
        return "ImageNet weights"
    if str(w).startswith("facebook/dinov2"):
        return f"`{w}` (self-supervised DINOv2, not ImageNet labels)"
    return f"`{w}` weights"


def member_info(s: dict, c: dict) -> dict:
    hist = s["history"]
    unfrozen = sorted({k for h in hist for k, v in (h.get("pretrained_changed") or {}).items() if v})
    order = [h["stage"] for h in hist]
    stages = sorted(set(order), key=order.index)
    ft_hist = [h for h in hist if h.get("pretrained_changed")]
    best_ep = next((i + 1 for i, h in enumerate(ft_hist) if h["tune"]["top1"] == s["best_tune_top1_finetuned"]), None)
    planned = (sum(st["epochs"] for st in c["stages"] if any(not x.startswith("classifier") for x in st["trainable"]))
               if c else None)
    stop = ("early stopping on tune" if planned and s["finetune_epochs_completed"] < planned
            else "full schedule, no early stop")
    return {"unfrozen": unfrozen, "stages": stages, "best_ep": best_ep, "planned": planned, "stop": stop,
            "size": c.get("input_size", 224) if c else None}


def classification_table(e2e):
    L = ["| Mode | End-to-end top-1 | End-to-end top-5 | Matched-primary top-1 | Predicted-crop top-1 |",
         "|---|---|---|---|---|"]
    for m in MODES:
        v = e2e["modes"][m]
        L.append(f"| {m} | {frac(v['end_to_end_top1'])} | {frac(v['end_to_end_top5'])} | "
                 f"{frac(v['matched_primary_top1'])} | {frac(v['predicted_crop_top1'])} |")
    return L


def localization_table(e2e, det_label=None):
    """det_label (r4): name the detector actually served instead of evaluate.py's fixed source text."""
    L = ["| Path (mode) | Mean IoU (valid boxes) | Mean IoU (0 for misses) | Recall@0.50 | No box | Wrong target |",
         "|---|---|---|---|---|---|"]
    for m in ("classical", "hybrid"):
        loc = e2e["modes"][m]["localization"]
        src = e2e["modes"][m]["localization_source"]
        if det_label and m != "classical":
            src = f"{det_label} primary target"
        L.append(f"| {src} ({m}) | {loc['mean_iou_valid_selected']['value']:.3f} | "
                 f"{loc['mean_iou_zero_for_failures']['value']:.3f} | {frac(loc['primary_recall_at_iou'])} | "
                 f"{loc['missing']} | {loc['wrong_target_below_thr']} |")
    return L


def ap_table(e2e):
    L = ["| Mode | 196-category AP50 | 196-category AP50:95 | Predictions / ground truth |", "|---|---|---|---|"]
    for m in MODES:
        a = e2e["modes"][m]["fine_grained_ap"]
        L.append(f"| {m} | {a['AP50']:.3f} | {a['AP50_95']:.3f} | {a['num_predictions']} / {a['num_ground_truth']} |")
    return L


def passport_lines(p):
    c, s, a = p["calibration_matched_primary"], p["sets_all_inputs"], p["accepted"]
    if active_sim(a) is not None:
        rej = (f"* Reject rule: max calibrated probability >= {a['threshold']} AND nearest-reference cosine >= "
               f"{a['similarity_threshold']:.3f}: retention {frac(a['retention'])}, ")
    elif sim_searched_none(a):
        rej = (f"* Reject threshold {a['threshold']} (max calibrated probability; the open-set search on tune chose no "
               f"similarity threshold): retention {frac(a['retention'])}, ")
    else:
        rej = f"* Reject threshold {a['threshold']} (max calibrated probability): retention {frac(a['retention'])}, "
    return [f"* Calibration (matched-primary rows, n={c['n']}; {c['excluded_miss_or_wrong_target']} misses/wrong targets "
            f"excluded): ECE (10 bins) raw {c['ece_raw']:.3f}, temperature-scaled {c['ece_calibrated']['ece']:.3f}; "
            f"NLL {c['nll_raw']:.3f} -> {c['nll_calibrated']:.3f}.",
            rej + f"accepted end-to-end accuracy {frac(a['accepted_end_to_end_accuracy'])}.",
            f"* Passport candidate sets (all inputs): coverage {frac(s['coverage'])}, mean size {s['mean_set_size']:.2f}, "
            f"median size {s['median_set_size']:.0f}, singletons {frac(s['singleton'])} with singleton accuracy "
            f"{frac(s['singleton_accuracy'])}, empty sets {frac(s['empty'])}."]


def member_table(train_sums, heads) -> list[str]:
    """r4: one row per ensemble member (training summary joined with the heads report's ensemble_members)."""
    ms = (heads or {}).get("ensemble_members") or []
    if ms and len(ms) != len(train_sums):
        raise SystemExit(f"heads report lists {len(ms)} ensemble members, backbone_status names {len(train_sums)} runs")
    L = [f"Fine-tuning: {len(train_sums)} ensemble members, each fine-tuned separately on the train split; each "
         f"member's released checkpoint is its best fine-tuning epoch by tune top-1 (training configs "
         f"`configs/train*.yaml`, summaries in `reports/training/`):", "",
         "| Member run | Architecture | Pretrained weights | Input px | FT epochs completed / planned | Stop | Best FT epoch | "
         "Checked pretrained blocks changed | Best tune top-1 (training eval) | Own-classifier tune top-1 / top-5 (heads report) "
         "| Tune T | Embed dim | Source |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    diffs = []
    for i, (s, f, c) in enumerate(train_sums):
        info, m = member_info(s, c), (ms[i] if ms else {})
        if m and c and m.get("arch") != c.get("backbone"):
            raise SystemExit(f"member order mismatch: heads report member {i} is {m.get('arch')}, run {s['run_name']} "
                             f"is {c.get('backbone')}")
        own = (f"{m['own_classifier_tune_top1']:.4f} / {m['own_classifier_tune_top5']:.4f}"
               if "own_classifier_tune_top1" in m else "n/a")
        L.append(f"| `{s['run_name']}` | {ARCH.get(c.get('backbone'), c.get('backbone', '?'))} | {weights_label(c.get('weights'))} | "
                 f"{info['size'] or '?'} | {s['finetune_epochs_completed']} / {info['planned'] or '?'} | {info['stop']} | "
                 f"{info['best_ep']} | {', '.join(info['unfrozen']) or 'none'} | {s['best_tune_top1_finetuned']:.4f} | {own} | "
                 f"{m.get('temperature_tune', 'n/a')} | {m.get('embed_dim', 'n/a')} | `reports/training/{f}` |")
        if "own_classifier_tune_top1" in m and round(m["own_classifier_tune_top1"], 4) != round(s["best_tune_top1_finetuned"], 4):
            diffs.append(f"`{s['run_name']}` {s['best_tune_top1_finetuned']:.4f} vs {m['own_classifier_tune_top1']:.4f}")
    L += ["", "The two tune top-1 columns use different protocols (the training script's evaluation of the network's own "
          "classifier during training vs the same classifier on the cached tune features used by the heads report, "
          f"`scripts/fit_heads.py`) and must not be mixed" + (f"; they differ for {'; '.join(diffs)}" if diffs else "")
          + f". Fine-tuning requirement met by every member: "
          f"{all(s.get('fine_tuning_requirement_met') for s, _, _ in train_sums)}.", ""]
    return L


def selection_lines(sel, heads=None) -> list[str]:
    """r4 tune selection matrix (detector A/B/C x head) and its generated rule outcome and callouts."""
    e, r, dfn = sel["end_to_end_top1"], sel["rule"], sel.get("definitions", {})
    dets = list(e)
    hn = list(e[dets[0]])
    negs = sel["tune_negatives_with_target_box"]
    L = [f"Detector and fusion selection on the tune split (`reports/select_r4_tune.json`, "
         f"{sel['population']['count']} tune photos, manifest `{sel['population']['manifest_sha256'][:12]}`; cells are "
         f"{dfn.get('metric', 'end-to-end top-1')} numerators; NEXT.md \"{R4_RECORD}\"):", "",
         "| Detector | " + " | ".join(f"`{h}` ({head_family(heads, h)})" for h in hn)
         + " | Tune negatives with a target box | Eligible |",
         "|---|" + "---|" * len(hn) + "---|---|"]
    for d in dets:
        cells = []
        for h in hn:
            c = f"{e[d][h]['numerator']}/{e[d][h]['denominator']}"
            cells.append(f"**{c}**" if d == r["detector"] and h == r["production_head"] else c)
        L.append(f"| {d}{' (chosen)' if d == r['detector'] else ''}: {dfn.get(d, DET.get(d, ''))} | " + " | ".join(cells)
                 + f" | {negs[d]} | {'yes' if d in r['eligible_detectors'] else 'no'} |")
    L += ["", f"Rule outcome (generated from the report): detector {r['detector']} (eligible: "
          f"{', '.join(r['eligible_detectors'])}); best hybrid head `{r['best_hybrid']}`, best deep head `{r['best_deep']}`, "
          f"deep minus hybrid {100 * r['deep_minus_hybrid']:+.2f} pt; production head `{r['production_head']}` (mode "
          f"`{r['production_mode']}`, fusion family ({r['family']})); served heads deep `{r['served_heads']['deep']}`, "
          f"hybrid `{r['served_heads']['hybrid']}`."]
    call = []
    best = max(((d, h) for d in dets for h in hn), key=lambda dh: e[dh[0]][dh[1]]["numerator"])
    if best[0] not in r["eligible_detectors"]:
        call.append(f"the highest top-1 in the matrix was detector {best[0]} ({e[best[0]][best[1]]['numerator']}/"
                    f"{e[best[0]][best[1]]['denominator']}, `{best[1]}`), ineligible under the negative rule "
                    f"({negs[best[0]]} tune negatives with a target box vs {negs.get('A')} for A)")
    if "hybrid" in hn:
        chosen = e[r["detector"]]["hybrid"]["numerator"]
        tied = [d for d in r["eligible_detectors"] if d != r["detector"] and e[d]["hybrid"]["numerator"] == chosen]
        if tied:
            call.append(f"on the fusion-(i) hybrid head that decides the detector, {', '.join(tied)} tied "
                        f"{r['detector']} ({chosen}/{e[r['detector']]['hybrid']['denominator']}); the tie went to the "
                        f"earlier letter ({r['detector']})")
    ed, bh = e[r["detector"]], r["best_hybrid"]
    ties = [h for h in hn if h.startswith("hybrid") and h != bh and head_family(heads, h) == head_family(heads, bh)
            and ed[h]["numerator"] == ed[bh]["numerator"]]
    if ties:
        first = all(hn.index(bh) < hn.index(t) for t in ties)
        call.append(f"on detector {r['detector']}, `{bh}` tied {', '.join(f'`{t}`' for t in ties)} "
                    f"({ed[bh]['numerator']}/{ed[bh]['denominator']}); the pre-registered rule fixed only ties between "
                    f"families (ties go to (i)), so the within-family tie went to "
                    + ("the first listed head" if first else f"`{bh}`") + f" (`{bh}`), a script choice")
    if sel.get("note"):
        call.append(f"from the report: {sel['note'].rstrip('.')}")
    if call:
        L += ["", "Notes (generated): " + "; ".join(call) + "."]
    f = fig("select_r4_tune.png")
    L += ([f"Figure: `{f}`."] if f else []) + [""]
    return L


def detector_run_lines(sel) -> list[str]:
    """r4: the fine-tuned detector run used by candidates B and C (copied into reports/training/)."""
    sp, cp = ROOT / f"reports/training/{DET_RUN}_summary.json", ROOT / f"reports/training/{DET_RUN}_results.csv"
    for p in (sp, cp):
        if not p.exists():
            raise SystemExit(f"missing {p.relative_to(ROOT)}: copy C:\\semevia\\store\\runs\\detector\\yolo11n_cars_r4\\"
                             f"{'summary.json' if p == sp else 'results.csv'} there first")
    ds = json.loads(sp.read_text(encoding="utf-8"))
    if ds.get("best_sha256") != sel.get("ft_detector_sha256"):
        raise SystemExit(f"{sp.name}: best.pt sha256 {str(ds.get('best_sha256'))[:12]} differs from the selection report's "
                         f"ft_detector_sha256 {str(sel.get('ft_detector_sha256'))[:12]}")
    with open(cp, encoding="utf-8") as f:
        rows = [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(f)]
    k50, k95, kp, kr = "metrics/mAP50(B)", "metrics/mAP50-95(B)", "metrics/precision(B)", "metrics/recall(B)"
    best = max(rows, key=lambda r: float(r[k95]))
    last = rows[-1]
    hp = ds.get("hyper", {})
    m = lambda r: (f"mAP50 {float(r[k50]):.3f}, mAP50-95 {float(r[k95]):.3f}, precision {float(r[kp]):.3f}, "  # noqa: E731
                   f"recall {float(r[kr]):.3f}")
    di = read(f"reports/training/{DET_RUN}_dataset_info.json")
    data = (f" ({di['train']['images']:,} train / {di['tune']['images']:,} tune images, "
            f"`reports/training/{DET_RUN}_dataset_info.json`)" if di else "")
    L = [f"Fine-tuned detector used by candidates B and C (run `{ds.get('run')}`, `reports/training/{sp.name}`, "
         f"`reports/training/{cp.name}`): YOLO11n started from the stock COCO weights (sha256 "
         f"`{str(ds.get('start_weights_sha256'))[:12]}`) and trained on the train-split Stanford boxes{data}, single class "
         f"{hp.get('single_cls')}, imgsz {hp.get('imgsz')}, batch {hp.get('batch')}, optimizer {hp.get('optimizer')} lr0 "
         f"{hp.get('lr0')}, cosine LR {hp.get('cos_lr')}, mosaic {hp.get('mosaic')}, patience {hp.get('patience')}; "
         f"{len(rows)} of {hp.get('epochs')} planned epochs ran, validation (and the best.pt choice) on the tune split. "
         f"Epoch with the highest tune mAP50-95: {best['epoch']} ({m(best)}); last epoch {last['epoch']} ({m(last)}). "
         f"best.pt sha256 `{str(ds.get('best_sha256'))[:12]}` matches the selection report. These are single-class car AP "
         f"values on tune with the best epoch chosen on tune (optimistic), not comparable with the 3-class COCO generic "
         f"AP above."]
    extra = []
    for v in ("B", "C"):
        dv, dv_f = find(f"detector_tune_{v}.json")
        if dv:
            a = dv["generic_vehicle_ap"]
            extra.append(f"candidate {v}: AP50 {a['AP50']:.3f}, AP50:95 {a['AP50_95']:.3f} (`reports/{dv_f}`)")
    L.append(("Detector evaluator on tune for the fine-tuned candidates: " + "; ".join(extra) + "."
              if extra else "No detector-evaluator AP or box recall was measured for candidates B and C (the selection "
                            "matrix above is their only tune comparison)."))
    f = fig("detector_r4_training.png")
    L += ([f"Figure: `{f}`."] if f else []) + [""]
    return L


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--team-id", default="TeamID")
    ap.add_argument("--usns", default=None, help="comma-separated USNs of all members (required for submission)")
    ap.add_argument("--readme", action="store_true", help="also refresh the README results block")
    ap.add_argument("--out", default=None, help="output path (default eval_P5_<team-id>.md in the repo root)")
    ap.add_argument("--allow-pending", action="store_true",
                    help="write the report although the current bundle has no test report yet (earlier iterations exist)")
    args = ap.parse_args()

    manifest, rel_cfg = read("artifacts/release_manifest.json"), read("artifacts/release_config.json") or {}
    bundle = manifest["bundle_id"]
    tag = rel_cfg.get("backbone_tag", "imagenet_frozen")
    freeze, cal_final = current_freeze(rel_cfg, read("artifacts/production_freeze.json"),
                                       read("artifacts/calibration_final.json"))
    sv = served_heads(rel_cfg)
    sel = read("reports/select_r4_tune.json")
    sel_cur = bool(sel and sel.get("backbone_tag") == tag)
    rule = read("reports/r4_release_rule.json")
    dv = det_variant(freeze, sel, sel_cur)
    det_label = DET[dv]
    test, test_f = find(f"e2e_test_{bundle}.json")
    rob, rob_f = find(f"robustness_stress_test_{bundle}.json")
    ana, ana_f = find(f"analysis_test_{bundle}.json")
    tune, tune_f = (None, None)
    if freeze and freeze.get("bundle_id_at_freeze"):
        tune, tune_f = find(f"e2e_tune_{freeze['bundle_id_at_freeze']}.json")   # the tune run the freeze was made from
    if not tune:
        tune, tune_f = find(f"e2e_tune_{bundle}.json")
    if not tune and not freeze:
        tune, tune_f = find(f"e2e_tune_*_{tag}_*.json") if tag != "imagenet_frozen" else find("e2e_tune_dev_*097c99803f.json")
    heads, heads_f = find(f"heads_tune_{tag}.json")
    cls, cls_f = find("classical_tune.json")
    det, det_f = find("detector_tune.json")
    opt, opt_f = find(f"optimization_{tag}.json")
    opth, opth_f = find(f"optimization_head_hybrid_{tag}.json")
    train_sums = member_summaries(rel_cfg)
    train_sum, train_f, train_cfg = train_sums[0] if len(train_sums) == 1 else (None, None, {})
    final = test is not None
    ext = bool(sel_cur or len(train_sums) > 1)       # r4-style report sections; r1-r3/r3-int8 output is unchanged
    pend = PENDING_R4 if ext else PENDING
    par, par_f = find(f"onnx_parity_r4_{tag}.json")
    lat, lat_f = find(f"latency_r4_{bundle}.json")
    if not lat and freeze:
        lat, lat_f = find(f"latency_r4_{freeze['bundle_id_at_freeze']}.json")
    refs, refs_f = find(f"references_tune_{tag}.json")
    cchk = read("reports/container_check.json")
    neg, neg_f = find(f"negatives_test_{bundle}.json")
    enc_rt = (freeze or {}).get("encoder_runtime") or rel_cfg.get("encoder_runtime", "torch")
    hr_cur = (freeze or {}).get("hybrid_head_runtime", "sklearn") if freeze else rel_cfg.get("hybrid_head_runtime", "sklearn")
    cal_now = read(rel_cfg["calibration"]) if rel_cfg.get("calibration") else None
    rj_cur = (freeze or {}).get("reject") or (cal_now or {}).get("reject") or {}
    has_fusion = bool(heads) and any("fusion" in (h.get("spec") or {}) for h in heads["heads"].values())

    hist = []
    for f in history_configs():
        rc_old = json.loads(Path(f).read_text(encoding="utf-8"))
        old, old_f = find(f"e2e_test_{rc_old['bundle_id']}.json")
        if old and rc_old["bundle_id"] != bundle:
            hist.append((Path(f).parent.name, rc_old, old, old_f))
    if not final and hist and not args.allow_pending:
        raise SystemExit(f"current bundle {bundle} has no test report (reports/e2e_test_{bundle}.json); pass "
                         f"--allow-pending to write a report with pending final sections")
    cur_name = iteration_name(rel_cfg, hist)
    pv = hist[-1] if hist else None                                   # (name, release_config, e2e_test, file)
    pv_name, pv_bundle = (pv[0], pv[1]["bundle_id"]) if pv else (None, None)
    pv_fz = (read(f"artifacts/history/{pv_name}/production_freeze.json") or {}) if pv else {}
    prev_tune, prev_tune_f = (find(f"e2e_tune_{pv_fz['bundle_id_at_freeze']}.json") if pv_fz.get("bundle_id_at_freeze")
                              else (None, None))

    L = [args.usns if args.usns else "USNS_PENDING_TEAM_TO_PROVIDE (first line must list all member USNs, comma-separated)", ""]
    L += [f"# SEMEVIA comparative evaluation (PS5, {args.team_id})", ""]
    if ext:
        rr = ("max probability + nearest-reference similarity" if active_sim(rj_cur) is not None
              else "max probability only, the open-set search on tune chose no similarity threshold" if sim_searched_none(rj_cur)
              else "max probability only")
        status = [f"Bundle `{bundle}` (iteration {cur_name}): {det_label} detector + {rel_cfg.get('backbone_status', 'unknown backbone')}; "
                  f"encoder runtime `{enc_rt}`, hybrid head runtime `{hr_cur}`, served heads deep `{sv['deep']}` / hybrid "
                  f"`{sv['hybrid']}`; reject rule: {rr} ("
                  + ("`artifacts/production_freeze.json`" if freeze else f"current calibration `{rel_cfg.get('calibration')}`, "
                                                                         f"not frozen yet") + "); "
                  f"calibration kind `{rel_cfg.get('calibration_kind', 'unknown')}`."]
    else:
        status = [f"Bundle `{bundle}`: YOLO11n detector + {rel_cfg.get('backbone_status', 'unknown backbone')}; "
                  f"calibration kind `{rel_cfg.get('calibration_kind', 'unknown')}`."]
    if freeze:
        status.append(f"The production pipeline was frozen"
                      + ("" if ext else " in project phase P5")
                      + f" (`artifacts/production_freeze.json`: mode "
                      f"`{freeze.get('production_mode')}`, model fingerprint `{freeze.get('model_fingerprint', '')[:16]}`, "
                      f"bundle `{freeze.get('bundle_id_at_freeze')}`) before this bundle's test run; "
                      + ("the final calibration was then added, which changes the bundle id but not the model fingerprint."
                         if (cal_final or not ext) else
                         "the final calibration has not been added yet (`artifacts/calibration_final.json` is missing or "
                         "belongs to another freeze)."))
    elif ext:
        status.append("This bundle is not frozen yet (no `artifacts/production_freeze.json` for its backbone).")
    if final:
        earlier_e2e = [Path(f).name for f in glob.glob(str(ROOT / "reports/e2e_test_*.json")) if bundle not in f]
        earlier_orc = [Path(f).name for f in glob.glob(str(ROOT / "reports/oracle_test_*.json")) if bundle not in f]
        orc_now, orc_now_f = find(f"oracle_test_{bundle}.json")
        n_stress = len({Path(f).name.split("stress_test_")[1] for f in glob.glob(str(ROOT / "reports/robustness_stress_test_*.json"))})
        n_neg = len(glob.glob(str(ROOT / "reports/negatives_test_*.json")))
        status.append(f"Final values below come from the official Stanford Cars test split ({test['population']['count']:,} images), "
                      f"evaluated once end to end for this bundle after its freeze. The same split was used earlier: "
                      f"{len(earlier_e2e)} end-to-end run(s) of superseded iterations"
                      + ((f" and {len(earlier_orc)} ground-truth-crop run(s) of superseded bundles" if ext
                          else f" and {len(earlier_orc)} ground-truth-crop run(s) of a superseded frozen bundle") if earlier_orc else "")
                      + " (files `reports/e2e_test_*.json`, `reports/oracle_test_*.json`; see Model iterations)."
                      + (f" This run is end-to-end test use number {len(earlier_e2e) + 1}, pre-registered in NEXT.md "
                         f"\"{R4_RECORD}\"." if sel_cur else "")
                      + (" " + oracle_test_use_text(orc_now, orc_now_f, len(earlier_orc)) if orc_now else "")
                      + (f" The {rob['count']}-image test stress subset" if rob else " The test stress subset")
                      + f" has been run for {n_stress} bundle(s) and the "
                      + (f"{neg['count']} " if neg else "") + f"held-out negatives "
                        f"for {n_neg} (`reports/robustness_stress_test_*.json`, `reports/negatives_test_*.json`). A few "
                        f"test images are also posted by smoke checks (`scripts/check_container.py`, two pytest tests) and "
                        f"re-scored for the failure cases (`scripts/analyze_results.py`); none of these informs a decision.")
    else:
        status.append("Final values read *pending* until the official test run."
                      + (" r4 reaches the test split only if its pre-registered release rule passes (see Model iterations)."
                         if sel_cur else ""))
    status.append("Tune-split numbers are selection-set diagnostics and are optimistic."
                  + (f" For this iteration the tune split also chose the members' epochs, the detector candidate, the "
                     f"fusion family and classical weight, and the open-set threshold pair, so its tune numbers are more "
                     f"optimistic than earlier ones (`reports/select_r4_tune.json`: {sel.get('note', '').rstrip('.')})."
                     if sel_cur else ""))
    L += ["Status: " + " ".join(status), ""]
    size = None
    if train_sum:
        info = member_info(train_sum, train_cfg)
        size = info["size"]
        L += [f"Fine-tuning: run `{train_sum['run_name']}` ({ARCH.get(train_cfg.get('backbone'), 'EfficientNet-B0')}, "
              f"{weights_label(train_cfg.get('weights', 'IMAGENET1K_V1'))}, {size} px input; stages "
              f"{', '.join(info['stages'])}), {train_sum['finetune_epochs_completed']} completed fine-tuning epochs ({info['stop']}); the released "
              f"checkpoint is the best one, from fine-tuning epoch {info['best_ep']} (this is the epoch count in the bundle's backbone "
              f"label); the final pretrained blocks {', '.join(info['unfrozen'])} are verified changed; best tune top-1 "
              f"{pct(train_sum['best_tune_top1_finetuned'])}; "
              f"fine-tuning requirement met: {train_sum['fine_tuning_requirement_met']} (`reports/training/{train_f}`).", ""]
    elif len(train_sums) > 1:
        L += member_table(train_sums, heads)
        f = fig("training_tune_top1.png")
        if f:
            L[-1:] = [f"Figure: `{f}`.", ""]
    if final:
        L += [f"Test protocol: end-to-end on every test image ({test['population']['count']} images, manifest "
              f"`{test['population']['manifest_sha256'][:12]}`); a prediction counts only if the runtime-selected box has "
              f"IoU >= 0.5 with the annotation and the class is right (misses count as failures). Classical mode uses the "
              f"contour-proposal box; deep and hybrid use the {det_label if ext else 'YOLO11n'} primary target. "
              f"Source `reports/{test_f}`.", ""]
    audit = read("reports/data_audit.json")
    if audit:
        tc, sc, parts, md = audit["train_coverage"], audit["test_coverage"], audit["partitions"], audit["metadata"]
        L += [f"Dataset: Stanford Cars, {tc['annotated'] + sc['annotated']:,} images in {md['num_classes']} categories "
              f"({md['num_makes']} makes, model years {md['years'][0]}-{md['years'][-1]}); official split {tc['annotated']:,} train / "
              f"{sc['annotated']:,} test. Every image's bounding box and make/model/year label are used. The official train split "
              f"is divided by a fixed seed into train {parts['train']['count']:,} / tune {parts['tune']['count']:,} / calibration "
              f"{parts['calibration']['count']:,}; the test split is only used for the runs listed here "
              f"(`reports/data_audit.json`).", ""]
    import yaml as _yy

    fc = _yy.safe_load((ROOT / "configs/features.yaml").read_text(encoding="utf-8"))
    up = _yy.safe_load((ROOT / "configs/runtime.yaml").read_text(encoding="utf-8"))["upload"]
    hc = _yy.safe_load((ROOT / "configs/heads.yaml").read_text(encoding="utf-8"))
    pca = next((v["pca_components"] for v in hc.values() if isinstance(v, dict) and v.get("pca_components")), None)
    sizes_m = member_sizes(heads)
    if len(sizes_m) > 1:
        deep_pre = (f"square resize to each encoder's training input size ({' / '.join(map(str, sizes_m))} px for "
                    f"{', '.join(ARCH.get(m, m) for m in rel_cfg.get('members', []))})")
    else:
        deep_pre = f"square resize to the training input size" + (f" ({size} px)" if size else "")
    L += [f"Preprocessing: uploads are checked (at most {up['max_bytes'] // 1048576} MB and {up['max_pixels'] / 1e6:.0f} MP, "
          f"formats {', '.join(up['allowed_formats'])}), EXIF-rotated, flattened to RGB and capped at a {up['max_long_edge']} px long "
          f"edge. The detected box is expanded by {int(fc['crops']['margin'] * 100)}% and cropped. Classical branch: grayscale, "
          f"Gaussian blur (kernel {fc['smoothing']['gaussian_ksize']}), Canny ({fc['canny']['low']}/{fc['canny']['high']}), "
          f"morphological close, external contours, all on a {fc['geometry_long_edge']} px aspect-preserving resize; HOG and "
          f"uniform LBP on a {fc['roi_size']}x{fc['roi_size']} grayscale ROI; HSV histograms normalised per channel "
          f"({fc['lengths']['total']} features, version `{fc['feature_version']}`, standardised before the heads). Deep branch: "
          f"{deep_pre} and ImageNet mean/std normalisation.", ""]
    hspec = (((heads or {}).get("heads") or {}).get(sv["hybrid"]) or {}).get("spec") or {}
    if "classical_weight" in hspec:
        wsel = ""
        if sel_cur:
            row = sel["end_to_end_top1"][sel["rule"]["detector"]]
            pool = {k: v for k, v in row.items() if k.startswith("hybrid_pool_w")}
            best_n = pool[sv["hybrid"]]["numerator"] if sv["hybrid"] in pool else None
            ties = [k for k, v in pool.items() if v["numerator"] == best_n and k != sv["hybrid"]]
            wsel = (f"chosen by the pre-registered rule on tune end-to-end top-1, detector {sel['rule']['detector']}, "
                    f"`reports/select_r4_tune.json`: "
                    + ", ".join(f"`{k}` {frac(v)}" for k, v in pool.items())
                    + (f"; `{sv['hybrid']}` tied with {', '.join(f'`{k}`' for k in ties)} and the tie went to the first "
                       f"listed head" if ties else ""))
        else:
            wsel = f"chosen on tune, `reports/{heads_f}`"
        same_txt = ""
        if heads_identical(heads, sv):
            sha = heads["artifacts"][sv["hybrid"]]["sha256"][:12]
            if hr_cur == "sklearn":
                same_txt = (f"; the weight is 0, so the served hybrid head is the same file as the served deep head (sha256 "
                            f"`{sha}`), deep and hybrid results are identical by construction, and the classical branch "
                            f"only drives classical mode and the views")
            else:
                t5 = ""
                if final:
                    td, th = test["modes"]["deep"]["end_to_end_top5"], test["modes"]["hybrid"]["end_to_end_top5"]
                    t5 = (f" (test end-to-end top-5 deep {td['numerator']}/{td['denominator']} vs hybrid "
                          f"{th['numerator']}/{th['denominator']}, `reports/{test_f}`)")
                same_txt = (f"; the weight is 0, so the served hybrid head comes from the same joblib as the served deep "
                            f"head (sha256 `{sha}`), but only the hybrid head is served as its derived `{hr_cur}` graph "
                            f"(hybrid head runtime, section 4) while deep uses the joblib, so deep and hybrid results are "
                            f"identical apart from INT8 rounding{t5}, and the classical branch only drives classical mode "
                            f"and the views")
        L += [f"Role of the classical branch: it gives the interpretable views and measurements shown in the app and a fully "
              f"classical mode (contour box plus handcrafted features); the served hybrid head `{sv['hybrid']}` adds the "
              f"classical head's logits to the pooled member logits with weight {hspec['classical_weight']} ({wsel})"
              + same_txt
              + ". Fusion-(i) heads that concatenate PCA handcrafted features with the fine-tuned encoders' embeddings are "
                "reported as candidates (sections 1 and 7); their stress-condition effect is not measured.", ""]
    else:
        L += [f"Role of the classical branch: it gives the interpretable views and measurements shown in the app, a fully "
              f"classical mode (contour box plus handcrafted features), and {pca or 'a reduced set of'} PCA components of the "
              f"handcrafted features that the hybrid head concatenates with the CNN embedding. On clean test images it adds "
              f"no accuracy over the fine-tuned CNN (deep vs hybrid in section 1, ablations in section 7); its effect under "
              f"stress conditions is in section 5.", ""]

    if hist:
        head_label = {"sklearn": "sklearn FP32", "onnx_int8": "ONNX INT8 (row-wise)"}
        rule_txt = lambda rj: ("prob" + (" + similarity" if active_sim(rj) is not None else ""))  # noqa: E731
        L += ["## Model iterations (each evaluated once on test after its own freeze)", ""]
        if ext:
            L += ["| Iteration | Backbone | Detector | Encoder runtime | Hybrid head | Reject rule | Production mode | "
                  "Tune E2E production top-1 | Hybrid E2E top-1 | Deep E2E top-1 | Hybrid E2E top-5 | Source |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        else:
            L += ["| Iteration | Backbone | Hybrid head | Production mode | Hybrid E2E top-1 | Deep E2E top-1 | Hybrid E2E top-5 | Source |",
                  "|---|---|---|---|---|---|---|---|"]
        for name, rc_old, old, old_f in hist:
            fz_old = read(f"artifacts/history/{name}/production_freeze.json") or {}
            tail = (f"{pct(old['modes']['hybrid']['end_to_end_top1']['value'])} | {pct(old['modes']['deep']['end_to_end_top1']['value'])} | "
                    f"{pct(old['modes']['hybrid']['end_to_end_top5']['value'])} | `reports/{old_f}` |")
            if ext:
                tn_old, _ = (find(f"e2e_tune_{fz_old['bundle_id_at_freeze']}.json") if fz_old.get("bundle_id_at_freeze")
                             else (None, None))
                pm_old = fz_old.get("production_mode", "?")
                tcell = frac(tn_old["modes"][pm_old]["end_to_end_top1"]) if tn_old and pm_old in tn_old["modes"] else "n/a"
                L.append(f"| {name} (superseded) | {bb_label(rc_old)} | {det_variant(fz_old)} | "
                         f"{fz_old.get('encoder_runtime', 'torch')} | {head_label[fz_old.get('hybrid_head_runtime', 'sklearn')]} | "
                         f"{rule_txt(fz_old.get('reject') or {})} | {pm_old} | {tcell} | " + tail)
            else:
                L.append(f"| {name} (superseded) | {bb_label(rc_old)} | "
                         f"{head_label[fz_old.get('hybrid_head_runtime', 'sklearn')]} | {fz_old.get('production_mode', '?')} | " + tail)
        if ext:
            pm_cur = (freeze or {}).get("production_mode") or (sel["rule"]["production_mode"] if sel_cur else "?")
            tcell = frac(tune["modes"][pm_cur]["end_to_end_top1"]) if tune and pm_cur in tune["modes"] else "pending"
            rr_cur = rule_txt(freeze.get("reject") or {}) if freeze else "not frozen yet"
            pm_txt = pm_cur + ("" if freeze else " (tune selection)")
            head_txt = head_label[hr_cur] + (f" `{sv['hybrid']}`" if sv["hybrid"] != "hybrid" else "")
            if final:
                L.append(f"| {cur_name} (current) | {rel_cfg.get('backbone_status')} | {dv} | {enc_rt} | {head_txt} | {rr_cur} | "
                         f"{pm_txt} | {tcell} | {pct(test['modes']['hybrid']['end_to_end_top1']['value'])} | "
                         f"{pct(test['modes']['deep']['end_to_end_top1']['value'])} | "
                         f"{pct(test['modes']['hybrid']['end_to_end_top5']['value'])} | `reports/{test_f}` |")
            else:
                L.append(f"| {cur_name} ({'frozen' if freeze else 'not frozen yet'}, test pending) | "
                         f"{rel_cfg.get('backbone_status')} | {dv} | {enc_rt} | {head_txt} | "
                         f"{rr_cur} | {pm_txt} | {tcell} | pending | pending | pending | - |")
            L += ["", "Detector letters: " + "; ".join(f"{k} = {v}" for k, v in DET.items()) + ". The tune column is the "
                  "standard tune end-to-end run of the bundle each freeze was made from (`reports/e2e_tune_<bundle>.json`), "
                  "so the tune-to-test gap is visible per iteration."]
        elif final:
            L.append(f"| {cur_name} (current) | {rel_cfg.get('backbone_status')} | "
                     f"{head_label[(freeze or {}).get('hybrid_head_runtime', 'sklearn')]} | {(freeze or {}).get('production_mode', '?')} | "
                     f"{pct(test['modes']['hybrid']['end_to_end_top1']['value'])} | {pct(test['modes']['deep']['end_to_end_top1']['value'])} | "
                     f"{pct(test['modes']['hybrid']['end_to_end_top5']['value'])} | `reports/{test_f}` |")
        else:
            L.append(f"| {cur_name} (frozen, test pending) | {rel_cfg.get('backbone_status')} | "
                     f"{head_label[(freeze or {}).get('hybrid_head_runtime', 'sklearn')]} | {(freeze or {}).get('production_mode', '?')} | "
                     f"pending | pending | pending | - |")

        def rule_desc(rj):
            return (f"threshold {rj.get('threshold')}"
                    + (f" + nearest-reference cosine >= {st:.3f}" if (st := active_sim(rj)) is not None else
                       " (open-set search: no similarity threshold chosen)" if sim_searched_none(rj) else "")
                    + f", negatives used {rj.get('negatives_used')}")

        fz_rules = []
        for name, _rc, _o, _f in hist:
            rj_old = (read(f"artifacts/history/{name}/production_freeze.json") or {}).get("reject", {})
            fz_rules.append(f"{name}: {rule_desc(rj_old)}")
        rj_now = (freeze or {}).get("reject", {})
        fz_rules.append(f"current: {rule_desc(rj_now)}" if (freeze or not ext) else "current: not frozen yet")
        names = [h[0] for h in hist]
        r4_bullet = []
        if sel_cur:
            sr = sel["rule"]
            r4_bullet = [f"* r4: three separately fine-tuned members ("
                         + ", ".join(ARCH.get(m, m) for m in rel_cfg.get("members", []))
                         + f"; backbone tag `{tag}`) in one bundle. Its decision record (\"{R4_RECORD}\" in `NEXT.md`) was "
                         f"written before any r4 result existed and fixed the detector, fusion and open-set selection rules "
                         f"and the release rule below. Tune selection (`reports/select_r4_tune.json`): detector "
                         f"{sr['detector']} ({DET.get(sr['detector'], '?')}), fusion family ({sr['family']}), production "
                         f"head `{sr['production_head']}` (mode `{sr['production_mode']}`). Selection matrix: section 3; "
                         f"open-set rule: section 6; ONNX encoder and INT8 head: section 4."]
        L += ["", f"How the iterations came about, in order (each later iteration was designed after the previous one's "
              f"test result was known, so each carries a decision record in `NEXT.md` written before its own test run):", "",
              "* r2: full-network instead of last-stage fine-tuning (`configs/train_v2.yaml` says why). Its decision record "
              "(\"Iteration r2 decision record\") fixed, before its test run, that it replaces r1 whatever its test result, "
              "that hybrid stays the production mode, and that its freeze uses the tune negative suite.",
              "* r3: r2's recipe at 320 px input instead of 224 (`configs/train_v3.yaml`). Its decision record (\"Iteration "
              "r3 decision record\") was written before r3 was trained and released r3 only if its tune end-to-end hybrid "
              "top-1 beat r2's by at least one point; otherwise r3 would never have touched the test split. The outcome was "
              "recorded before the test run (`reports/e2e_tune_<r3 bundle at freeze>.json`).",
              *(["* r3-int8: r3 with one change, the hybrid head's final linear layer served as a row-wise ONNX INT8 graph "
                 "derived from the released joblib (PS5 item 4.6). Its decision record (\"Iteration r3-int8 decision "
                 "record\") was committed before any per-image, end-to-end, calibration or test INT8 number existed and "
                 "releases it whatever its test result once five pipeline checks pass; temperature, reject threshold "
                 "and conformal q were re-derived from INT8 logits on tune and calibration data only."]
                if "r3-int8" in names + [cur_name] else []),
              *r4_bullet,
              "* The reject rule changed across iterations (from the freeze files: " + "; ".join(fz_rules) + ")."]
        if sel_cur:
            L += [""] + release_rule_lines(sel, rule, tune, tune_f, freeze, bundle, pv_name, pv_fz, prev_tune, prev_tune_f,
                                           cchk, lat, lat_f, final, stc=read("reports/r4_stage_c_result.json"))
        if final:
            L += ["", f"Heads, calibration and freeze were redone on tune/calibration data for every iteration before its single "
                  f"end-to-end test run. All {len(hist) + 1} test results are reported; all numbers below are for the current "
                  f"iteration.", ""]
        else:
            L += ["", f"Heads, calibration and freeze were redone on tune/calibration data for every iteration before its single "
                  f"end-to-end test run. All {len(hist)} earlier test results are reported; the current iteration's test run "
                  f"is pending, and all numbers below are for the current iteration.", ""]

    if sel and not sel_cur:
        L += negative_result_lines(sel, rule, heads_for=sel.get("backbone_tag"))

    # 1 -----------------------------------------------------------------------------------------
    L += ["## 1. Classification performance (Top-1 and Top-5)", ""]
    if final:
        L += ["Final, official test:", ""] + classification_table(test) + [""]
        orc, orc_f = find(f"oracle_test_{bundle}.json")
        orc_note = "the same frozen model"
        if not orc and rel_cfg.get("hybrid_head_runtime") == "onnx_int8":
            # pre-registered: the oracle study is not re-run for r3-int8; show r3 FP32's, labelled as such
            r3 = read("artifacts/history/r3/release_config.json")
            if r3 and r3.get("backbone_tag") == tag:
                orc, orc_f = find(f"oracle_test_{r3['bundle_id']}.json")
                orc_note = ("the same backbone and heads with the FP32 hybrid head (r3; not re-run for r3-int8, as "
                            "pre-registered; deep and classical are unchanged)")
        if orc:
            use_txt = ""
            if bundle in orc_f:
                n_prev = len([f for f in glob.glob(str(ROOT / "reports/oracle_test_*.json")) if bundle not in f])
                use_txt = " " + oracle_test_use_text(orc, orc_f, n_prev, cite=False)
            L += [f"Standard Stanford Cars protocol on {orc_note} (classify the ground-truth car region, no "
                  f"detector; the usual way published results are reported; `reports/{orc_f}`).{use_txt}", "",
                  "| Mode | Top-1 (ground-truth crop) | Top-5 (ground-truth crop) |", "|---|---|---|"]
            L += [f"| {m} | {frac(orc['modes'][m]['top1'])} | {frac(orc['modes'][m]['top5'])} |" for m in MODES] + [""]
        elif sel_cur:
            L += [oracle_absent_text(bundle), ""]
        tm = test["modes"]
        top = max(tm[m]["end_to_end_top1"]["value"] for m in MODES)
        best_test = " and ".join(m for m in MODES if tm[m]["end_to_end_top1"]["value"] == top)
        prod = freeze.get("production_mode") if freeze else None
        d1 = 100 * (tm["deep"]["end_to_end_top1"]["value"] - tm["hybrid"]["end_to_end_top1"]["value"])
        d5 = 100 * (tm["deep"]["end_to_end_top5"]["value"] - tm["hybrid"]["end_to_end_top5"]["value"])
        cmp = (f"Comparison: on test the highest end-to-end top-1 is **{best_test}** "
               f"({pct(top)}); deep minus hybrid is {d1:+.2f} pt top-1 and "
               f"{d5:+.2f} pt top-5. Classical-only is far behind ({pct(tm['classical']['end_to_end_top1']['value'])} top-1): "
               f"its contour box is often wrong (section 2) and handcrafted features alone separate few of the 196 classes.")
        if prod and tune:
            tn = tune["modes"]
            if sel_cur:
                sr = sel["rule"]
                cmp += (f" The production mode `{prod}` was fixed before this bundle's test run (decision record in `NEXT.md`): "
                        f"on the tune split deep {tn['deep']['end_to_end_top1']['numerator']} vs hybrid "
                        f"{tn['hybrid']['end_to_end_top1']['numerator']} of {tn['hybrid']['end_to_end_top1']['denominator']} "
                        f"images (selection pass: best deep `{sr['best_deep']}` minus best hybrid `{sr['best_hybrid']}` = "
                        f"{100 * sr['deep_minus_hybrid']:+.2f} pt; rule: hybrid unless deep is ahead by >= 0.5 pt; "
                        f"`reports/select_r4_tune.json`). It was not changed after seeing test results.")
            else:
                cmp += (f" The production mode `{prod}` was fixed before this bundle's test run (decision record in `NEXT.md`): "
                        f"on the tune split deep and hybrid were level (end-to-end top-1 {tn['deep']['end_to_end_top1']['numerator']} "
                        f"vs {tn['hybrid']['end_to_end_top1']['numerator']} of {tn['hybrid']['end_to_end_top1']['denominator']} images), "
                        f"and the project rule keeps hybrid unless deep is clearly better on tune. It was not changed after "
                        f"seeing test results.")
        L += [cmp, ""]
        ex, ex_f = find(f"extra_test_{bundle}.json")
        if ex:
            bs = ex["bootstrap"]
            ci = lambda k: f"{pct(bs[k]['value'])} [{pct(bs[k]['ci95'][0])}, {pct(bs[k]['ci95'][1])}]"  # noqa: E731
            dmh = bs["deep_minus_hybrid_top1"]
            if heads_identical(heads, sv) and hr_cur == "sklearn":
                verdict = "the served deep and hybrid heads are the same file, so their results are identical by construction."
            elif heads_identical(heads, sv):
                verdict = (f"the served deep and hybrid heads come from the same file and hybrid is served as its "
                           f"`{hr_cur}` graph, so they are identical apart from INT8 rounding (top-1 agreement "
                           + ((f"{100 * dmh['top1_agreement']:.2f}%"
                               + (f", {round(dmh['top1_agreement'] * dmh['scored_in_both'])}/{dmh['scored_in_both']} images "
                                  f"scored in both" if dmh.get("scored_in_both") else ""))
                              if dmh.get("top1_agreement") is not None
                              else "not recorded in the extra report") + ").")
            else:
                verdict = ("so no significant difference was detected on test (this is not a test of equivalence)."
                           if dmh["includes_zero"] else "so the difference is unlikely to be chance.")
            L += [f"Uncertainty (95% intervals from {bs['resamples']} image-level bootstrap resamples of the saved test "
                  f"predictions; no new inference; `reports/{ex_f}`): end-to-end top-1 classical {ci('classical_top1')}, deep "
                  f"{ci('deep_top1')}, hybrid {ci('hybrid_top1')}. Paired deep minus hybrid top-1: "
                  f"{100 * dmh['value']:+.2f} pt [{100 * dmh['ci95'][0]:+.2f}, {100 * dmh['ci95'][1]:+.2f}] pt, "
                  + verdict + "", ""]
        if ext and pv_bundle:
            pc, pc_f = find(f"compare_test_{pv_bundle}_vs_{bundle}.json")
            if pc and "hybrid" in pc.get("modes", {}):
                h = pc["modes"][(freeze or {}).get("production_mode", "hybrid")]
                L += [f"Paired comparison with the previous iteration {pv_name} on the same {h['n']:,} test images "
                      f"(`reports/{pc_f}`, `scripts/compare_runs.py --kind iteration`: re-scores the two saved test prediction "
                      f"files, no new test use): production-mode end-to-end top-1 {pct(h['a_top1'])} ({pv_name}) vs "
                      f"{pct(h['b_top1'])} ({cur_name}), difference {100 * h['diff']:+.2f} pt (paired bootstrap 95% CI "
                      f"{100 * h['ci'][0]:+.2f} to {100 * h['ci'][1]:+.2f}); images correct under only one: {h['only_a']} "
                      f"{pv_name}-only vs {h['only_b']} {cur_name}-only (exact McNemar p = {h['mcnemar_p']:.3g})"
                      + (f"; modes with identical logits in both runs: {', '.join(pc['unchanged_modes'])}"
                         if pc.get("unchanged_modes") else "") + ".", ""]
            else:
                L += [f"Paired comparison with the previous iteration {pv_name}: no paired comparison computed (no "
                      f"`reports/compare_test_{pv_bundle}_vs_{bundle}.json`; `scripts/compare_runs.py --kind iteration`).", ""]
    else:
        L += [f"Final (official test, end-to-end): {pend}", ""]
    if tune:
        L += [f"Development, tune split ({tune['population']['count']} images, same protocol; `reports/{tune_f}`):", ""]
        L += classification_table(tune) + [""]
    elif ext:
        L += [f"Development, tune split: pending (no standard tune end-to-end report `reports/e2e_tune_{bundle}.json` yet).", ""]
    if heads and cls:
        hd = heads["heads"]
        if sv["deep"] in hd and sv["hybrid"] in hd:
            nm = lambda m: m if sv[m] == m else f"{m} (`{sv[m]}`)"  # noqa: E731
            L += [f"Oracle-crop diagnostic (annotation crops, tune, used for head selection): classical "
                  f"{pct(cls['selected']['tune_top1'])} / {pct(cls['selected']['tune_top5'])}; {nm('deep')} "
                  f"{pct(hd[sv['deep']]['selected']['tune_top1'])} / {pct(hd[sv['deep']]['selected']['tune_top5'])}; {nm('hybrid')} "
                  f"{pct(hd[sv['hybrid']]['selected']['tune_top1'])} / {pct(hd[sv['hybrid']]['selected']['tune_top5'])} "
                  f"(top-1 / top-5; `reports/{heads_f}`, `reports/{cls_f}`).", ""]
    if has_fusion:
        L += fusion_lines(heads, heads_f, sv, sel if sel_cur else None, pv)

    # 2 -----------------------------------------------------------------------------------------
    L += ["## 2. Object localization (IoU)", ""]
    dl = det_label if ext else None
    if final:
        L += ["Final, official test (one-to-one: the runtime-selected box vs the single annotated car):", ""]
        L += localization_table(test, dl) + [""]
    else:
        L += [f"Final: {pend}", ""]
    if tune:
        L += [f"Development, tune (`reports/{tune_f}`):", ""] + localization_table(tune, dl) + [""]

    # 3 -----------------------------------------------------------------------------------------
    L += ["## 3. Object detection (mAP)", ""]
    if final:
        L += ["Final, official test: 196-category COCO AP (pycocotools bbox), at most one classified prediction per image, "
              "score = localisation score x top-1 probability:", ""] + ap_table(test) + [""]
    else:
        L += [f"Final: {pend}", ""]
    if det:
        a = det["generic_vehicle_ap"]
        if ext:
            L += [f"Generic vehicle AP of candidate A (stock COCO YOLO11n, all car/bus/truck detections as one category"
                  + (", the released detector" if dv == "A" else ", not the released detector")
                  + f"), tune only (the detector evaluator does not run on test): AP50 {a['AP50']:.3f}, AP50:95 "
                  f"{a['AP50_95']:.3f} (`reports/{det_f}`). Unannotated background cars count as false positives.", ""]
        else:
            L += [f"Generic vehicle AP (all YOLO11n car/bus/truck detections as one category), tune only (the detector "
                  f"evaluator does not run on test): AP50 {a['AP50']:.3f}, AP50:95 {a['AP50_95']:.3f} (`reports/{det_f}`). "
                  f"Unannotated background cars count as false positives.", ""]
    if sel_cur:
        L += ["### Detector candidates (r4, tune only)", ""] + selection_lines(sel, heads) + detector_run_lines(sel)

    # 4 -----------------------------------------------------------------------------------------
    L += ["## 4. Model efficiency (model size and inference time)", ""]
    sizes = {a["name"]: a["bytes"] for a in manifest["assets"] if "bytes" in a}
    if sizes:
        L += [f"Release bundle files (`artifacts/release_manifest.json`, bundle `{bundle}`):", "",
              "| File | Size |", "|---|---|"] + [f"| {n} | {mb(b)} |" for n, b in sizes.items()]
        L += [f"| **total (sum of manifest entries)** | **{mb(sum(sizes.values()))}** |"]
        by_sha, dup = {}, []
        for a in manifest["assets"]:
            if "bytes" not in a:
                continue
            if a.get("sha256") and a["sha256"] in by_sha:
                dup.append((by_sha[a["sha256"]]["name"], a["name"], a["sha256"][:12]))
            else:
                by_sha[a.get("sha256") or a["name"]] = a
        if dup:
            L += [f"| **total, distinct files (by sha256)** | **{mb(sum(a['bytes'] for a in by_sha.values()))}** |", "",
                  "Duplicates in the manifest: " + "; ".join(f"`{x}` and `{y}` are the same file (sha256 `{h}`)"
                                                             for x, y, h in dup) + "."]
        onnx_enc = next((a for a in manifest["assets"] if a["name"].startswith("encoder_") and a["name"].endswith(".onnx")), None)
        if onnx_enc and enc_rt == "onnx_fp32":
            L += ["",
                  f"Both encoder files are listed: classification runs on `{onnx_enc['name']}` (encoder runtime "
                  f"`{enc_rt}`), which is exported from the PyTorch checkpoint `{next((a['name'] for a in manifest['assets'] if a['name'].endswith('.pth')), '?')}` "
                  f"(manifest `source` of the ONNX file)."]
        L += [""]
    if final and "latency_ms" in test:
        lt = test["latency_ms"]
        L += [f"Offline test-run timing ({lt['hardware']}; {lt['note']}): detector p50 {lt['detector_p50']:.1f} ms, "
              f"p95 {lt['detector_p95']:.1f} ms per image; features + heads {lt['features_and_heads_per_crop_mean_batched']:.1f} "
              f"ms per crop (mean, batched).", ""]
    if opt:
        s, lt = opt["size_bytes"], opt["latency_single_crop_encoder_only"]
        pop = opt.get("population", {})
        L += [f"Optimization of the fine-tuned encoder (`reports/{opt_f}`). Latency: encoder forward only, batch 1, warm, "
              f"{lt['hardware']}. Accuracy: hybrid head on {pop.get('count')} {pop.get('partition')} "
              f"{pop.get('crops')} (oracle) crops, so not end-to-end:", "",
              "| Runtime | Size | p50 | p95 | Hybrid top-1 (tune, annotation crops) |", "|---|---|---|---|---|"]
        for n, key in (("PyTorch FP32 (released)", "torch_fp32"), ("ONNX FP32", "onnx_fp32"),
                       ("ONNX INT8 static (MinMax)", "onnx_int8"), ("ONNX INT8 static (percentile)", "onnx_int8_percentile"),
                       ("ONNX INT8 dynamic", "onnx_int8_dynamic")):
            size = s.get("torch_state_dict_pth" if key == "torch_fp32" else key)
            if key in lt and key in opt["accuracy"] and size:
                L.append(f"| {n} | {mb(size)} | {lt[key]['p50_ms']:.1f} ms | {lt[key]['p95_ms']:.1f} ms | "
                         f"{pct(opt['accuracy'][key]['hybrid']['tune_top1'])} |")
        if enc_rt == "torch":
            L += ["", f"Selection policy: {opt['selection_policy']}. Encoder INT8 variants passing it: "
                  f"{', '.join(k for k, v in opt['int8_passes_policy'].items() if v) or 'none'}. ONNX FP32 keeps the same "
                  f"tune accuracy at lower encoder latency but is measured, not deployed: inside a whole request the encoder is "
                  f"only part of the time (detector, features and Passport also run; see `docs/checkpoints/P5_dev.md`), and "
                  f"switching runtime would change the frozen model fingerprint, so it would need a new freeze.", ""]
        else:
            L += ["", f"Selection policy: {opt['selection_policy']}. Encoder INT8 variants passing it: "
                  f"{', '.join(k for k, v in opt['int8_passes_policy'].items() if v) or 'none'}. The ONNX FP32 encoder is "
                  f"deployed (accepted below); the INT8 encoder variants are measured only.", ""]
    if par:
        L += [f"ONNX FP32 encoder acceptance (`reports/{par_f}`, {par['population']['count']} tune "
              f"{par['population'].get('crops', 'annotation')} crops, {par.get('threads')} threads): max |embedding diff| vs "
              f"PyTorch {par['max_abs_embedding_diff']:.2e} (rule: {par['rule']}); "
              + "; ".join(f"`{h}` argmax equal on {v['same_argmax']}/{v['of']}, max logit diff {v['max_abs_logit_diff']:.2e}"
                          for h, v in par["heads"].items())
              + f"; served heads checked: {par['checked_heads_are_served']}; passed: {par['passed']}; deployed encoder "
              f"runtime `{enc_rt}`."
              + (" The reference index was built from the cached PyTorch train embeddings (`scripts/build_references.py`) "
                 "and is used unchanged under ONNX; the parity bound above covers the difference."
                 if enc_rt == "onnx_fp32" else ""), ""]
    elif enc_rt == "onnx_fp32" and ext:
        raise SystemExit(f"encoder runtime onnx_fp32 needs its acceptance report reports/onnx_parity_r4_{tag}.json")
    if opth:
        deployed = hr_cur == "onnx_int8" if not freeze else (freeze or {}).get("hybrid_head_runtime") == "onnx_int8"
        lh = opth["latency_single_row_head_only"]
        L += [f"INT8 linear head (`reports/{opth_f}`, {opth.get('inference', 'batch')} scoring of {opth['population']['count']} "
              f"tune annotation crops): the hybrid head's final linear layer as an ONNX graph, "
              f"{opth['size_bytes']['onnx_fp32'] / 1e6:.2f} MB (FP32) -> {opth['size_bytes']['onnx_int8'] / 1e6:.2f} MB (INT8), "
              f"tune top-1 {pct(opth['accuracy']['sklearn_fp32']['tune_top1'])} (sklearn FP32) -> "
              f"{pct(opth['accuracy']['onnx_int8']['tune_top1'])} (INT8), top-1 agreement with FP32 "
              f"{pct(opth['int8_vs_fp32']['top1_agreement'])}, max centred logit difference "
              f"{opth['int8_vs_fp32']['max_abs_centered_logit_diff']:.3f}; head-only latency p50 "
              f"{lh['onnx_fp32']['p50_ms'] * 1000:.0f} us (ONNX FP32) vs {lh['onnx_int8']['p50_ms'] * 1000:.0f} us (INT8)"
              + (f" ({lh['hardware']}, {lh['onnx_int8'].get('runs', '?')} runs)"
                 if lh.get("hardware") else "")
              + f" (passes the policy: {opth.get('int8_passes_policy')}). "
              + (opth.get("note", "").replace("measured on the hardware above", "head-only latency measured on the "
                                                                                  "hardware named with it")
                 if lh.get("hardware") else opth.get("note", ""))
              + ((" **Deployed:** the released bundle serves this INT8 graph for the hybrid (production) head; it is derived "
                  "from the published joblib at build time and pinned by sha256 "
                  f"(`{opth.get('int8_sha256', '')[:12]}`); calibration, reject threshold and the test results above are for "
                  "the INT8 head." if not ext else
                  " **Deployed:** the release serves this INT8 graph for the hybrid (production) head, derived from the "
                  f"bundle's head joblib and pinned by sha256 (`{opth.get('int8_sha256', '')[:12]}`); "
                  + ("calibration, reject threshold and the test results above are for the INT8 head." if final else
                     "the freeze, calibration and test run use the runtime that ships (NEXT.md decision record)."))
                 if deployed else ""), ""]
        cmp_, cmp_f = find(f"int8_vs_fp32_test_{bundle}.json")
        if cmp_ and (cmp_.get("b") or {}).get("bundle", bundle) != bundle:
            cmp_ = None
        if deployed and cmp_:
            h, ctl = cmp_["modes"]["hybrid"], cmp_["modes"]["deep"]
            src_txt = ("the r3 FP32 and r3-int8 test prediction files" if not ext else
                       f"two saved test prediction files, `{(cmp_.get('a') or {}).get('predictions_file')}` and "
                       f"`{(cmp_.get('b') or {}).get('predictions_file')}`")
            L += [f"INT8 vs FP32 hybrid head on the same {h['n']:,} test images ({src_txt}; "
                  f"no extra test run; `reports/{cmp_f}`): end-to-end top-1 {pct(h['a_top1'])} (FP32) vs {pct(h['b_top1'])} "
                  f"(INT8), difference {100 * h['diff']:+.2f} pt (paired bootstrap 95% CI {100 * h['ci'][0]:+.2f} to "
                  f"{100 * h['ci'][1]:+.2f}); top-1 answers agree on {pct(h['top1_agreement'])} of images; images correct "
                  f"under only one head: {h['only_a']} FP32-only vs {h['only_b']} INT8-only (exact McNemar p = {h['mcnemar_p']:.3g}). "
                  f"Control: the unchanged deep head agrees on {pct(ctl['top1_agreement'])} (max logit difference "
                  f"{ctl['max_abs_logit_diff']:.2g}), the run-to-run floor.", ""]
        elif ext and hr_cur != "sklearn":
            L += ["No FP32-head test comparison exists for this iteration (one test run, with the shipped INT8 head).", ""]
    elif ext:
        L += ["Hybrid head served as sklearn FP32; no INT8 study for this head"
              + (f" (`reports/optimization_head_hybrid_{tag}.json` missing)." if hr_cur == "sklearn"
                 else f", although the release says `{hr_cur}` (`reports/optimization_head_hybrid_{tag}.json` missing)."), ""]
    if ext and rule and rule.get("tag") == tag:
        st = next((x for x in rule.get("steps", []) if x.get("step") == "int8_parity_tune16"), None)
        if st:
            L += [f"INT8 parity on `tune[0:16]` (`tests/test_head_int8.py::test_int8_head_parity_on_real_tune_crops`, "
                  f"recorded in `reports/r4_release_rule.json`): passed {st.get('passed')}, JUnit "
                  + (", ".join(f"{k} {v}" for k, v in st["junit"].items()) if isinstance(st.get("junit"), dict) else "n/a")
                  + f"; INT8 head "
                  f"accepted: {rule.get('int8_head_accepted')}.", ""]
    if freeze:
        hr = freeze.get("hybrid_head_runtime", "sklearn")
        if freeze.get("encoder_runtime") == "onnx_fp32":
            tail = (f"hybrid head `{hr}`" + (" (deployed optimisation)" if hr != "sklearn" else "")
                    + "; ONNX FP32 encoder deployed (acceptance above)"
                    + (", INT8 encoder variants measured only." if opt else "."))
        else:
            tail = (f"hybrid head `{hr}`" + (" (deployed optimisation); the ONNX FP32 and INT8 encoder variants above are measured, "
                                             "not deployed." if hr != "sklearn" else
                                             " (the optimized variants above are measured, not deployed)."))
        L += [f"Released and frozen runtime: encoder `{freeze.get('encoder_runtime')}`, precision `{freeze.get('precision')}`, "
              + tail, ""]
    elif ext:
        L += [f"Release runtime (not frozen yet; `artifacts/release_config.json`): encoder `{enc_rt}`, precision "
              f"`{rel_cfg.get('precision')}`, hybrid head `{hr_cur}`.", ""]
    acc = read("reports/release_acceptance.json")
    acc_ok = bool(acc and acc.get("passed") and (acc.get("readyz") or {}).get("bundle_id") == bundle)
    if acc_ok:
        fu, cc = acc["fresh_uploads"], acc["concurrent"]
        L += [f"Deployed end-to-end latency through the public URL (`reports/release_acceptance.json`, {acc['created_at'][:10]}; "
              f"{acc['host_note']}): {fu['count']} fresh uploads, client wall time including the network, p50 "
              f"{fu['p50_ms']:.0f} ms, p95 {fu['p95_ms']:.0f} ms, max {fu['max_ms']:.0f} ms; {cc['clients']} simultaneous "
              f"clients all answered in {cc['wall_ms']:.0f} ms; "
              f"{sum(1 for v in acc['bad_inputs'].values() if v.get('error_code'))} invalid files rejected with typed errors "
              f"and {sum(1 for v in acc['bad_inputs'].values() if not v.get('error_code'))} no-car image answered "
              f"`{next((v['status'] for v in acc['bad_inputs'].values() if not v.get('error_code')), '')}`.", ""]
    elif acc and acc.get("passed"):
        L += [f"The public URL ({acc.get('url')}) still serves bundle `{(acc.get('readyz') or {}).get('bundle_id')}` (a "
              f"superseded iteration); its acceptance timings (`reports/release_acceptance.json`) are not this bundle's.", ""]
    else:
        L += ["Deployed end-to-end latency (p50/p95 over fresh uploads on the public host): pending (no passing "
              "`reports/release_acceptance.json`).", ""]
    if lat:
        rz = lat.get("readyz") or {}
        L += [f"Release rule (3), local container (`reports/{lat_f}`, bundle `{lat['bundle_id']}`, {lat['population']['count']} "
              f"tune photos, encoder `{rz.get('encoder_runtime')}`, head runtime "
              + (", ".join(f"{k} `{v}`" for k, v in rz["head_runtime"].items()) if isinstance(rz.get("head_runtime"), dict)
                 else f"`{rz.get('head_runtime')}`") + f"): server p50 "
              f"{lat['server_ms']['p50']:.0f} ms, p95 {lat['server_ms']['p95']:.0f} ms, max {lat['server_ms']['max']:.0f} ms; "
              f"client p50 {lat['client_ms']['p50']:.0f} ms, p95 {lat['client_ms']['p95']:.0f} ms; rule '{lat['rule']}': "
              f"passed {lat['passed']}.", ""]
    elif sel_cur and final:
        raise SystemExit(f"the r4 release needs reports/latency_r4_<bundle>.json (scripts/latency_r4.py) for bundle {bundle}"
                         + (f" or {freeze['bundle_id_at_freeze']}" if freeze else ""))
    elif sel_cur:
        L += [f"Release rule (3), local container latency: pending (no `reports/latency_r4_{bundle}.json`; "
              f"`scripts/latency_r4.py`).", ""]

    # 5 -----------------------------------------------------------------------------------------
    L += ["## 5. Robustness under varying conditions", ""]
    if rob:
        evcfg = _yy.safe_load((ROOT / "configs/evaluation.yaml").read_text(encoding="utf-8"))
        per_class = (evcfg.get("stress_subset") or {}).get("per_class", "?")
        prob, prob_f = find(f"robustness_stress_test_{pv_bundle}.json") if (ext and pv_bundle) else (None, None)
        pmap = {(r["condition"], r["mode"]): r for r in (prob or {}).get("rows", [])}
        L += [f"Final: {rob['count']}-image predeclared test stress subset (seeded, stratified, up to {per_class} images per class), "
              f"conditions applied to stored pixels before detection (`reports/{rob_f}`). Caveat from the report: "
              f"{rob.get('note', '')}", ""]
        aug = rob.get("training_augmentations")
        if ext and aug:
            L += ["Training augmentations of the released members (from the report): " + "; ".join(
                f"`{k}`: " + ", ".join(f"{kk} {vv}" for kk, vv in v.items()) for k, v in aug.items()) + ".", ""]
        if prob:
            L += [f"Previous iteration ({pv_name}) on the same subset: `reports/{prob_f}`.", "",
                  f"| Condition | Mode | E2E top-1 | Change vs clean | Box recall@0.5 | {pv_name} E2E top-1 |",
                  "|---|---|---|---|---|---|"]
        else:
            L += ["| Condition | Mode | E2E top-1 | Change vs clean | Box recall@0.5 |", "|---|---|---|---|---|"]
        for r in rob["rows"]:
            row = (f"| {r['condition']} | {r['mode']} | {pct(r['e2e_top1'])} | {100 * r['delta_e2e_top1_vs_clean']:+.1f} pt | "
                   f"{pct(r['loc_recall50'])} |")
            if prob:
                pr = pmap.get((r["condition"], r["mode"]))
                row += f" {pct(pr['e2e_top1']) if pr else 'n/a'} |"
            L.append(row)
        L.append("")
    else:
        L += [f"Final (test stress subset): {pend}", ""]
    vp = (ana or {}).get("viewpoint_subgroups")
    if vp:
        n_vp = sum(c["count"] for c in next(iter(vp.values())).values())
        L += [f"Natural viewpoint subgroups: {n_vp} seeded random test photos (disjoint from the stress subset), viewpoint "
              f"labelled by an agent before any test result existed, team review pending (`reports/viewpoint_labels.csv`; "
              f"`reports/{ana_f}`). {ana.get('viewpoint_note', '')}", "",
              "| Viewpoint | Photos | " + " | ".join(f"{m} E2E top-1 | {m} E2E top-5" for m in vp) + " |",
              "|---|---|" + "---|---|" * len(vp)]
        for g in next(iter(vp.values())):
            cells = [f"{pct(vp[m][g]['top1_rate'])} ({vp[m][g]['top1']}) | {pct(vp[m][g]['top5_rate'])} ({vp[m][g]['top5']})"
                     for m in vp]
            L.append(f"| {g} | {next(iter(vp.values()))[g]['count']} | " + " | ".join(cells) + " |")
        L.append("")
    else:
        L += ["Natural viewpoint subgroups (labelled test photos): pending.", ""]
    res, res_f = find(f"resolution_test_{bundle}.json")
    if res:
        bw = res["by_box_width"]
        ms = list(bw)
        pres, pres_f = find(f"resolution_test_{pv_bundle}.json") if (ext and pv_bundle) else (None, None)
        pbw = (pres or {}).get("by_box_width", {})
        pms = [m for m in ms if m in pbw]
        L += [f"Native resolution: all {sum(c['count'] for c in bw[ms[0]].values()):,} test images grouped by the width of the "
              f"annotated car box in the original photo (bins fixed in `scripts/analyze_resolution.py` before computing; "
              f"from the saved test predictions, no new test run; `reports/{res_f}`"
              + (f"; previous iteration {pv_name}: `reports/{pres_f}`" if pms else "") + ").", "",
              "| Car box width | Photos | " + " | ".join(f"{m} E2E top-1" for m in ms)
              + "".join(f" | {m} E2E top-1 ({pv_name})" for m in pms) + " |",
              "|---|---|" + "---|" * (len(ms) + len(pms))]
        for g in res["width_bins"]:
            if g in bw[ms[0]]:
                L.append(f"| {g} | {bw[ms[0]][g]['count']:,} | " + " | ".join(
                    f"{pct(bw[m][g]['top1_rate'])} ({bw[m][g]['top1']})" for m in ms)
                    + "".join(f" | {pct(pbw[m][g]['top1_rate'])} ({pbw[m][g]['top1']})" if g in pbw[m] else " | n/a"
                              for m in pms) + " |")
        oc = res["by_natural_occlusion"]
        L += ["", "Natural occlusion in the labelled sample: " + "; ".join(
            f"{m}: " + ", ".join(f"{g} {v['top1']}/{v['count']}" for g, v in oc[m].items()) for m in oc)
              + f". {res['occlusion_note']}", ""]

    # 6 -----------------------------------------------------------------------------------------
    L += ["## 6. Confidence and threshold analysis", ""]
    rj = (freeze or {}).get("reject")
    if final:
        p = test["passport_production_mode"]
        L += [f"Final, official test, production mode `{p['mode']}`, calibration `{p['calibration_kind']}`"
              + (f" (temperature {cal_final['temperature']:.3f} from the frozen tune fit, conformal quantile q "
                 f"{cal_final['q']:.4f} from the untouched {cal_final['n']}-image calibration partition, alpha "
                 f"{cal_final['alpha']})" if cal_final else "") + ":", ""] + passport_lines(p)
    else:
        L += [f"Final: {pend}"]
    if rj and (final or ext):
        L += threshold_lines(rj)
    ex_os, ex_os_f = find(f"extra_test_{bundle}.json")
    if ext or active_sim(rj) is not None:
        if L[-1]:
            L.append("")
        L += retrieval_lines(refs, refs_f, audit, ex_os, ex_os_f, rj, final)
    if neg:
        o = neg["overall_false_acceptance"]
        sthr = active_sim(neg)
        split = sthr is not None or ext
        L += ["", f"Unsupported inputs (held-out negative suite, {neg['count']} licensed Wikimedia Commons photos, evaluated "
              f"after the freeze; `reports/{neg_f}`, sources in `artifacts/negative_manifests/negatives_test.csv`). A photo is "
              f"falsely accepted when the system returns a confident car identity (calibrated max probability >= "
              f"{neg['reject_threshold']}" + (f" and nearest-reference cosine >= {sthr:.3f}" if sthr is not None else "")
              + f"); a detector miss counts as a correct rejection. {neg.get('note', '')}", ""]
        pneg, pneg_f = find(f"negatives_test_{pv_bundle}.json") if (split and pv_bundle) else (None, None)
        if split:
            t = neg["reject_threshold"]
            lowp, lows = {}, {}
            for b, v in neg["per_bucket"].items():
                rs = [r for r in neg["rows"] if r["bucket"] == b]
                lowp[b] = sum(1 for r in rs if r["detected"] and r.get("max_prob") is not None and r["max_prob"] < t)
                lows[b] = sum(1 for r in rs if r["detected"] and r.get("max_prob") is not None and r["max_prob"] >= t
                              and not r["accepted"])
                if v["count"] - v["reached_classifier"] + lowp[b] + lows[b] + v["accepted"] != v["count"]:
                    raise SystemExit(f"{neg_f}: bucket {b} rejection split does not sum to its count")
            L += ["| Bucket | Photos | Reached classifier | Rejected by probability | Rejected by similarity | Falsely accepted | "
                  "Whole-system false acceptance | Among photos that reached the classifier |"
                  + (f" {pv_name} falsely accepted |" if pneg else ""),
                  "|---|---|---|---|---|---|---|---|" + ("---|" if pneg else "")]
            for b, v in neg["per_bucket"].items():
                rc_ = v["reached_classifier"]
                L.append(f"| {b} | {v['count']} | {rc_} | {lowp[b]} | {lows[b]} | {v['accepted']} | {pct(v['false_acceptance'])} | "
                         f"{pct(v['accepted'] / rc_) if rc_ else 'n/a'} |"
                         + (f" {pneg['per_bucket'][b]['accepted']}/{pneg['per_bucket'][b]['count']} |" if pneg and b in pneg["per_bucket"]
                            else (" n/a |" if pneg else "")))
            rc_all = sum(v["reached_classifier"] for v in neg["per_bucket"].values())
            po = (pneg or {}).get("overall_false_acceptance")
            L += [f"| **all** | {o['denominator']} | {rc_all} | {sum(lowp.values())} | {sum(lows.values())} | {o['numerator']} | "
                  f"{pct(o['numerator'] / o['denominator'])} | {pct(o['numerator'] / rc_all) if rc_all else 'n/a'} |"
                  + (f" {po['numerator']}/{po['denominator']} |" if po else ""), ""]
        else:
            L += ["| Bucket | Photos | Reached classifier | Falsely accepted | Whole-system false acceptance | Among photos that reached the classifier |",
                  "|---|---|---|---|---|---|"]
            for b, v in neg["per_bucket"].items():
                rc_ = v["reached_classifier"]
                L.append(f"| {b} | {v['count']} | {rc_} | {v['accepted']} | {pct(v['false_acceptance'])} | "
                         f"{pct(v['accepted'] / rc_) if rc_ else 'n/a'} |")
            rc_all = sum(v["reached_classifier"] for v in neg["per_bucket"].values())
            L += [f"| **all** | {o['denominator']} | {rc_all} | {o['numerator']} | {pct(o['numerator'] / o['denominator'])} | "
                  f"{pct(o['numerator'] / rc_all) if rc_all else 'n/a'} |", ""]
        if sthr is None:
            pb = neg["per_bucket"]
            reach = {b: (v["accepted"], v["reached_classifier"]) for b, v in pb.items() if v["reached_classifier"]}
            share = {b: a / r for b, (a, r) in reach.items()}
            if reach:
                hi = max(share.values())
                worst = [b for b, x in share.items() if x == hi]
                by_txt = "; ".join(f"`{b}` {a}/{r} ({pct(a / r)})" for b, (a, r) in reach.items())
                tail = (f"equally often in every bucket that reached it ({by_txt})" if len(worst) == len(reach) else
                        f"most often for {', '.join(f'`{b}`' for b in worst)} ({by_txt})")
                leak = (f"Once an unsupported vehicle reaches the classifier, the softmax reject rule stops only part of "
                        f"them; false acceptances among photos that reached the classifier occur {tail}: ")
            else:
                leak = "No negative photo reached the classifier in this suite; "
            L += ["Most non-cars are stopped by the detector (it only accepts car/bus/truck boxes). " + leak +
                  "rejection by a confidence threshold is not an open-set detector."
                  + (" The open-set search on tune chose no similarity threshold (`similarity_threshold` -1 in the "
                     "report), so only the probability rule rejects here." if sim_searched_none(neg) else ""), ""]
        else:
            prc = sum(v["reached_classifier"] for v in pneg["per_bucket"].values()) if pneg else None
            L += [f"With the similarity rule, {o['numerator']} of {rc_all} photos that reached the classifier were accepted"
                  + (f" (previous iteration {pv_name}, probability only: {pneg['overall_false_acceptance']['numerator']} of "
                     f"{prc}, `reports/{pneg_f}`)" if pneg else "") + ".", ""]
        if freeze and (freeze.get("reject") or {}).get("negatives_used"):
            ntu, _ = find(f"negatives_tune_{freeze.get('bundle_id_at_freeze')}.json")
            setname = f"separate {ntu['count']}-photo tune negative set" if ntu else "separate tune negative set"
            L += [(f"The reject threshold was chosen on the {setname} together with known tune "
                   "images (`artifacts/production_freeze.json`)." if sthr is None and (freeze.get("reject") or {}).get("similarity_threshold") is None
                   else f"The reject pair was chosen on the {setname} together with known tune images "
                        "(`artifacts/production_freeze.json`)"
                        + ("; the chosen similarity value is -1, i.e. no similarity rule." if sim_searched_none(freeze.get("reject"))
                           else ".")), ""]
    else:
        L += ["* Negative (unsupported-input) false acceptance: pending (negative suite not evaluated for this bundle).", ""]
    ex2, ex2_f = find(f"extra_test_{bundle}.json")
    if ex2:
        rl = ex2["reliability"]
        rf = fig("reliability_test.png")
        L += [f"Reliability (production mode `{rl['mode']}`, {rl['n']} correctly localised test images, `reports/{ex2_f}`"
              + (f", figure `{rf}`" if rf else "") + f"): ECE {rl['raw']['ece']:.3f} with raw softmax, "
              f"{rl['calibrated']['ece']:.3f} after temperature scaling.", "",
              "| Confidence bin | Images | Raw: mean confidence / accuracy | Calibrated: mean confidence / accuracy |",
              "|---|---|---|---|"]
        for br, bc in zip(rl["raw"]["bins"], rl["calibrated"]["bins"]):
            f = lambda b: (f"{pct(b['mean_confidence'])} / {pct(b['accuracy'])} (n={b['count']})" if b["count"] else "-")  # noqa: E731
            L.append(f"| {br['bin'][0]:.1f}-{br['bin'][1]:.1f} | {br['count']} / {bc['count']} | {f(br)} | {f(bc)} |")
        L.append("")

    # Ablations / failures ------------------------------------------------------------------------
    L += ["## 7. Ablations", ""]
    cv = read("reports/crossval_classical.json")
    if cv:
        L += [f"Cross-validation of the classical head ({cv['folds']}-fold stratified, {cv['population']['count']} training "
              f"images, C={cv['C']}, `reports/crossval_classical.json`): top-1 {pct(cv['top1_mean'])} +/- "
              f"{100 * cv['top1_std']:.1f} pt, top-5 {pct(cv['top5_mean'])} +/- {100 * cv['top5_std']:.1f} pt "
              f"(tune top-1 for reference {pct(cv['tune_top1_for_reference'])}). "
              + (cv["why_not_deep_hybrid"].replace("The fine-tuned CNN was trained on the training split, so its features",
                                                    "The fine-tuned ensemble members were each trained on the training split, "
                                                    "so their features")
                 if len(rel_cfg.get("members") or []) > 1 else cv["why_not_deep_hybrid"]), ""]
    if heads:
        L += ablation_lines(heads, heads_f, cls, cls_f, sv, has_fusion, pv)
    L += ["## 8. Failure analysis", ""]
    ex3, ex3_f = find(f"extra_test_{bundle}.json")
    if ex3:
        cf = ex3["confusions"]
        cfig = fig("confusions_test.png")
        L += [f"Where the production mode goes wrong ({cf['wrong']} correctly localised test images with a wrong top-1, "
              f"`reports/{ex3_f}`" + (f", figure `{cfig}`" if cfig else "") + "): "
              + "; ".join(f"{k}: {v} ({pct(v / cf['wrong'])})" for k, v in cf["by_kind"].items()) + ".", "",
              "| True class | Predicted as | Times | Kind |", "|---|---|---|---|"]
        tp = cf["top_pairs"]
        cut = tp[min(10, len(tp)) - 1]["count"] if tp else 0
        shown = [r for r in tp if r["count"] >= cut]
        L += [f"| {r['true']} | {r['predicted']} | {r['count']} | {r['kind']} |" for r in shown]
        L += ["", f"The {len(shown)} most frequent pairs (the top 10 plus every pair tied at the cut-off count {cut})."
              if len(shown) > 10 else f"The {len(shown)} most frequent pairs.", "", "Rule-selected individual cases:", ""]
    fails = (ana or {}).get("failures")
    if fails:
        L += [f"Selected by fixed rules from the test predictions (`reports/{ana_f}`). Image sizes from "
              f"`artifacts/manifests/test_m1.csv`; duplicate lists from `reports/data_audit.json`; partitions of duplicates "
              f"from `artifacts/manifests/train_m1.csv`; class names from `artifacts/class_metadata.json`.", ""]
        mrows = manifest_rows("test_m1.csv")
        audit = read("reports/data_audit.json") or {}
        dups = audit.get("duplicates", {})
        part_rows = {}
        for mf in ("train_m1.csv", "tune_m1.csv", "calibration_m1.csv", "test_m1.csv"):
            if (ROOT / "artifacts/manifests" / mf).exists():
                part_rows.update(manifest_rows(mf))
        cmeta = read("artifacts/class_metadata.json") or {}
        cname = {c["class_id"]: c["name"] for c in cmeta.get("classes", [])}

        def copy_of(key: str, other: str, how: str) -> tuple[str, str | None, str | None, str | None]:
            r = part_rows.get(other) or {}
            lab = cname.get(int(r["class_id"])) if r.get("class_id") not in (None, "") else None
            return (f"{how} `{other}` ({r.get('partition', 'unknown partition')} partition"
                    + (f", labelled *{lab}*" if lab else "") + ")"), lab, r.get("source_split"), r.get("partition")

        def audit_evidence(key: str) -> list[tuple[str, str | None, str | None, str | None]]:
            """(text, label of the copy) for every data-audit entry of this image: exact copies, then near pairs."""
            out, seen = [], set()
            for g in dups.get("conflicting_label_groups", []):
                if any(k == key for k, _ in g):
                    for k, _ in g:
                        if k != key:
                            seen.add(k)
                            out.append(copy_of(key, k, "byte-exact copy with a conflicting label:"))
            for g in dups.get("exact_examples", []):
                if key in g:
                    for k in g:
                        if k != key and k not in seen:
                            seen.add(k)
                            out.append(copy_of(key, k, "byte-exact copy:"))
            for a_, b_, d_ in dups.get("near_examples", []):
                if key in (a_, b_):
                    k = b_ if a_ == key else a_
                    if k not in seen:
                        seen.add(k)
                        out.append(copy_of(key, k, f"perceptual near-duplicate (pHash distance {d_}) of"))
            return out

        for i, f in enumerate(fails, 1):
            rt = f.get("runtime_top5") or []
            at = f.get("annotation_crop_top5") or []
            box = ("no vehicle box selected" if f.get("selected_box") is None else
                   f"selected box IoU {f['iou']:.3f}, detector score {f['detector_score']:.3f}")
            L += [f"{i}. **{f['rule']}**: `{f['image_key']}`, true class *{f['true']}*; {box}.",
                  f"   * Runtime top-1: " + (f"*{rt[0][0]}* (p = {rt[0][1]:.4f})" if rt else "none (no crop)") +
                  f"; annotation-crop top-1: *{at[0][0]}* (p = {at[0][1]:.4f}), "
                  f"{'correct' if f['annotation_crop_correct'] else 'still wrong'}.",
                  f"   * {f['hypothesis']}"]
            mr = mrows.get(f["image_key"])
            ab = f["annotation_box"]
            why = []
            if mr:
                W, H = int(mr["width"]), int(mr["height"])
                bw, bh = ab[2] - ab[0], ab[3] - ab[1]
                why.append(f"image {W}x{H} px, annotated car {bw:.0f}x{bh:.0f} px ({100 * bw * bh / (W * H):.0f}% of the image)")
            names = [c for c, _ in rt]
            if rt:
                why.append("true class " + (f"ranked {names.index(f['true']) + 1} in the runtime top-5" if f["true"] in names
                                            else "not in the runtime top-5"))
                same_make = rt[0][0].split(" ")[0] == f["true"].split(" ")[0]
                why.append("prediction is a sibling model of the same make" if same_make else "prediction is a different make")
            ev = audit_evidence(f["image_key"])
            if ev:
                why.append("data audit: " + ", ".join(e[0] for e in ev))
            else:
                why.append("not listed as a duplicate in the data audit")
            # a copy carrying the predicted label: any byte-exact copy in the official train split, or a near
            # duplicate the heads were trained on (train partition)
            pred_copy = [(t, part) for t, lab, src, part in ev if rt and lab == rt[0][0] and src == "train"
                         and ("byte-exact" in t or part == "train")]
            if f.get("selected_box") is None and mr and max(int(mr["width"]), int(mr["height"])) < 200:
                why.append("no vehicle box was selected; likely cause: the whole photo is a small thumbnail, so the car "
                           "carries little detail at the detector's input size")
            elif rt and not f["annotation_crop_correct"] and pred_copy:
                exact = next((part for t, part in pred_copy if "byte-exact" in t), None)
                why.append("likely cause: not localisation (the box is good and the annotation crop gives the same wrong "
                           "answer) and not generic sibling confusion: "
                           + (f"a byte-exact copy of this test photo is in the official train split ({exact} "
                              f"partition) with the predicted label, a label conflict in Stanford Cars itself, so the "
                              f"confident prediction matches the dataset's other label for the same image" if exact else
                              "a near-identical photo in the train partition carries the predicted label, so the "
                              "confident prediction follows that photo"))
            elif rt and not f["annotation_crop_correct"]:
                why.append("likely cause: classifier confusion, not localisation (the box is good and the annotation crop gives "
                           "the same wrong answer); the model is very confident and wrong, typical for near-identical "
                           "sibling classes")
                for a_, b_ in TWINS:
                    if (a_ in f["true"] and b_ in rt[0][0]) or (b_ in f["true"] and a_ in rt[0][0]):
                        why.append(f"{a_} and {b_} are badge-engineered versions of the same vehicle, so the classes are "
                                   f"visually almost identical")
            L.append("   * Evidence: " + "; ".join(why) + ".")
        L.append("")
    else:
        L += ["Failure cases: pending (selected from final test predictions in P6).", ""]

    out = Path(args.out) if args.out else ROOT / f"eval_P5_{args.team_id}.md"
    if not out.is_absolute():
        out = ROOT / out
    out.write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {out} ({len(L)} lines; final={'yes' if final else 'no'})")
    if args.readme and final:
        orc_r = find(f"oracle_test_{bundle}.json")
        write_readme_block(test, test_f, neg, neg_f, acc if acc_ok else None, out.name, bundle, orc_r,
                           cur_name=cur_name if ext else None,
                           oracle_not_run=bool(sel_cur and not orc_r[0]),
                           stale_acc=acc if (acc and acc.get("passed") and not acc_ok and ext) else None)


def release_rule_lines(sel, rule, tune, tune_f, freeze, bundle, pv_name, pv_fz, prev_tune, prev_tune_f, cchk, lat, lat_f,
                       final, stc=None) -> list[str]:
    """r4 release rule (NEXT.md decision record): (1) tune E2E production top-1 >= previous + ceil(1.5% of N),
    (2) pipeline checks incl. the container check of this bundle, (3) local container server p50."""
    pm = sel["rule"]["production_mode"]
    ids = {bundle} | ({freeze["bundle_id_at_freeze"]} if freeze else set()) | ({rule["bundle_id"]} if rule and rule.get("bundle_id") else set())
    L = [f"Release rule (NEXT.md \"{R4_RECORD}\", fixed before any r4 result):", ""]
    p1 = None
    if tune and prev_tune and pm in tune["modes"] and pv_fz.get("production_mode") in prev_tune["modes"]:
        cur, prv = tune["modes"][pm]["end_to_end_top1"], prev_tune["modes"][pv_fz["production_mode"]]["end_to_end_top1"]
        n = cur["denominator"]
        inc = math.ceil(round(0.015 * n, 9))
        thr = prv["numerator"] + inc
        p1 = cur["numerator"] >= thr
        L.append(f"* (1) tune end-to-end production (`{pm}`) top-1 {frac(cur)} (`reports/{tune_f}`, the standard "
                 f"`scripts/evaluate.py` tune run) vs threshold {pv_name} {prv['numerator']}/{prv['denominator']} "
                 f"(`reports/{prev_tune_f}`) + ceil(1.5% x {n}) = {prv['numerator']} + {inc} = {thr}: passed {p1}. Tune also "
                 f"chose the epochs, detector and fusion, so this number is optimistic.")
        if rule:
            rb = rule.get("bundle_id")
            if rb and rb != tune.get("bundle_id"):
                raise SystemExit(f"reports/r4_release_rule.json is for bundle {rb}, the tune report for {tune.get('bundle_id')}")
            rn = (rule.get("tune_e2e_production_top1") or {}).get("numerator")
            if (rn is not None and rn != cur["numerator"]) or ("release_rule_1_passed" in rule and rule["release_rule_1_passed"] != p1):
                raise SystemExit(f"reports/r4_release_rule.json (numerator {rn}, rule (1) passed "
                                 f"{rule.get('release_rule_1_passed')}) disagrees with reports/{tune_f} ({cur['numerator']}, {p1})")
    else:
        L.append("* (1) tune end-to-end production top-1: pending (needs the standard tune run of this bundle and of the "
                 "previous iteration's freeze bundle)")
    if not rule:
        if final:
            raise SystemExit("missing reports/r4_release_rule.json: copy C:/semevia/r4_stage_b_result.json there first")
        L.append("  (stage-B record `reports/r4_release_rule.json`: missing; copy C:/semevia/r4_stage_b_result.json there)")
    p2 = None
    steps = (rule or {}).get("steps", [])
    step_ok = all(x.get("exit", 0) == 0 and x.get("passed", True) is not False for x in steps) if steps else None
    cc_ok = None
    stc_b = ((stc or {}).get("readyz") or {}).get("bundle_id")
    if stc and stc_b in ids and "rule_2_passed" in stc:
        # stage C (scripts/r4_stage_c.py): full pytest, release verify, container built from this checkout serving the
        # bundle, INT8 head rebuilt byte-identical in the Linux container
        cc_ok = bool(stc["rule_2_passed"])
        pc = stc.get("pytest_counts") or {}
        cc_txt = (f"stage-C record (`reports/r4_stage_c_result.json`, container serving bundle `{stc_b}`): full pytest "
                  + (f"{pc.get('tests')} tests, {pc.get('failures')} failures, {pc.get('errors')} errors, "
                     f"{pc.get('skipped')} skipped" if pc else "counts not recorded")
                  + f" (ok {stc.get('pytest_ok')}), release verify ok {stc.get('verify_ok')}, container ready "
                  f"{bool((stc.get('readyz') or {}).get('ready'))}, INT8 head byte-identical in the Linux container "
                  f"{stc.get('int8_linux_byte_identical')} (stage-C rule (2) flag {cc_ok})")
    elif stc:
        cc_txt = (f"stage-C record pending for this bundle (`reports/r4_stage_c_result.json` is for bundle `{stc_b}`"
                  + ("" if "rule_2_passed" in stc else ", unfinished") + ")")
    elif cchk and (cchk.get("online_readyz") or {}).get("bundle_id") in ids:
        cb = cchk["online_readyz"]["bundle_id"]
        cc_ok = bool(cchk.get("passed"))
        cc_txt = (f"container check (`reports/container_check.json`, bundle `{cb}`): passed {cc_ok}; the full pytest run "
                  f"has no report file and is not shown")
    else:
        cb = (cchk or {}).get("online_readyz", {}).get("bundle_id") if cchk else None
        cc_txt = ("stage-C record (pytest, verify, container) pending: no `reports/r4_stage_c_result.json`; copy "
                  "C:/semevia/r4_stage_c_result.json there"
                  + (f" (`reports/container_check.json` is for bundle `{cb}`)" if cchk else ""))
    if step_ok is not None and cc_ok is not None:
        p2 = step_ok and cc_ok
    L.append(f"* (2) pipeline checks: stage-B steps in `reports/r4_release_rule.json` "
             + (f"({', '.join(x['step'] for x in steps)}) all passed: {step_ok}" if steps else "not recorded")
             + f"; {cc_txt}" + (f": passed {p2}." if p2 is not None else "."))
    p3 = None
    if lat and lat.get("bundle_id") in ids:
        p3 = bool(lat["passed"])
        L.append(f"* (3) local container latency (`reports/{lat_f}`): server p50 {lat['server_ms']['p50']:.0f} ms; rule "
                 f"'{lat['rule']}': passed {p3}.")
    else:
        L.append("* (3) local container latency: pending (no `reports/latency_r4_<bundle>.json` for this bundle).")
    parts = [p1, p2, p3]
    if all(p is True for p in parts):
        verdict = "all three parts passed, so r4 replaces r3-int8 and gets its single end-to-end test run."
    elif any(p is False for p in parts):
        verdict = ("part " + ", ".join(f"({i + 1})" for i, p in enumerate(parts) if p is False)
                   + " failed, so r3-int8 stays the release and r4 is not run on the test split.")
        if final:
            raise SystemExit("this bundle has a test report although its release rule failed: " + verdict)
    else:
        verdict = ("not yet decided (part " + ", ".join(f"({i + 1})" for i, p in enumerate(parts) if p is None)
                   + " pending).")
        if final:
            raise SystemExit("this bundle has a test report but its release rule cannot be shown as passed from the repo "
                             "records: " + verdict + " Copy the missing records into reports/ (r4_release_rule.json, "
                             "r4_stage_c_result.json, latency_r4_<bundle>.json) first.")
    L.append(f"* Verdict: {verdict}")
    return L


def negative_result_lines(sel, rule, heads_for=None) -> list[str]:
    """r4 selected but not released (the release was restored to r3-int8): tune-only negative result."""
    r4b = rule.get("bundle_id") if rule else None
    r4t, r4t_f = find(f"e2e_tune_{r4b}.json") if r4b else (None, None)
    pm = sel["rule"]["production_mode"]
    failed = []
    if rule and rule.get("release_rule_1_passed") is False:
        failed.append("(1) tune end-to-end production top-1")
    if r4t and rule and (rule.get("tune_e2e_production_top1") or {}).get("numerator") not in (
            None, r4t["modes"][pm]["end_to_end_top1"]["numerator"]):
        raise SystemExit(f"reports/r4_release_rule.json disagrees with reports/{r4t_f} on the tune production top-1")
    stc = read("reports/r4_stage_c_result.json")
    if r4b and stc and ((stc.get("readyz") or {}).get("bundle_id") == r4b) and stc.get("rule_2_passed") is False:
        failed.append("(2) pipeline checks (`reports/r4_stage_c_result.json`)")
    lat, lat_f = find(f"latency_r4_{r4b}.json") if r4b else (None, None)
    if lat and lat.get("passed") is False:
        failed.append(f"(3) container latency (`reports/{lat_f}`)")
    tested = sorted(Path(f).name for f in glob.glob(str(ROOT / f"reports/e2e_test_*_{sel.get('backbone_tag')}_*.json")))
    L = ["## Iteration r4 (not released; " + ("test report present: " + ", ".join(f"`reports/{t}`" for t in tested)
                                               if tested else "never run on the test split") + ")", "",
         f"Tune selection (`reports/select_r4_tune.json`), tune end-to-end production (`{pm}`) top-1 "
         + (f"{frac(r4t['modes'][pm]['end_to_end_top1'])} (`reports/{r4t_f}`)" if r4t else
            "not shown (" + ("no `reports/e2e_tune_<r4 bundle>.json`" if rule else
                             "`reports/r4_release_rule.json` missing, so the r4 bundle is not identified") + ")")
         + ("; failed rule part(s): " + ", ".join(failed)
            + f"; r3-int8 stays the release (negative result, NEXT.md \"{R4_RECORD}\")." if failed else
            "; no failed release-rule part is recorded (`reports/r4_release_rule.json` "
            + ("missing" if not rule else "shows none") + "), so why r4 is not the current release is not documented "
            "by the report files; the current release is the bundle in the status line.")
         + " All r4 numbers are tune-only and optimistic (tune also chose the epochs, detector and fusion).", ""]
    hds, _ = find(f"heads_tune_{heads_for}.json") if heads_for else (None, None)
    L += selection_lines(sel, hds) + detector_run_lines(sel)
    r4rc = next((json.loads(Path(f).read_text(encoding="utf-8")) for f in history_configs()
                 if json.loads(Path(f).read_text(encoding="utf-8")).get("backbone_tag") == sel.get("backbone_tag")), None)
    if r4rc:
        L += member_table(member_summaries(r4rc), hds)
    else:
        # no archived r4 release config: name each member's run by the unique training config of its architecture
        cfgs, runs = train_configs(), []
        for m in (hds or {}).get("ensemble_members") or []:
            cand = [rn for rn, c in cfgs.items() if c.get("backbone") == m.get("arch")
                    and (ROOT / f"reports/training/{rn}_summary.json").exists()]
            runs.append(cand[0] if len(cand) == 1 else None)
        if runs and all(runs):
            L += member_table(member_summaries({"backbone_status": " ".join(f"({rn}, tune top-1" for rn in runs)}), hds)
        else:
            L += ["Member table: the member runs cannot be named unambiguously (no archived r4 release config and no unique "
                  "training config per member architecture), so it is not shown.", ""]
    return L


def fusion_lines(heads, heads_f, sv, sel, pv) -> list[str]:
    """r4: fusion candidates (i)/(ii) and single members on tune annotation crops."""
    hd, ms = heads["heads"], heads.get("ensemble_members") or []
    L = [f"Fusion candidates (tune annotation crops, used for head selection; `reports/{heads_f}`). Family (i): one "
         f"logistic head on the concatenated member embeddings (hybrid adds PCA handcrafted features); family (ii): "
         f"the members' own classifiers combined as recorded in the spec, with the classical head's logits added at the "
         f"listed weight:", "",
         "| Head | Fusion | Classical weight | Input dim | Tune top-1 | Tune top-5 | Tune NLL | Served as |",
         "|---|---|---|---|---|---|---|---|"]
    for name, h in hd.items():
        sp, s = h.get("spec") or {}, h["selected"]
        fus = f"(ii) {sp['fusion']}" if "fusion" in sp else "(i) concatenated embeddings"
        served = ", ".join(m for m in ("deep", "hybrid") if sv[m] == name) or "-"
        L.append(f"| `{name}` | {fus} | {sp.get('classical_weight', '-')} | {s['input_dim']} | {pct(s['tune_top1'])} | "
                 f"{pct(s['tune_top5'])} | {s['tune_nll']:.3f} | {served} |")
    for m in ms:
        L.append(f"| {ARCH.get(m['arch'], m['arch'])} alone (own classifier) | single member | - | {m.get('embed_dim', '-')} | "
                 f"{pct(m['own_classifier_tune_top1'])} | {pct(m['own_classifier_tune_top5'])} | - | - |")
    if pv:
        ph, ph_f = find(f"heads_tune_{pv[1].get('backbone_tag')}.json")
        if ph and "hybrid" in ph.get("heads", {}):
            s = ph["heads"]["hybrid"]["selected"]
            L.append(f"| previous iteration {pv[0]}: hybrid on {bb_label(pv[1])} (`reports/{ph_f}`) | (i) | - | "
                     f"{s['input_dim']} | {pct(s['tune_top1'])} | {pct(s['tune_top5'])} | {s['tune_nll']:.3f} | - |")
    notes = []
    if ms:
        bf = max(hd, key=lambda n: hd[n]["selected"]["tune_top1"])
        bm = max(ms, key=lambda m: m["own_classifier_tune_top1"])
        notes.append(f"gain of the best fused head `{bf}` over the best single member "
                     f"({ARCH.get(bm['arch'], bm['arch'])}): "
                     f"{100 * (hd[bf]['selected']['tune_top1'] - bm['own_classifier_tune_top1']):+.2f} pt")
    if heads_identical(heads, sv):
        notes.append(f"`{sv['hybrid']}` has the same sha256 as `{sv['deep']}` (`artifacts` block of the heads report), so "
                     f"the served deep and hybrid heads are one file")
    L.append("")
    if notes:
        L.append("Notes (generated): " + "; ".join(notes) + ".")
    if sel:
        L.append("These are annotation-crop numbers; the selection used the end-to-end tune matrix in section 3.")
    if L[-1]:
        L.append("")
    return L


def ablation_lines(heads, heads_f, cls, cls_f, sv, has_fusion, pv) -> list[str]:
    import yaml

    hd = heads["heads"]
    ms = heads.get("ensemble_members") or []
    ens = len(ms) > 1
    cfg_rel = "configs/heads_r4.yaml" if ens and (ROOT / "configs/heads_r4.yaml").exists() else "configs/heads.yaml"
    hcfg = yaml.safe_load((ROOT / cfg_rel).read_text(encoding="utf-8"))["learned"]
    specs = {**hcfg["heads"], **hcfg["ablations"]}
    pool_names = [n for n in hd if "fusion" in ((hd[n].get("spec") or {}))]
    if has_fusion and pool_names:
        temps = " / ".join(f"{ARCH.get(m['arch'], m['arch'])} {m['temperature_tune']}" for m in ms if "temperature_tune" in m)
        proto = (f"fusion-(i) variants refit on train with the same C grid and selected by tune top-1; the fusion-(ii) rows "
                 f"are not refit: they pool the members' own classifiers, each divided by a temperature fitted on tune "
                 f"({temps}), and add the classical head's logits at a weight from the grid "
                 f"{hcfg.get('pool_classical_weights')}, chosen on tune end-to-end top-1 (section 3), a further use of the "
                 f"tune split; the single-member rows are each member's own classifier from fine-tuning")
    else:
        proto = "every variant refit on train with the same C grid and selected by tune top-1"
    L = [f"Component ablations (tune, annotation crops; {proto}; `reports/{heads_f}`, classical row from `reports/{cls_f}`, "
         f"groups from `{cfg_rel}`). The handcrafted branch is reduced by "
         f"PCA to at most {hcfg['pca_components']} components, so removing a group can leave the input size unchanged.", ""]
    n_hc = None
    fc_p = ROOT / "configs/features.yaml"
    if fc_p.exists():
        n_hc = (yaml.safe_load(fc_p.read_text(encoding="utf-8")).get("lengths") or {}).get("total")
    if has_fusion:
        L += ["| Variant | Fusion | Handcrafted groups | Branch balance | Input dim | C | Tune top-1 | Tune top-5 | Tune NLL |",
              "|---|---|---|---|---|---|---|---|---|"]
        for name, h in hd.items():
            s, sp = h["selected"], {**specs.get(name, {}), **(h.get("spec") or {})}
            fus = (f"(ii) {sp['fusion']}" + (f", classical w={sp['classical_weight']}" if "classical_weight" in sp else "")
                   if "fusion" in sp else "(i) concatenated embeddings")
            if "fusion" in sp and (sp.get("classical_weight") or 0) > 0:
                extra = s["input_dim"] - heads.get("learned_dim", s["input_dim"])
                groups = f"all, via the classical head ({extra} features)" if extra and extra == n_hc else "all, via the classical head"
            else:
                groups = ", ".join(sp.get("hc_groups", [])) or "none"
            L.append(f"| {name}{' (served)' if name in sv.values() else ''} | {fus} | {groups} | "
                     f"{sp.get('branch_balance', '-')} | {s['input_dim']} | {s.get('C', '-')} | {pct(s['tune_top1'])} | "
                     f"{pct(s['tune_top5'])} | {s['tune_nll']:.3f} |")
        for m in ms:
            L.append(f"| {ARCH.get(m['arch'], m['arch'])} alone (own classifier) | single member | none | - | "
                     f"{m.get('embed_dim', '-')} | - | {pct(m['own_classifier_tune_top1'])} | {pct(m['own_classifier_tune_top5'])} | - |")
    else:
        L += ["| Variant | Handcrafted groups | Branch balance | Input dim | C | Tune top-1 | Tune top-5 | Tune NLL |",
              "|---|---|---|---|---|---|---|---|"]
        for name, h in hd.items():
            s, sp = h["selected"], specs.get(name, {})
            L.append(f"| {name} | {', '.join(sp.get('hc_groups', [])) or 'none'} | {sp.get('branch_balance', '-')} | "
                     f"{s['input_dim']} | {s.get('C', '-')} | {pct(s['tune_top1'])} | {pct(s['tune_top5'])} | {s['tune_nll']:.3f} |")
    gap = " - |" if has_fusion else ""
    if cls:
        L.append(f"| classical only (no learned features) |{' - |' if has_fusion else ''} all | - | - | {cls['selected']['C']} | "
                 f"{pct(cls['selected']['tune_top1'])} | {pct(cls['selected']['tune_top5'])} | {cls['selected']['tune_nll']:.3f} |")
    dev, dev_f = find("heads_tune_imagenet_frozen.json")
    if dev:
        ds = dev["heads"]["hybrid"]["selected"]
        lbl = "frozen ImageNet EfficientNet-B0" if ens else "frozen ImageNet backbone"
        L.append(f"| hybrid on the {lbl} (no fine-tuning, 224 px; `reports/{dev_f}`) |{gap} as hybrid | per_feature | "
                 f"{ds['input_dim']} | {ds['C']} | {pct(ds['tune_top1'])} | {pct(ds['tune_top5'])} | {ds['tune_nll']:.3f} |")
    if ens and pv:
        ph, ph_f = find(f"heads_tune_{pv[1].get('backbone_tag')}.json")
        if ph and "hybrid" in ph.get("heads", {}):
            ps = ph["heads"]["hybrid"]["selected"]
            L.append(f"| previous iteration {pv[0]}: hybrid (`reports/{ph_f}`) |{gap} as hybrid | per_feature | "
                     f"{ps['input_dim']} | {ps.get('C', '-')} | {pct(ps['tune_top1'])} | {pct(ps['tune_top5'])} | {ps['tune_nll']:.3f} |")
    base_name = sv["hybrid"] if sv["hybrid"] in hd else "hybrid"
    base = hd[base_name]["selected"]["tune_top1"]
    deltas = "; ".join(f"{n}: {100 * (hd[n]['selected']['tune_top1'] - base):+.1f} pt" for n in hd if n != base_name)
    sizes_now = member_sizes(heads) or [224]
    if dev:
        dgain = 100 * (base - dev["heads"]["hybrid"]["selected"]["tune_top1"])
        if ens:
            ft_gain = (f"; released fine-tuned ensemble (served hybrid head `{base_name}`) vs the frozen ImageNet "
                       f"EfficientNet-B0 hybrid: {dgain:+.1f} pt (fine-tuned at {'/'.join(map(str, sizes_now))} px vs frozen "
                       f"at 224 px, so this mixes ensembling, architecture, input resolution and fine-tuning)")
        else:
            size_now = sizes_now[0]
            ft_gain = (f"; released fine-tuned backbone vs frozen ImageNet backbone: {dgain:+.1f} pt (hybrid; fine-tuned at "
                       f"{size_now} px vs frozen at 224 px" + (", so this mixes fine-tuning and input resolution" if size_now != 224 else "")
                       + ")")
    else:
        ft_gain = ""
    # handcrafted-group ablations are fusion-(i) heads: compare them with the fusion-(i) hybrid head
    ref_i = "hybrid" if "hybrid" in hd else base_name
    base_i = hd[ref_i]["selected"]["tune_top1"]
    hc_rm = {n: 100 * (hd[n]["selected"]["tune_top1"] - base_i) for n in hd if n.startswith("hybrid_no_")}
    ev = hd.get("hybrid_equal_variance", {}).get("selected")
    n_tune = (heads.get("tune") or {}).get("count", "?")
    hc_txt = ""
    if hc_rm:
        hc_txt = (("Removing handcrafted feature groups (" if not ens else "Within fusion (i), removing handcrafted feature groups (")
                  + ", ".join(f"{n.replace('hybrid_', '')} {v:+.1f} pt" for n, v in hc_rm.items())
                  + f") moves tune top-1 by at most {max(abs(v) for v in hc_rm.values()):.1f} pt"
                  + (f" versus the fusion-(i) hybrid head" if ens else "")
                  + ", so with fine-tuned features the handcrafted branch adds little accuracy; ")
    deep_i = hd.get("deep", {}).get("selected")
    deep_txt = (f"the deep-only head is within {abs(100 * (deep_i['tune_top1'] - base_i)):.1f} pt." if deep_i and not ens else
                (f"the fusion-(i) deep-only head is within {abs(100 * (deep_i['tune_top1'] - base_i)):.1f} pt of it." if deep_i else ""))
    L += ["", f"Change in tune top-1 versus the "
          + ("full hybrid head" if not ens else f"served hybrid head `{base_name}`") + f": {deltas}{ft_gain}."
          + (" Reading: the fine-tuned backbone gives by far the largest gain." if not ens else "") + " "
          + hc_txt + deep_txt
          + (f" Equal-variance branch weighting changes top-1 by {100 * (ev['tune_top1'] - base_i):+.1f} pt and raises "
             f"tune NLL from {hd[ref_i]['selected']['tune_nll']:.3f} to {ev['tune_nll']:.3f}." if ev else "")
          + f" These are {n_tune}-image tune differences without a significance test.", ""]
    af = fig("ablations_tune.png")
    if af and ens:
        L[-1:] = [f"Figure: `{af}`.", ""]
    return L


def threshold_lines(rj) -> list[str]:
    if rj.get("similarity_threshold") is None:
        L = ["", f"Threshold choice (`artifacts/production_freeze.json`, tune known images, before the test run): rule "
             f"'{rj['rule']}', target known retention {pct(rj['known_retention_target'])}, chosen threshold "
             f"{rj['threshold']}" + (" (ties on negative false acceptance go to the threshold with higher known "
                                      "retention)" if rj.get("negatives_used") else "") + ".", "",
             "| Threshold | Tune known retention |" + (" Tune negative false acceptance |" if rj.get("negatives_used") else ""),
             "|---|---|" + ("---|" if rj.get("negatives_used") else "")]
        L += [f"| {r['threshold']} | {pct(r['known_retention'])} |" +
              (f" {pct(r['negative_false_acceptance'])} |" if rj.get("negatives_used") else "") for r in rj["table"]]
        L.append("")
        return L
    t, s = rj["threshold"], rj["similarity_threshold"]
    g = rj.get("similarity_grid") or {}
    qs, vals = g.get("quantiles_of_correct_tune_positives", []), g.get("values", [])
    grid = ", ".join(f"q{q:g} = {v:.3f}" for q, v in zip(qs, [v for v in vals if v != -1.0]))
    L = ["", f"Reject-rule choice (`artifacts/production_freeze.json`, tune known images and the tune negative suite, "
         f"before the test run): rule '{rj['rule']}'"
         + (f" (target recorded in the freeze: {pct(rj['correct_retention_target'])} of correctly classified tune positives)"
            if rj.get("correct_retention_target") is not None else "")
         + f"; feasible: {rj.get('feasible')}; chosen pair: max calibrated probability >= {t} and "
         + (f"nearest-reference cosine >= {s:.3f}" if s != -1.0 else "no similarity rule (grid value -1)")
         + ". Similarity grid: no similarity rule, plus quantiles of the correctly classified tune positives' "
         f"nearest-reference cosine ({grid}). Rows below: every similarity threshold at the chosen probability threshold, "
         f"plus the probability-only rule at every other probability threshold.", "",
         "| Probability threshold | Similarity threshold | Correct tune positives kept | All tune known kept | Tune negatives accepted |",
         "|---|---|---|---|---|"]
    rows = [r for r in rj["table"] if r["threshold"] == t] + \
           [r for r in rj["table"] if r["similarity_threshold"] == -1.0 and r["threshold"] != t]
    for r in rows:
        chosen = r["threshold"] == t and r["similarity_threshold"] == s
        sc = "none" if r["similarity_threshold"] == -1.0 else f"{r['similarity_threshold']:.3f}"
        na = (f"{r['negatives_accepted']} ({pct(r['negative_false_acceptance'])})" if r.get("negative_false_acceptance") is not None
              else str(r.get("negatives_accepted")))
        cell = f"| {r['threshold']} | {sc} | {pct(r['correct_retention'])} | {pct(r['known_retention'])} | {na} |"
        L.append(cell.replace("| ", "| **", 1).replace(" |", "** |", 1) if chosen else cell)
    f = fig("open_set_tune.png")
    L += ([f"", f"Figure: `{f}`."] if f else []) + [""]
    return L


def retrieval_lines(refs, refs_f, audit, ex, ex_f, rj, final) -> list[str]:
    if not refs:
        return ["Retrieval diagnostic: pending (no `reports/references_tune_<tag>.json` for this backbone).", ""]
    ncls = ((audit or {}).get("metadata") or {}).get("num_classes")
    per = refs.get("per_class") or (refs["entries"] // ncls if ncls and refs["entries"] % ncls == 0 else None)
    L = [f"Retrieval diagnostic (`reports/{refs_f}`, {refs['population']['count']} tune {refs['population'].get('crops', '')} "
         f"crops): reference index `{refs['index_id']}` with {refs['entries']} train references"
         + (f" ({per} per class)" if per else "") + f"; the nearest reference has the true class for "
         f"{frac(refs['nearest_reference_same_class'])}, one of the three nearest for {frac(refs['any_of_three_same_class'])}."
         + (" From r4 the nearest-reference cosine is also the open-set reject signal." if active_sim(rj) is not None
            else " The open-set search on tune chose no similarity threshold, so in this release the nearest-reference "
                 "cosine does not reject any input." if sim_searched_none(rj) else "")]
    if final and ex:
        os_ = ex.get("open_set_on_errors")
        if os_:
            L.append(f"Confident test errors and the similarity rule (`reports/{ex_f}`): of {os_['wrong_top1']} correctly "
                     f"localised test images with a wrong top-1, {os_['rejected_by_probability']} were rejected by the "
                     f"probability threshold and {os_['rejected_by_similarity_only']} only by the similarity threshold"
                     + (" (none can be: no similarity threshold was chosen)."
                        if active_sim(os_ if "similarity_threshold" in os_ else rj) is None else "."))
        elif active_sim(rj) is not None:
            L.append(f"Confident test errors stopped by the similarity rule: not recorded (`reports/{ex_f}` has no "
                     f"`open_set_on_errors`).")
    L.append("")
    return L


def write_readme_block(test, test_f, neg, neg_f, acc, eval_name, bundle, oracle=(None, None), cur_name=None,
                       oracle_not_run=False, stale_acc=None) -> None:
    """Replace the README block between the RESULTS markers with a table generated from the reports."""
    readme = ROOT / "README.md"
    t = readme.read_text(encoding="utf-8")
    a, b = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
    if a not in t or b not in t:
        print("README has no RESULTS markers; skipped")
        return
    B = [a, f"Generated by `scripts/report.py` from `reports/{test_f}` (official test split, "
            f"{test['population']['count']} images, " + (f"iteration {cur_name}, " if cur_name else "")
         + f"bundle `{bundle}`). Full results: [{eval_name}]({eval_name}).", "",
         "| Mode | End-to-end top-1 | End-to-end top-5 | Box recall @ IoU 0.5 | 196-class AP50 |", "|---|---|---|---|---|"]
    for m in MODES:
        v = test["modes"][m]
        B.append(f"| {m} | {pct(v['end_to_end_top1']['value'])} | {pct(v['end_to_end_top5']['value'])} | "
                 f"{pct(v['localization']['primary_recall_at_iou']['value'])} | {v['fine_grained_ap']['AP50']:.3f} |")
    extra = []
    if neg:
        o = neg["overall_false_acceptance"]
        extra.append(f"unsupported-input false acceptance {pct(o['numerator'] / o['denominator'])} "
                     f"({o['numerator']}/{o['denominator']} held-out negatives, `reports/{neg_f}`)")
    if acc and acc.get("passed"):
        extra.append(f"public-URL latency p50 {acc['fresh_uploads']['p50_ms']:.0f} ms / p95 "
                     f"{acc['fresh_uploads']['p95_ms']:.0f} ms (`reports/release_acceptance.json`)")
    elif stale_acc:
        extra.append(f"the public URL still serves bundle `{(stale_acc.get('readyz') or {}).get('bundle_id')}` (previous "
                     f"iteration; `reports/release_acceptance.json`)")
    orc, orc_f = oracle
    if orc:
        extra.insert(0, f"standard protocol (ground-truth car crop, no detector) hybrid top-1 "
                        f"{pct(orc['modes']['hybrid']['top1']['value'])}, top-5 {pct(orc['modes']['hybrid']['top5']['value'])} "
                        f"(`reports/{orc_f}`)")
    elif oracle_not_run:
        extra.insert(0, oracle_absent_text(bundle, readme=True))
    if extra:
        B += ["", "Also: " + "; ".join(extra) + "."]
    B.append(b)
    t = t[: t.index(a)] + "\n".join(B) + t[t.index(b) + len(b):]
    readme.write_text(t, encoding="utf-8", newline="\n")
    print("README results block updated")


if __name__ == "__main__":
    main()
