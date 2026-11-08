"""Draw the report figures from the saved report files (no number is typed in): reports/figures/*.png.

Usage: python scripts/make_figures.py [--out-dir reports/figures]
Figures: model iterations on test, training curves on tune, robustness on the test stress subset, reject rule at the
freeze, negative-suite outcomes, component ablations, and for r4 the detector x head selection matrix, the open-set
(probability x similarity) grid and the fine-tuned detector's training curve. Iterations are discovered from
artifacts/history/*/ plus the current release. A figure whose input is missing (or belongs to another backbone) is
removed rather than left stale, so report text never cites an older iteration's picture. r4 inputs that must exist
once r4 is the release (member training summaries, the detector run's results.csv in reports/training/) stop the
script with a message instead of being silently omitted.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = ROOT / "reports/figures"
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
# validated categorical slots 1-4 (light mode, adjacent pairs; slots 1-3 also all pairs). Slot 4 (yellow) must not sit
# next to slot 2 (orange): it is used only after slot 3 in a stack.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
DARK_TEXT_ON = {"#1baf7a", "#eda100"}                    # fills that need ink rather than surface-coloured labels
BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]   # sequential, light->dark
MODES = ("classical", "deep", "hybrid")
ARCH = {"efficientnet_b0": "EfficientNet-B0", "convnext_base": "ConvNeXt-Base",
        "efficientnet_v2_s": "EfficientNetV2-S", "dinov2_vitb14": "DINOv2 ViT-B/14"}
DET = {"A": "stock COCO YOLO11n", "B": "fine-tuned YOLO11n", "C": "COCO gate + fine-tuned boxes"}


def read(rel):
    p = ROOT / rel
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def style(ax, title, ylabel=None, fig_title=False):
    ax.set_facecolor(SURFACE)
    ax.figure.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if fig_title:       # long tick labels on the left: anchor the title to the figure, not the axes
        ax.figure.suptitle(title, x=0.01, ha="left", color=INK, fontsize=12, fontweight="bold")
    else:
        ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold", pad=12)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2, fontsize=9)


def save(fig, name, source, bottom_extra=0.0, legend=None):
    """Footer (wrapped) at the bottom; with `legend` (a figure-level legend), the legend sits just above the footer
    and `bottom_extra` (figure fraction) is kept free for it."""
    import textwrap

    width = max(40, int(fig.get_figwidth() * 19))          # ~characters per line at 7.5 pt
    lines = textwrap.wrap(f"Source: {source}", width=width, break_on_hyphens=False) or ["Source:"]
    fig.text(0.01, 0.01, "\n".join(lines), color=INK2, fontsize=7.5, va="bottom")
    foot = (0.012 + 0.11 * len(lines)) / fig.get_figheight()  # 7.5 pt line height ~0.11 in
    base = max(0.04, foot + 0.01)
    if legend is not None:
        legend.set_bbox_to_anchor((0.5, base), transform=fig.transFigure)
    fig.tight_layout(rect=(0, base + bottom_extra, 1, 1))
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    print("wrote", _rel(OUT / name))


def drop(name):
    """Remove a figure whose input is missing, so no stale picture of an earlier iteration stays behind."""
    p = OUT / name
    if p.exists():
        p.unlink()
        print("removed stale", _rel(p))
    else:
        print("skipped", name, "(input missing)")


def _rel(p: Path) -> str:
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return str(p)


# ---------- shared lookups (same rules as the report: scripts/report.py) ----------

def iteration_name(rc: dict, hist: list) -> str:
    """Name of the current release given the archived iterations [(name, bundle, release_config, freeze)]:
    an archived bundle keeps its name (release restored); a new backbone tag gives r{max+1}; the same backbone with
    the INT8 hybrid head gives <name>-int8."""
    for n, b, _, _ in hist:
        if b == rc["bundle_id"]:
            return n
    tags = [h[2]["backbone_tag"] for h in hist]
    if rc["backbone_tag"] not in tags:
        nums = [int(m.group(1)) for m in (re.match(r"r(\d+)", h[0]) for h in hist) if m]
        return f"r{1 + max(nums)}" if nums else "r1"
    last = [h[0] for h in hist if h[2]["backbone_tag"] == rc["backbone_tag"]][-1]
    if rc.get("hybrid_head_runtime") == "onnx_int8" and not last.endswith("-int8"):
        return f"{last}-int8"
    return "current"


def current_freeze(rc: dict):
    """artifacts/production_freeze.json when it is this backbone's freeze, else None."""
    fz = read("artifacts/production_freeze.json")
    if fz and fz.get("backbone") != rc["backbone_tag"]:
        print(f"note: production_freeze.json is for {fz.get('backbone')}, not {rc['backbone_tag']}; ignored")
        return None
    return fz


def member_runs(rc: dict) -> list[str]:
    return re.findall(r"\((\w+), (?:\d+ fine-tuning|tune top-1)", rc.get("backbone_status", ""))


def member_summaries(rc: dict) -> list[tuple[dict, Path]]:
    """The ensemble members' training summaries, from reports/training/<run>_summary.json only (copied there from the
    run store before reporting). Missing, smoke or mismatched files stop the script."""
    out = []
    for rn in member_runs(rc):
        p = ROOT / f"reports/training/{rn}_summary.json"
        if not p.exists():
            raise SystemExit(f"missing {_rel(p)}: copy the member run's summary.json from the run store "
                             f"(C:\\semevia\\store\\runs\\{rn}\\summary.json) into reports/training/ first")
        s = json.loads(p.read_text(encoding="utf-8"))
        if s.get("smoke") or s.get("run_name") != rn:
            raise SystemExit(f"{_rel(p)}: smoke run or run_name {s.get('run_name')!r} != {rn!r}")
        out.append((s, p))
    return out


def iterations():
    """[(label, bundle_id, release_config, freeze)] oldest first, current last; at most the last three."""
    hist = []

    def order(f):       # by iteration number, then name: r3 before r3-int8 (a plain path sort puts '-' before the separator)
        n = Path(f).parent.name
        m = re.match(r"r(\d+)", n)
        return (int(m.group(1)) if m else 10 ** 6, n)

    for f in sorted(glob.glob(str(ROOT / "artifacts/history/*/release_config.json")), key=order):
        rc = json.loads(Path(f).read_text(encoding="utf-8"))
        name = Path(f).parent.name
        hist.append((name, rc["bundle_id"], rc, read(f"artifacts/history/{name}/production_freeze.json")))
    rc = read("artifacts/release_config.json")
    state = "released" if rc.get("calibration_kind") == "final" else "tune only, not released"
    name = iteration_name(rc, hist)
    if any(b == rc["bundle_id"] for _, b, _, _ in hist):      # an archived iteration is the release again
        its = [(f"{n} ({state})" if b == rc["bundle_id"] else n, b, r, z) for n, b, r, z in hist]
    else:
        its = hist + [(f"{name} ({state})", rc["bundle_id"], rc, current_freeze(rc))]
    # drop an archived entry whose backbone a later entry reuses (r3 FP32 head gives way to r3-int8: same model on test)
    its = [x for i, x in enumerate(its) if not any(y[2]["backbone_tag"] == x[2]["backbone_tag"] for y in its[i + 1:])]
    return its[-3:]


def bar_labels(ax, bars, fmt="{:.1f}%"):
    for b in bars:
        ax.annotate(fmt.format(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8, color=INK)


# ---------- figures ----------

def fig_iterations(its):
    rows = [(lab, b, read(f"reports/e2e_test_{b}.json")) for lab, b, _, _ in its]
    rows = [(lab, b, r) for lab, b, r in rows if r]
    if not rows:
        return drop("iterations_test_top1.png")
    counts = {r["population"]["count"] for _, _, r in rows}
    if len(counts) != 1:
        raise SystemExit(f"test reports cover different populations: {sorted(counts)}")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    w = 0.8 / len(rows)
    for i, (lab, _, r) in enumerate(rows):
        vals = [100 * r["modes"][m]["end_to_end_top1"]["value"] for m in MODES]
        bars = ax.bar([x + (i - (len(rows) - 1) / 2) * w for x in range(3)], vals, w * 0.92, label=lab, color=SERIES[i])
        bar_labels(ax, bars)
    ax.set_xticks(range(3), [m.capitalize() for m in MODES])
    ax.set_ylim(0, 105)
    style(ax, f"End-to-end top-1 on the official test split ({counts.pop():,} images), per model iteration",
          "End-to-end top-1 (%)")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=len(rows))
    save(fig, "iterations_test_top1.png", ", ".join(f"reports/e2e_test_{b}.json" for _, b, _ in rows))


def fig_training():
    rc = read("artifacts/release_config.json")
    if rc.get("members"):
        mem = member_summaries(rc)
        runs = [(s, p) for s, p in mem]
        title = "Tune top-1 of each ensemble member's own classifier, per training epoch"
    else:
        files = sorted(glob.glob(str(ROOT / "reports/training/effb0_r*_summary.json")))[-3:]
        runs = [(json.loads(Path(f).read_text(encoding="utf-8")), Path(f)) for f in files]
        runs = [(s, p) for s, p in runs if not s.get("smoke")]
        title = "Tune top-1 of the network's own classifier, per training epoch"
    if not runs:
        return drop("training_tune_top1.png")
    if len(runs) > len(SERIES):
        raise SystemExit(f"{len(runs)} training runs exceed the {len(SERIES)} validated series colours")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    zoom = []
    for i, (s, _) in enumerate(runs):
        ep = [h["global_epoch"] for h in s["history"]]
        t1 = [100 * h["tune"]["top1"] for h in s["history"]]
        # the released checkpoint: the fine-tuning epoch with the best tune top-1 (best_tune_top1_finetuned)
        rel = next((h for h in s["history"] if h.get("pretrained_changed")
                    and h["tune"]["top1"] == s.get("best_tune_top1_finetuned")), None)
        lab = s["run_name"] + (f" (released: global epoch {rel['global_epoch']} = fine-tuning epoch "
                               f"{rel['epoch_in_stage']}, {100 * rel['tune']['top1']:.2f}%)" if rel else "")
        ax.plot(ep, t1, color=SERIES[i], linewidth=2, marker="o", markersize=4, label=lab)
        zoom.append((ep, t1, rel, SERIES[i]))
        if rel:
            ax.plot([rel["global_epoch"]], [100 * rel["tune"]["top1"]], marker="*", markersize=14, color=SERIES[i],
                    markeredgecolor=INK, markeredgewidth=0.8, linestyle="none", zorder=5)
    rels = [z[2] for z in zoom if z[2]]
    if rels:            # the released epochs sit close together near the top: repeat them in a zoomed inset
        e0 = min(r["global_epoch"] for r in rels) - 2
        ins = ax.inset_axes([0.33, 0.30, 0.64, 0.40])
        vals = []
        for ep, t1, rel, col in zoom:
            pts = [(e, v) for e, v in zip(ep, t1) if e >= e0]
            vals += [v for _, v in pts]
            ins.plot([e for e, _ in pts], [v for _, v in pts], color=col, linewidth=1.5, marker="o", markersize=3)
            if rel:
                ins.plot([rel["global_epoch"]], [100 * rel["tune"]["top1"]], marker="*", markersize=12, color=col,
                         markeredgecolor=INK, markeredgewidth=0.8, linestyle="none", zorder=5)
        ins.set_ylim(min(vals) - 0.3, max(vals) + 0.3)
        ins.set_facecolor(SURFACE)
        ins.tick_params(colors=INK2, labelsize=7)
        for sp_ in ins.spines.values():
            sp_.set_color(GRID)
        ins.grid(axis="y", color=GRID, linewidth=0.6)
        ins.set_title(f"zoom: epochs {e0}+", fontsize=7.5, color=INK2, loc="left")
    style(ax, title, "Tune top-1 (%)")
    ax.set_xlabel("Epoch (head stage, then fine-tuning); star = released checkpoint (best fine-tuning epoch on tune)",
                  color=INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="lower right")
    save(fig, "training_tune_top1.png", ", ".join(_rel(p) for _, p in runs))


def fig_robustness(its):
    rows = [(lab, b, read(f"reports/robustness_stress_test_{b}.json")) for lab, b, _, _ in its]
    rows = [(lab, b, r) for lab, b, r in rows if r]
    if not rows:
        return drop("robustness_hybrid.png")
    conds = list(rows[0][2]["conditions"].keys())
    fig, ax = plt.subplots(figsize=(9, 4.5))
    w = 0.8 / len(rows)
    for i, (lab, _, r) in enumerate(rows):
        by = {x["condition"]: 100 * x["e2e_top1"] for x in r["rows"] if x["mode"] == "hybrid"}
        bars = ax.bar([x + (i - (len(rows) - 1) / 2) * w for x in range(len(conds))], [by[c] for c in conds], w * 0.92,
                      label=lab, color=SERIES[i])
        bar_labels(ax, bars, "{:.0f}")
    ax.set_xticks(range(len(conds)), conds)
    ax.set_ylim(0, 105)
    style(ax, f"Hybrid end-to-end top-1 under fixed stress conditions ({rows[0][2]['count']}-image test subset)",
          "End-to-end top-1 (%)")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=len(rows))
    save(fig, "robustness_hybrid.png", ", ".join(f"reports/robustness_stress_test_{b}.json" for _, b, _ in rows))


def fig_threshold():
    rc = read("artifacts/release_config.json")
    fz = current_freeze(rc)
    rj = (fz or {}).get("reject")
    if not rj:
        return drop("reject_threshold.png")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    s = rj.get("similarity_threshold")
    on = s is not None and s > -1.0          # -1.0 is the grid's "no similarity rule" value (accepts every cosine)
    if s is not None:                       # r4 two-signal rule: (probability t, similarity s) grid
        tab = [r for r in rj["table"] if r["similarity_threshold"] == s]
        base = [r for r in rj["table"] if r["similarity_threshold"] == -1.0] if on else []   # probability-only rows
        ykey, ylab, tgt = "correct_retention", "Correct tune positives kept", rj.get("correct_retention_target")
        xlabel = (f"Probability threshold (similarity threshold fixed at the chosen {s:.3f})" if on else
                  "Probability threshold (the open-set search chose no similarity threshold)")
    else:
        tab, base = rj["table"], []
        ykey, ylab, tgt = "known_retention", "Known tune images kept", rj.get("known_retention_target")
        xlabel = "Threshold on the calibrated max probability"
    th = [r["threshold"] for r in tab]
    ax.plot(th, [100 * r[ykey] for r in tab], color=SERIES[0], linewidth=2, marker="o", markersize=4, label=ylab)
    if rj.get("negatives_used"):
        ax.plot(th, [100 * r["negative_false_acceptance"] for r in tab], color=SERIES[1], linewidth=2,
                marker="o", markersize=4, label="Tune negatives falsely accepted" + (" (both rules)" if on else ""))
        if base:
            ax.plot([r["threshold"] for r in base], [100 * r["negative_false_acceptance"] for r in base], color=SERIES[1],
                    linewidth=1.5, linestyle=":", marker="o", markersize=3,
                    label="Tune negatives falsely accepted, probability rule only")
    ax.axvline(rj["threshold"], color=INK2, linewidth=1, linestyle="--")
    ax.annotate(f"chosen {rj['threshold']}" + (f", similarity {s:.3f}" if on else ", no similarity rule" if s is not None else ""),
                (rj["threshold"], 50),
                xytext=(4, 0), textcoords="offset points", fontsize=8, color=INK)
    if tgt is not None:                      # only a target the freeze recorded for this rule
        ax.axhline(100 * tgt, color=GRID, linewidth=1)
        ax.annotate(f"retention target {100 * tgt:.0f}%", (th[0], 100 * tgt), xytext=(0, -12),
                    textcoords="offset points", fontsize=8, color=INK2)
    style(ax, "Reject rule chosen at the freeze (tune split only)", "Share of images (%)")
    ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    save(fig, "reject_threshold.png", "artifacts/production_freeze.json")


def detector_classes() -> str:
    """Vehicle class names of the detector the release serves (A and C: COCO car/bus/truck; B: car)."""
    from src.release import detector_config

    return "/".join(dict.fromkeys(str(v) for v in detector_config()["vehicle_coco_classes"].values()))


def fig_negatives():
    rc = read("artifacts/release_config.json")
    neg = read(f"reports/negatives_test_{rc['bundle_id']}.json")
    if not neg:
        return drop("negatives_test.png")
    from src.models.heads import softmax
    import numpy as np

    t, s = neg["reject_threshold"], neg.get("similarity_threshold")
    if s is not None and s <= -1.0:          # open-set search chose no similarity threshold: probability-only rule
        s = None

    def pmax(r):
        return r["max_prob"] if r.get("max_prob") is not None else float(softmax(np.asarray([r["z"]]), neg["temperature"])[0].max())

    buckets = list(neg["per_bucket"].keys())
    rows = {b: [r for r in neg["rows"] if r["bucket"] == b] for b in buckets}
    det = [neg["per_bucket"][b]["rejected_by_detector"] for b in buckets]
    acc = [neg["per_bucket"][b]["accepted"] for b in buckets]
    lowp = [sum(1 for r in rows[b] if r["detected"] and not r["accepted"] and pmax(r) < t) for b in buckets]
    lows = [sum(1 for r in rows[b] if r["detected"] and not r["accepted"] and pmax(r) >= t) for b in buckets]
    for b, d, p, q, a in zip(buckets, det, lowp, lows, acc):
        if d + p + q + a != neg["per_bucket"][b]["count"]:
            raise SystemExit(f"negatives bucket {b}: segments {d}+{p}+{q}+{a} != count {neg['per_bucket'][b]['count']}")
    if s is None and any(lows):
        raise SystemExit("rejected rows above the probability threshold without a similarity rule")
    stacks = [(det, f"Rejected: no {detector_classes()} detected", SERIES[0]),
              (lowp, "Rejected: below probability threshold", SERIES[1])]
    if s is not None:     # adjacent order blue, orange, aqua, yellow (validated); yellow never next to orange
        stacks += [(lows, "Rejected: far from training references", SERIES[2]), (acc, "Falsely accepted", SERIES[3])]
    else:
        stacks += [(acc, "Falsely accepted", SERIES[2])]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    y = range(len(buckets))
    left = [0] * len(buckets)
    for vals, lab, col in stacks:
        ax.barh(y, vals, 0.6, left=left, color=col, label=lab, edgecolor=SURFACE, linewidth=2)
        for k, v in enumerate(vals):
            if v:
                ax.text(left[k] + v / 2, k, str(v), ha="center", va="center", fontsize=8,
                        color=INK if col in DARK_TEXT_ON else SURFACE)
        left = [a + b for a, b in zip(left, vals)]
    ax.set_yticks(list(y), [b.replace("_", " ") for b in buckets])
    ax.invert_yaxis()
    style(ax, f"Held-out unsupported photos ({neg['count']}): what stopped each one", None)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Photos", color=INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper center", bbox_to_anchor=(0.5, -0.16),
              ncol=2 if len(stacks) > 3 else 3)
    save(fig, "negatives_test.png", f"reports/negatives_test_{rc['bundle_id']}.json")


def fig_ablation():
    rc = read("artifacts/release_config.json")
    h = read(f"reports/heads_tune_{rc['backbone_tag']}.json")
    cls = read("reports/classical_tune.json")
    dev = read("reports/heads_tune_imagenet_frozen.json")
    if not h:
        return drop("ablations_tune.png")
    served = set((rc.get("served_heads") or {"deep": "deep", "hybrid": "hybrid"}).values())
    pooled_any = any("fusion" in (v.get("spec") or {}) for v in h["heads"].values())

    def fam(n, v):
        return "(ii) pooled" if "fusion" in (v.get("spec") or {}) else "(i) concat"

    rows = [(n.replace("_", " ") + (f" [{fam(n, v)}]" if pooled_any else "") + (" (served)" if n in served else ""),
             100 * v["selected"]["tune_top1"]) for n, v in h["heads"].items()]
    for m in h.get("ensemble_members", []):
        rows.append((f"{ARCH.get(m['arch'], m['arch'])} alone (own classifier)", 100 * m["own_classifier_tune_top1"]))
    if dev:
        arch = re.search(r"ImageNet ([\w-]+)", dev.get("backbone_status", ""))
        size = re.findall(r"squash(\d+)", dev.get("preprocess_version", ""))
        rows.append((f"hybrid, frozen ImageNet {arch.group(1) if arch else 'backbone'}"
                     + (f" ({size[0]} px, no fine-tuning)" if size else " (no fine-tuning)"),
                     100 * dev["heads"]["hybrid"]["selected"]["tune_top1"]))
    if cls:
        rows.append(("classical only", 100 * cls["selected"]["tune_top1"]))
    fig, ax = plt.subplots(figsize=(8, 1.2 + 0.32 * len(rows)))
    bars = ax.barh(range(len(rows)), [v for _, v in rows], 0.6, color=SERIES[0])
    for b in bars:
        ax.text(b.get_width() + 0.8, b.get_y() + b.get_height() / 2, f"{b.get_width():.1f}%", va="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(rows)), [n for n, _ in rows], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 105)
    style(ax, "Component ablations: tune top-1 on annotation crops", None, fig_title=True)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Tune top-1 (%)" + ("; (served) = heads the release serves" if served else ""), color=INK2, fontsize=9)
    save(fig, "ablations_tune.png", f"reports/heads_tune_{rc['backbone_tag']}.json, reports/heads_tune_imagenet_frozen.json, reports/classical_tune.json")


def fig_reliability():
    rc = read("artifacts/release_config.json")
    ex = read(f"reports/extra_test_{rc['bundle_id']}.json")
    if not ex:
        return drop("reliability_test.png")
    rl = ex["reliability"]
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    ax.plot([0, 100], [0, 100], color=GRID, linewidth=1.5, linestyle="--")
    ax.annotate("perfect calibration", (62, 58), color=INK2, fontsize=8, rotation=38)
    for i, (key, lab) in enumerate((("raw", "Raw softmax"), ("calibrated", "Temperature-scaled (released)"))):
        bins = [b for b in rl[key]["bins"] if b["count"]]
        ax.plot([100 * b["mean_confidence"] for b in bins], [100 * b["accuracy"] for b in bins], color=SERIES[i], linewidth=2,
                marker="o", markersize=5, label=f"{lab}  ECE {rl[key]['ece']:.3f}")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    style(ax, f"Reliability on {rl['n']} correctly localised test images", "Accuracy in bin (%)")
    ax.set_xlabel("Mean confidence in bin (%)", color=INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="upper left")
    save(fig, "reliability_test.png", f"reports/extra_test_{rc['bundle_id']}.json")


def fig_confusions():
    rc = read("artifacts/release_config.json")
    ex = read(f"reports/extra_test_{rc['bundle_id']}.json")
    if not ex:
        return drop("confusions_test.png")
    cf = ex["confusions"]
    tp = cf["top_pairs"]
    cut = tp[min(10, len(tp)) - 1]["count"] if tp else 0
    top = [r for r in tp if r["count"] >= cut]              # the top 10 plus every pair tied at the cut-off count
    rows = top[::-1]
    kinds = list(dict.fromkeys(r["kind"] for r in top))
    if len(kinds) > 3:      # slots 1-3 are validated for all pairs; slot 4 must not sit next to slot 2
        raise SystemExit(f"{len(kinds)} confusion kinds exceed the 3 all-pairs validated series colours")
    colour = {k: SERIES[i] for i, k in enumerate(kinds)}
    fig, ax = plt.subplots(figsize=(10, 6.2))
    bars = ax.barh(range(len(rows)), [r["count"] for r in rows], 0.6, color=[colour[r["kind"]] for r in rows])
    for b in bars:
        ax.text(b.get_width() + 0.2, b.get_y() + b.get_height() / 2, f"{int(b.get_width())}", va="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(rows)), [f"{r['true']}  →  {r['predicted']}" for r in rows], fontsize=8)
    style(ax, "Most frequent mix-ups on the test split" + (f" (top 10 plus ties at {cut})" if len(top) > 10 else ""),
          None, fig_title=True)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch

    leg = fig.legend(handles=[Patch(color=colour[k], label=k) for k in kinds], frameon=False, fontsize=8, labelcolor=INK,
                     loc="lower center", ncol=len(kinds))
    ax.set_xlabel(f"Test images ({cf['wrong']} wrong top-1 among correctly localised images)", color=INK2, fontsize=9,
                  loc="right")
    save(fig, "confusions_test.png", f"reports/extra_test_{rc['bundle_id']}.json", bottom_extra=0.05, legend=leg)


def _heat(ax, M, vmin, vmax):
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("seq_blue", BLUE_RAMP)
    im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax if vmax > vmin else vmin + 1, aspect="auto")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.set_facecolor(SURFACE)
    ax.figure.set_facecolor(SURFACE)
    return im


def _cell_text(v, vmin, vmax):
    return SURFACE if vmax > vmin and (v - vmin) / (vmax - vmin) > 0.55 else INK


def fig_select_r4():
    """Detector candidate x head end-to-end top-1 on tune (reports/select_r4_tune.json): the r4 selection pass."""
    s = read("reports/select_r4_tune.json")
    if not s:
        return drop("select_r4_tune.png")
    from matplotlib.patches import Rectangle

    dets = list(s["end_to_end_top1"].keys())
    heads = list(s["end_to_end_top1"][dets[0]].keys())
    M = [[s["end_to_end_top1"][d][h]["numerator"] for h in heads] for d in dets]
    dens = {s["end_to_end_top1"][d][h]["denominator"] for d in dets for h in heads}
    if len(dens) != 1:
        raise SystemExit("select_r4_tune.json mixes denominators")
    den = dens.pop()
    vmin, vmax = min(map(min, M)), max(map(max, M))
    rule = s["rule"]
    elig = set(rule.get("eligible_detectors", []))
    negs = s.get("tune_negatives_with_target_box", {})
    fig, ax = plt.subplots(figsize=(10, 1.9 + 0.55 * len(dets)))
    _heat(ax, M, vmin, vmax)
    for i, d in enumerate(dets):
        for j, h in enumerate(heads):
            ax.text(j, i, f"{M[i][j]}", ha="center", va="center", fontsize=8.5, color=_cell_text(M[i][j], vmin, vmax))
    i, j = dets.index(rule["detector"]), heads.index(rule["production_head"])
    ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=SERIES[1], linewidth=2.5))
    ax.set_xticks(range(len(heads)), [h + (" (chosen)" if h == rule["production_head"] else "") for h in heads],
                  rotation=30, ha="right")
    ax.set_yticks(range(len(dets)), [f"{d}: {DET.get(d, d)}\n{negs.get(d, '?')} tune negatives with a target box, "
                                     + ("eligible" if d in elig else "not eligible") for d in dets])
    fig.suptitle(f"r4 selection on the tune split: end-to-end top-1 (correct of {den}) per detector and head",
                 x=0.01, ha="left", color=INK, fontsize=11, fontweight="bold")
    ax.set_xlabel(f"Head (chosen: detector {rule['detector']}, head {rule['production_head']}, family {rule.get('family')}); "
                  "selection set, so optimistic", color=INK2, fontsize=8.5)
    save(fig, "select_r4_tune.png", "reports/select_r4_tune.json")


def fig_open_set():
    """Tune negatives accepted over the (probability t, similarity s) grid of the frozen two-signal reject rule."""
    rc = read("artifacts/release_config.json")
    fz = current_freeze(rc)
    rj = (fz or {}).get("reject") or {}
    if rj.get("similarity_threshold") is None:
        return drop("open_set_tune.png")
    import numpy as np
    from matplotlib.patches import Rectangle

    ts = sorted({r["threshold"] for r in rj["table"]})
    ss = sorted({r["similarity_threshold"] for r in rj["table"]})
    cell = {(r["threshold"], r["similarity_threshold"]): r for r in rj["table"]}
    N = np.array([[cell[(t, s)]["negatives_accepted"] for t in ts] for s in ss], float)
    R = np.array([[cell[(t, s)]["correct_retention"] for t in ts] for s in ss], float)
    tgt = rj.get("correct_retention_target")
    fig, ax = plt.subplots(figsize=(9, 1.8 + 0.45 * len(ss)))
    vmin, vmax = float(N.min()), float(N.max())
    _heat(ax, N, vmin, vmax)
    for i in range(len(ss)):
        for j in range(len(ts)):
            below = tgt is not None and R[i, j] < tgt
            ax.text(j, i, f"{int(N[i, j])}" + (" ×" if below else ""), ha="center", va="center", fontsize=8,
                    color=_cell_text(N[i, j], vmin, vmax))
    ci, cj = ss.index(rj["similarity_threshold"]), ts.index(rj["threshold"])
    ax.add_patch(Rectangle((cj - 0.5, ci - 0.5), 1, 1, fill=False, edgecolor=SERIES[1], linewidth=2.5))
    ax.plot([cj - 0.33], [ci - 0.25], marker="*", markersize=12, color=SERIES[3], markeredgecolor=INK, linestyle="none")
    grid = rj.get("similarity_grid") or {}
    qname = {v: f"quantile {q:g} of correct positives" for v, q in
             zip((grid.get("values") or [])[1:], grid.get("quantiles_of_correct_tune_positives") or [])}
    ax.set_yticks(range(len(ss)), ["none (probability only)" if v == -1.0 else f"{v:.3f}" + (f" ({qname[v]})" if v in qname else "")
                                   for v in ss])
    ax.set_xticks(range(len(ts)), [f"{t:g}" for t in ts])
    ax.set_xlabel("Probability threshold t", color=INK2, fontsize=9)
    ax.set_ylabel("Similarity threshold s", color=INK2, fontsize=9)
    fig.suptitle("Open-set reject rule: tune negatives accepted per (t, s); outlined star = chosen pair", x=0.01, ha="left",
                 color=INK, fontsize=11, fontweight="bold")
    note = (f"× = the pair keeps fewer than {100 * tgt:.0f}% of the correctly classified tune positives (not allowed)"
            if tgt is not None else "no retention target recorded in the freeze")
    fig.text(0.01, 0.045, note, color=INK2, fontsize=7.5)
    save(fig, "open_set_tune.png", "artifacts/production_freeze.json (reject.table)")


def fig_detector_r4():
    """The fine-tuned YOLO11n run's per-epoch validation metrics (its validation split is the tune split)."""
    sel = read("reports/select_r4_tune.json")
    p = ROOT / "reports/training/detector_yolo11n_cars_r4_results.csv"
    sp = ROOT / "reports/training/detector_yolo11n_cars_r4_summary.json"
    if not p.exists() or not sp.exists():
        if sel:
            raise SystemExit(f"missing {_rel(p)} or {_rel(sp)}: copy results.csv and summary.json of "
                             "C:\\semevia\\store\\runs\\detector\\yolo11n_cars_r4 into reports/training/ "
                             "(detector_yolo11n_cars_r4_results.csv, detector_yolo11n_cars_r4_summary.json) first")
        return drop("detector_r4_training.png")
    summ = json.loads(sp.read_text(encoding="utf-8"))
    if sel and sel.get("ft_detector_sha256") and summ.get("best_sha256") != sel["ft_detector_sha256"]:
        raise SystemExit(f"{_rel(sp)} best_sha256 is not the fine-tuned detector of reports/select_r4_tune.json")
    with open(p, encoding="utf-8") as f:
        rows = [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(f)]
    ep = [int(float(r["epoch"])) for r in rows]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, (key, lab) in enumerate((("metrics/mAP50(B)", "mAP50"), ("metrics/mAP50-95(B)", "mAP50-95"))):
        v = [100 * float(r[key]) for r in rows]
        ax.plot(ep, v, color=SERIES[i], linewidth=2, marker="o", markersize=3, label=lab)
        ax.annotate(f"{lab} {v[-1]:.1f}", (ep[-1], v[-1]), xytext=(4, 0), textcoords="offset points", fontsize=8,
                    color=INK, va="center")
    style(ax, "Fine-tuned YOLO11n (one class, car): validation per epoch, val = tune split", "Score (%)")
    ax.set_xlabel("Epoch (best epoch chosen on tune, so optimistic; not comparable with the COCO generic AP)",
                  color=INK2, fontsize=9)
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="lower right")
    save(fig, "detector_r4_training.png", f"{_rel(p)}, {_rel(sp)}")


def main() -> None:
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(OUT), help="output folder (default reports/figures)")
    args = ap.parse_args()
    OUT = Path(args.out_dir).resolve()
    its = iterations()
    print("iterations:", [lab for lab, _, _, _ in its])
    fig_reliability()
    fig_confusions()
    fig_iterations(its)
    fig_training()
    fig_robustness(its)
    fig_threshold()
    fig_negatives()
    fig_ablation()
    fig_select_r4()
    fig_open_set()
    fig_detector_r4()


if __name__ == "__main__":
    main()
