# Team and ownership

Team **T35**, problem statement **PS5** (Computer Vision Hackathon 2026).

| Member | USN | Lane | Presents in the viva |
|---|---|---|---|
| Aniket Kumar | 1RUA24CSE0051 | **A: model, data, evaluation** | Data audit and partitions, classical features, EfficientNet-B0 fine-tuning (r1, r2 and the released r3), heads, hybrid fusion and ablations, freeze and calibration runs, metrics, robustness, failure analysis, optimization |
| C Lakshanaa | 1RUA24CSE0097 | **B: application, deployment, documentation** | Upload and decoding, detector adapter and target rule, web service and UI, Docker image, release manifest, public URL and fallback, demo, README and design documents, ethics and privacy |
| Both | | **Shared: Identity Evidence Passport** | Conformal candidate set, decision states, hierarchy, Evidence Challenge, references |

Each member should be able to give the one-sentence answer for the other lane too; the detailed answers are in
[viva_prep.md](viva_prep.md), and the demo split is in [demo.md](demo.md).

**AI assistance.** An AI coding agent (Claude Code) helped write the implementation and documents under the
team's direction. The team chose the approach, ran the experiments, reviewed the results and is responsible for
explaining every lane. The viewpoint labels and their blind second pass were also made by AI agents
(`reports/viewpoint_labels.csv`, `reports/viewpoint_label_check.json`); no human relabelled them.

## Files per lane

| Area | Lane | Files |
|---|---|---|
| Data manifests, metadata, coordinates | A | `src/data/`, `src/vision/coordinates.py`, `scripts/prepare_data.py`, `scripts/declare_subsets.py`, `configs/data.yaml`, `artifacts/manifests/`, `artifacts/class_metadata.json` |
| Training | A | `src/models/backbone.py`, `src/models/training.py`, `scripts/train.py`, `configs/train.yaml` (r1), `configs/train_v2.yaml` (r2), `configs/train_v3.yaml` (r3, released); the encoder input size travels with the backbone file (`backbone_input_size`, `preprocess_version` in `src/models/backbone.py`) |
| Classical features and proposals | A | `src/vision/features.py`, `src/vision/proposals.py`, `configs/features.yaml` |
| Feature caches, heads, inference | A | `src/models/cache_io.py`, `src/models/heads.py`, `src/models/inference.py`, `scripts/cache_features.py`, `scripts/fit_heads.py`, `configs/heads.yaml` |
| Freeze and calibration runs | A | `scripts/freeze.py`, `scripts/calibrate.py`, `configs/calibration.yaml`, `artifacts/production_freeze.json`, `artifacts/calibration_final.json`, `artifacts/history/` (r1, r2 freezes) |
| Evaluation and report | A | `src/evaluation/`, `scripts/evaluate.py`, `scripts/evaluate_detector.py`, `scripts/evaluate_negatives.py`, `scripts/evaluate_oracle.py` (standard ground-truth-crop protocol), `scripts/analyze_results.py`, `scripts/analyze_extra.py` (bootstrap intervals, confusion pairs, reliability from the saved test predictions), `scripts/crossval_classical.py` (5-fold CV of the classical head on train), `scripts/report_robustness.py`, `scripts/report.py`, `configs/evaluation.yaml`, `reports/`, `eval_P5_T35.md` (generated), `scripts/make_figures.py` and `reports/figures/` |
| Optimization | A | `src/models/export_onnx.py`, `scripts/optimize.py`, `scripts/optimize_head.py` |
| Negative suite | A collects and runs, B documents | `artifacts/negative_manifests/`, `docs/negative_suite.md` |
| Passport (conformal, hierarchy, decision, challenge, references) | Shared, one editor at a time | `src/passport/`, `scripts/build_references.py` |
| Upload decoding, detector adapter | B | `src/vision/decode.py`, `src/models/detector.py` |
| Web service and UI | B | `app/main.py`, `app/static/` (including the one-tap examples in `app/static/examples/`, credits in `app/static/examples/credits.json`), `configs/runtime.yaml`, `docs/api_schema.json` |
| Release bundle and container | B | `src/release.py`, `scripts/promote_bundle.py`, `artifacts/release_manifest.json`, `artifacts/release_config.json`, `Dockerfile`, `compose.yaml`, `requirements-infer.txt`, `scripts/check_container.py`, `.github/workflows/ci.yml` (tests and clean-build container job) |
| Public deployment | B | `scripts/check_release.py`, `scripts/prepare_hf_space.py`, `docs/hosting_lock.md`, `reports/release_acceptance.json`, GitHub Releases `model-v1`, `model-v2` (history) and `model-v3` (r3's files, also used by r3-int8) |
| Demo video | B | `docs/demo.md`, `scripts/record_demo.py` (captioned silent recording; the team adds voice-over) |
| Documentation | B (A reviews the model sections) | `README.md`, `docs/architecture.md`, `docs/design.md`, `docs/timeline.md`, `docs/demo.md`, `docs/viva_prep.md`, `docs/runbook_other_pc.md`, `docs/training_handoff.md`, `docs/report_kit.md`, `NEXT.md`, GitHub issues #1-#5 (open limitations) |
| Tests | Owner of the code under test | `tests/` |

## v2 iteration (r4) work items

Branch `semevia/v2`, kept on the team laptop and not merged or deployed while judging runs. As for r1-r3, these
items were **AI-assisted (Claude Code) under the team's direction**: the team decided to start the iteration and
fixed its rules in `NEXT.md` ("Iteration v2 (r4) decision record") before any r4 result existed; the agent wrote
the code, configs, scripts and documents; the team reviews the results and presents each lane. The lanes below follow the existing split (model work A,
application work B); the team may reassign them.

| Work item | Lane | Files |
|---|---|---|
| Three-member training (ConvNeXt-Base 384 px, EfficientNetV2-S 384 px, DINOv2 ViT-B/14 336 px), downscale and random-erasing augmentations (issue #2), resumable runs | A | `configs/train_v4_convnext_b.yaml`, `configs/train_v4_effv2s.yaml`, `configs/train_v4_dinov2.yaml`, `src/models/backbone.py`, `src/models/training.py`, `reports/training/*_r4_*` |
| Packing the members into one ensemble file | A | `scripts/pack_ensemble.py`, `src/models/backbone.py` |
| Fusion heads (fusion (i) and log-linear pooling (ii), classical-weight variants) | A | `configs/heads_r4.yaml`, `src/models/heads.py`, `scripts/fit_heads.py`, `reports/heads_tune_ckpt_109253a42d72.json` |
| Fine-tuned detector (candidate B) and box refiner (candidate C) | A trains, B owns the runtime adapter | `scripts/prepare_detector_data.py`, `scripts/train_detector.py`, `src/models/detector.py`, `reports/training/detector_yolo11n_cars_r4_*` |
| Tune selection of detector and fusion by the pre-registered rule | A | `scripts/select_r4.py`, `reports/select_r4_tune.json` |
| Open-set similarity signal and its freeze search (issue #1) | Shared, one editor at a time | `src/passport/references.py`, `src/passport/calibration.py`, `scripts/freeze.py`, `tests/test_open_set.py` |
| ONNX FP32 encoder acceptance (issue #5) and INT8 hybrid head | A | `src/models/export_onnx.py`, `scripts/onnx_parity_r4.py`, `scripts/optimize_head.py`, `reports/onnx_parity_r4_ckpt_109253a42d72.json`, `reports/optimization_head_hybrid_ckpt_109253a42d72.json` |
| Pipeline stages B-D (selection to freeze, checks, test run) | A runs, B checks the container steps | `scripts/r4_stage_b.py`, `scripts/r4_stage_c.py`, `scripts/r4_stage_d.py` |
| Container latency rule and local r4 container | B | `scripts/latency_r4.py`, `compose.r4-local.yaml`, `Dockerfile`, `requirements-infer.txt`, `reports/latency_r4_ens_ckpt_109253a42d72_5ec21584b7.json` |
| Grad-CAM `/explain` and all-vehicles mode | Shared (A: `src/passport/gradcam.py`; B: `app/main.py`) | `src/passport/gradcam.py`, `app/main.py` |
| Redesigned UI (themes, motion, heat-map panel, every-car view, batch + CSV, local history, camera, paste) | B | `app/static/`, `tests/test_static_ui.py` |
| r4 support in the generated report and figures | A | `scripts/report.py`, `scripts/make_figures.py`, `scripts/analyze_*.py`, `scripts/compare_runs.py` |
| Hosting plan for r4 (not deployed during judging) | B | `docs/hosting_lock.md` |
| Licences, citation, viva answers and report pointers for r4 | B (A reviews the model sections) | `LICENSE-MODELS.md`, `CITATION.cff`, `docs/viva_prep.md` (section 12), `docs/report_kit.md` |

Issue #4 (viewpoint labels) is not part of this list: it still needs a human review by the team.

## Contracts both lanes rely on

Frozen early and not changed without both members agreeing: the response contract `docs/api_schema.json`,
the class-ID convention (`class_id = original - 1`), the canonical box format (`configs/data.yaml: coordinates`),
the split seed, and artifact naming (`<artifact>_<version>_<sha256[:12]>`).
