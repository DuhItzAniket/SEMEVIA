# SEMEVIA architecture

This document describes how SEMEVIA is built. It was first written for the code on branch
`semevia/implementation` (release r3-int8) and has been extended for branch `semevia/v2` (iteration r4). Every
box in the diagrams below is a real file or function. When a diagram names a function, it is written as
`file.py: function`. No metric values appear here: results are in [eval_P5_T35.md](../eval_P5_T35.md), which
`scripts/report.py` generates from the JSON files in [reports/](../reports/); r4's tune-split numbers are
discussed in [docs/design.md](design.md), section 5.7.

**Release iterations.**

* **r4 (branch `semevia/v2`, not deployed).** Three fine-tuned networks packed into one ensemble file
  (ConvNeXt-Base at 384 px and EfficientNetV2-S at 384 px, both from torchvision ImageNet-1K weights; DINOv2
  ViT-B/14 at 336 px from `facebook/dinov2-base`, Apache-2.0), backbone tag `ckpt_109253a42d72`. The deep and
  hybrid heads are log-linear pooling of the members' own classifiers; the hybrid head's classical weight came out
  0 on tune, so the served hybrid head is the deep head (same file, same sha256 `b30b6bfc...`). The encoder is
  served as ONNX FP32 (`encoder_runtime: onnx_fp32`) and the hybrid head's final layer as ONNX INT8, as in
  r3-int8. The detector is the stock COCO YOLO11n (variant A). New in the app: `POST /explain` (Grad-CAM), an
  all-vehicles mode on `POST /predict`, a nearest-reference similarity on the Passport, and a redesigned page.
  Bundle at the freeze `ens_ckpt_109253a42d72_5ec21584b7`; bundle after the final calibration
  `ens_ckpt_109253a42d72_461a1a1755` (`artifacts/release_manifest.json`); model fingerprint `41ce23d8...`. The
  branch is kept on the team laptop, **not pushed and not merged** while hackathon judging runs. r4 passed its
  pre-registered release rule and its single test run is done; its results are in
  [eval_P5_T35.md](../eval_P5_T35.md) (and the README "How well it works" table), not in this document. The r3-int8 release records were archived in
  [artifacts/history/r3-int8/](../artifacts/history/r3-int8/) by `scripts/r4_stage_b.py`. The r4 changes are
  described in [section 2, "Iteration r4"](#iteration-r4-branch-semeviav2) and marked "r4" elsewhere.
* **r3-int8** is the release served by the live site <https://semevia.web.app> and stays so until the team deploys
  r4 after judging. It is r3 (backbone tag `ckpt_98b1fb55cc6e`, run `effb0_r3`, 320 px) with
  one change: the final logistic layer of the hybrid (production) head is served as a row-wise ONNX INT8 graph
  (onnxruntime `quantize_dynamic`, QInt8 weights). Release bundle `ft_ckpt_98b1fb55cc6e_f3734d4f40`; the bundle
  at the freeze was `ft_ckpt_98b1fb55cc6e_0d835360cc`. The INT8 file `head_hybrid_int8.onnx` is not uploaded
  anywhere. `src/models/head_onnx.py` derives it deterministically from the published `head_hybrid.joblib`, the
  manifest pins its sha256 (`6acf0061...`), and the Docker build rebuilds and checks it (section 6). The encoder
  stays PyTorch FP32 (`precision: fp32`); the deep and classical heads and the fusion transform (scalers, PCA)
  stay scikit-learn FP32. For r3-int8 the tune evaluation, tune negatives, freeze (temperature and reject
  threshold from INT8 logits), calibration run and final calibration were redone, followed by a single test
  run, stress, analysis and the 40 held-out negatives. The ground-truth-crop protocol was not re-run, as
  pre-registered; the result shown in [eval_P5_T35.md](../eval_P5_T35.md) is r3 FP32's
  ([reports/oracle_test_ft_ckpt_98b1fb55cc6e_5d755416fd.json](../reports/oracle_test_ft_ckpt_98b1fb55cc6e_5d755416fd.json)).
  The production mode is hybrid. r3-int8 is what the live container serves.
* **r3** (FP32) is run `effb0_r3` (`configs/train_v3.yaml`: r2's full-network recipe with the encoder input
  raised from 224 px to 320 px, same seed and data), backbone tag `ckpt_98b1fb55cc6e`, bundle
  `ft_ckpt_98b1fb55cc6e_5d755416fd` (the bundle at its freeze was `ft_ckpt_98b1fb55cc6e_f99e386191`). Its model
  files are on GitHub Release `model-v3` (URLs in `artifacts/release_manifest.json`); r3-int8 reuses them.
  Every step from `cache_features.py` onwards in [section 4](#4-offline-training-and-evaluation-pipeline) was
  run for r3: heads, development calibration, a freeze whose reject threshold uses the 40 tune negatives
  (`negatives_used: true` in `artifacts/history/r3/production_freeze.json`), final calibration, a single test
  run, stress, analysis, the 40 held-out negatives and the standard ground-truth-crop protocol
  (`scripts/evaluate_oracle.py`).
  It is superseded. Its freeze, calibration files, release config and manifest are archived in
  [artifacts/history/r3/](../artifacts/history/r3/), and its test reports stay in
  `reports/*_ft_ckpt_98b1fb55cc6e_5d755416fd.*`; they remain valid for r3.
* **r2** (`configs/train_v2.yaml`, run `effb0_r2`, full-network fine-tuning at 224 px, tag `ckpt_4f3584f597d5`,
  bundle `ft_ckpt_4f3584f597d5_9662c2e703`, GitHub Release `model-v2`) was frozen with the tune negatives,
  evaluated once on test and deployed. It is superseded; its freeze, calibration files, release config and
  manifest are archived in [artifacts/history/r2/](../artifacts/history/r2/), and its test reports stay in
  `reports/*_ft_ckpt_4f3584f597d5_9662c2e703.*`.
* **r1** (`configs/train.yaml`, run `effb0_r1`, last-stage fine-tuning at 224 px, tag `ckpt_2339418979e1`, bundle
  `ft_ckpt_2339418979e1_0920511710`, GitHub Release `model-v1`) was frozen, evaluated once on test and deployed
  first. It is superseded. Its files are archived in [artifacts/history/r1/](../artifacts/history/r1/), and its
  test reports stay in `reports/*_ft_ckpt_2339418979e1_0920511710.json`.
* Each later iteration was designed after the earlier test result was known, so each was pre-registered in
  [NEXT.md](../NEXT.md) before its own test run: "Iteration r2 decision record" (r2 replaces r1 whatever its
  result), "Iteration r3 decision record" (r3 replaces r2 only if a tune-split rule is met; otherwise r3 never
  touches test), "Iteration r3-int8 decision record" (committed before any per-image, end-to-end,
  calibration or test INT8 number existed; r3-int8 replaces r3 FP32 whatever its test result once five pipeline
  checks pass, and all five passed) and "Iteration v2 (r4) decision record" (r4 replaces r3-int8 only if a
  three-part release rule passes; it passed). The test split was therefore evaluated end to end once per
  iteration, five times in total (r1, r2, r3, r3-int8, r4; files `reports/e2e_test_*.json`). The
  standard-protocol (ground-truth crop) test run was made three times, for r2 (after its result was known), for
  r3 and for r4 (files `reports/oracle_test_*.json`). The 392-image stress subset was run for five bundles and the
  40 held-out negatives for four (`reports/robustness_stress_test_*.json`, `reports/negatives_test_*.json`). All
  of this is disclosed in the status line of [eval_P5_T35.md](../eval_P5_T35.md), and all five iterations are
  listed under "Model iterations" there. The architecture is the same for r1 to r3-int8; r4's changes are listed
  in section 2, "Iteration r4". r3 differs from r1 and r2 in its
  trained files, reports and the encoder input size, which travels with the backbone file (section 2, "Encoder
  input size"). r3-int8 differs from r3 only in the hybrid head runtime (section 2, "Hybrid head runtime").

The release that a checkout builds is the one named in
[artifacts/release_manifest.json](../artifacts/release_manifest.json) (`bundle_id`) and
[artifacts/release_config.json](../artifacts/release_config.json). On branch `semevia/v2` these files name r4; the
image running on Cloud Run was built from `semevia/implementation` and serves r3-int8. `/readyz` on any instance
shows which bundle it serves.

Contents:

1. [System context](#1-system-context)
2. [Runtime request flow](#2-runtime-request-flow)
3. [Sequence of one upload](#3-sequence-of-one-upload)
4. [Offline training and evaluation pipeline](#4-offline-training-and-evaluation-pipeline)
5. [Data partitions and the freeze guard](#5-data-partitions-and-the-freeze-guard)
6. [Deployment and release](#6-deployment-and-release)
7. [Module map](#7-module-map)
8. [Known architectural limitations](#8-known-architectural-limitations)

---

## 1. System context

```mermaid
flowchart LR
    U["User's browser<br/>app/static/index.html, app.js, style.css"]
    subgraph CR["Google Cloud Run: service semevia, project semevia, asia-south1"]
        C["Container from image semevia:r3-int8<br/>uvicorn app.main:app, 1 worker, port $PORT (8000 if unset)<br/>2 CPUs / 4 GiB, min 1 / max 2 instances,<br/>concurrency 8, timeout 300 s"]
    end
    AR["Artifact Registry<br/>asia-south1-docker.pkg.dev/semevia/semevia/semevia:r3-int8"]
    BLD["Local build: docker compose build<br/>(local fallback: docker compose up on the<br/>team laptop, http://localhost:8000)"]
    GH["GitHub Release model-v*<br/>backbone, heads, reference index<br/>(INT8 hybrid head is derived, not uploaded)"]
    UL["Ultralytics assets release<br/>yolo11n.pt"]
    U -- "HTTPS: GET /, POST /predict,<br/>POST /challenge, GET /request-image<br/>https://semevia.web.app (Firebase Hosting rewrite)<br/>or https://semevia-298534486429.asia-south1.run.app" --> C
    GH -. "build time only:<br/>python -m src.release fetch<br/>SHA256-checked; INT8 head rebuilt<br/>and checked by check-derived" .-> BLD
    UL -. "build time only" .-> BLD
    BLD -. "docker push" .-> AR
    AR -. "gcloud run deploy" .-> C
```

* The diagram shows the live deployment, which serves r3-int8. r4 is not deployed. Its large model files (the
  ensemble backbone, the ONNX encoder, the pooled heads and the reference index) have `"url": null` in the r4
  manifest ("not yet published"), so a clean build from the r4 manifest would run detection only. The local r4
  container check mounts the release folder read-only instead (`compose.r4-local.yaml`, used by
  `scripts/r4_stage_c.py`); it builds the same image tag `semevia:local` as the r3-int8 fallback.
* The browser talks only to the container, through the Cloud Run HTTPS URL. The container never downloads
  anything at run time: `src/release.py` fetches release files during `docker build`, and readiness fails if a
  file is missing or has the wrong SHA256.
* The trained files are not stored in Git. Their URLs and SHA256 hashes are listed in
  `artifacts/release_manifest.json`. The current release (r3-int8) uses the r3 files on GitHub Release
  `model-v3`; the superseded r2 and r1 files stay on `model-v2` and `model-v1`. `calibration_final.json` has no
  URL because it is stored in Git (`"in_git": true`). `head_hybrid_int8.onnx` has no URL either: its manifest
  entry names `derived_from: head_hybrid.joblib` with that file's sha256 and the build recipe, and
  `src/release.py: fetch` rebuilds it from the verified joblib.
* The public app runs on Google Cloud Run at <https://semevia-298534486429.asia-south1.run.app>; Firebase Hosting forwards the short address
  <https://semevia.web.app> to it (`deploy/firebase/firebase.json`, 60-second request limit). It no longer
  depends on the team laptop, and the URL stays the same across redeploys. One minimum instance keeps the models
  loaded. Hosting details, the redeploy steps and the options considered are in
  [docs/hosting_lock.md](hosting_lock.md). Until 2026-11-07 the app was served from the team laptop through a
  Cloudflare quick tunnel; Hugging Face Docker Spaces returned `402 Payment Required`. The local fallback is
  `docker compose up` on the laptop at <http://localhost:8000>.

## 2. Runtime request flow

All of this lives in `app/main.py`. `_run_pipeline` handles `POST /predict` and `_run_challenge` handles
`POST /challenge`. Both run in a thread pool behind `_admit`, which lets one job run at a time
(`server.max_active_jobs: 1`) and allows at most 4 waiting jobs (`server.max_queue: 4`, `configs/runtime.yaml`).
When the queue is full the service answers `503 busy`. In r4, `_run_explain` (`POST /explain`) goes through the
same `_admit` queue. The diagram below is the r3-int8 flow; the r4 changes are drawn in
["Iteration r4"](#iteration-r4-branch-semeviav2) further down.

```mermaid
flowchart TD
    REQ["POST /predict<br/>file + mode classical / deep / hybrid<br/>app/main.py: predict"] --> RDY{"service ready?<br/>size within 10 MB?"}
    RDY -- no --> ERR["typed error envelope<br/>503 not_ready / 413 file_too_large"]
    RDY -- yes --> ADM["_admit: semaphore + queue limit"] --> DEC
    DEC["decode_image<br/>src/vision/decode.py<br/>format allow-list, 25 MP limit, EXIF orientation,<br/>alpha to white, RGB, long edge at most 1600"]
    DEC -- DecodeError --> ERR2["400 / 413 invalid_image with error code"]
    DEC --> DET["VehicleDetector.detect<br/>src/models/detector.py<br/>YOLO11n on CPU, COCO car/bus/truck kept as vehicle"]
    DET --> SEL["select_target<br/>largest box with score at least 0.25"]
    SEL --> MODE{"mode == classical?"}
    MODE -- "yes" --> PROP["propose<br/>src/vision/proposals.py<br/>Canny + contours, no learned detector"]
    MODE -- "deep / hybrid" --> TB["target box = YOLO11n box"]
    PROP --> TB2["target box = top proposal,<br/>or the whole image if none passes"]
    TB --> NOBOX{"target box found?"}
    TB2 --> NOBOX
    NOBOX -- no --> NV["status no_vehicle<br/>make_passport gives detection_failed"]
    NOBOX -- yes --> CROP["expand_box 5% margin + crop_bounds<br/>src/vision/coordinates.py"]
    CROP --> HC["Predictor.classical, i.e. extract_classical<br/>src/vision/features.py<br/>HOG, LBP, HSV, geometry, flags = 1816 values<br/>+ gray / edges / contours views"]
    CROP --> EMB["Predictor.learned<br/>src/models/inference.py + backbone.py<br/>crop squashed to the backbone's input size<br/>EfficientNet-B0 pooled embedding, 1280-d"]
    HC --> HEAD["Predictor.score_features<br/>per-mode joblib head, src/models/heads.py<br/>classical: scaler + logistic regression on 1816<br/>deep: FusionFeatures learned only + LR<br/>hybrid: learned + PCA 64 of handcrafted + LR,<br/>LR served as row-wise ONNX INT8 in r3-int8"]
    EMB --> HEAD
    EMB --> REF["references.query<br/>src/passport/references.py<br/>cosine top 3 of the curated training index"]
    HEAD --> TEMP{"mode == production_mode?"}
    TEMP -- yes --> SMT["softmax z / T<br/>T from the calibration file"]
    TEMP -- no --> SM1["softmax T = 1<br/>uncalibrated comparison mode"]
    SMT --> PASS["make_passport<br/>src/passport/decision.py"]
    SM1 --> PASS2["make_passport with no calibration<br/>gives comparison_only"]
    subgraph PASSPORT["Identity Evidence Passport, production mode only"]
        PASS --> REJ["reject rule: max probability below threshold"]
        PASS --> CS["conformal set: candidate_set, 1 - p_c at most q<br/>src/passport/conformal.py"]
        CS --> HIER["Hierarchy.specificity: make, family, category<br/>src/passport/hierarchy.py"]
        REJ --> DS["decision state: rejected, inadequate,<br/>exact_candidate or ambiguous"]
        HIER --> DS
    end
    DS --> RESP["JSON response semevia.v1<br/>prediction top 5, passport, references,<br/>processing images, provenance, timings"]
    PASS2 --> RESP
    REF --> RESP
    NV --> RESP
    RESP --> STORE["RequestStore.put<br/>in memory, 15-minute expiry, never on disk"]
    STORE -. "GET /request-image/id/name" .-> IMG["display, crop, gray, edges,<br/>contours, challenge cells"]
    STORE -. "POST /challenge with request_id" .-> CH["_run_challenge<br/>run_challenge in src/passport/challenge.py<br/>6 cells, each blurred in turn,<br/>scored by Predictor.score_crops"]
```

Notes on the flow, each checked against the code:

* **Detection always runs.** YOLO11n output is reported in every mode. In classical mode the crop comes from
  the contour proposal, not from YOLO11n, so that path uses no learned model at all. If no contour box passes
  the proposal filters, the app classifies the whole image instead of stopping and says so
  (`classical_proposal.fallback: "whole_image"`). The evaluated classical baseline is unchanged: there a missing
  proposal counts as a failure.
* **One embedding per upload.** `_run_pipeline` calls `Predictor.learned` once whenever an encoder is loaded, also
  in classical mode. The same vector feeds the head (deep and hybrid) and the reference search.
* **Heads.** Each head is a scikit-learn pipeline stored as joblib. Deep and hybrid receive the row
  `[1280 learned | 1816 handcrafted]` (r4: `[3840 learned | 1816 handcrafted]`, see "Iteration r4" below). `FusionFeatures` (`src/models/heads.py`) picks the branches. The hybrid
  handcrafted branch is standardised, reduced by PCA to 64 components and standardised again.
  `canonical_logits` puts the logit columns in class-id order 0..195. In the current release the hybrid head's
  final logistic layer runs as an ONNX INT8 graph instead (see "Hybrid head runtime" below).
* **Temperature and the Passport apply only to the production mode** named in the calibration file. The other
  two modes are shown with plain softmax, and their Passport state is `comparison_only`.
* **Passport precedence** (`src/passport/decision.py`): `detection_failed` -> `comparison_only` -> `rejected` ->
  `inadequate` (empty set, or no shared make) -> `exact_candidate` (one candidate) / `ambiguous`. Rejection does
  not remove labels from the conformal set. These are separate objects. When the state is `rejected` or
  `inadequate`, the top-level `status` becomes `uncertain`.
* **References** come from up to 3 training images per class (`build_index`). They are used only when
  `embedding_version` equals the running encoder's version string. Each item shows the sample key, the class
  name and the cosine similarity. **No thumbnails are shown.** Stanford Cars images are licensed for
  non-commercial research only, so the team decided that references show identifiers, labels and similarity
  only (`reference_thumbnails: false` in `configs/runtime.yaml`, `thumbnail=None` in `app/main.py`).
* **Evidence Challenge** (`src/passport/challenge.py`). The crop is split into 2 x 3 cells. Each variant blurs one
  cell, and all six go through `Predictor.score_crops` for the same mode, which recomputes both branches. The
  result for cell r is `delta_r`, the drop in the logit margin between the top class A and the runner-up B.
  This measures how sensitive the prediction is to hiding that cell. It does not show which car part matters.
  The result is cached on the request record, so repeating the request returns the same answer.
* **Other endpoints.** `GET /healthz` (process alive), `GET /readyz` (assets verified, warm-up done, which modes
  work, plus `encoder_runtime`, `encoder_precision`, `head_runtime`, `head_int8_sha256` and the first 12
  characters of `model_fingerprint`; r4 adds `members`, `features` and `app_version`), `GET /benchmarks` (saved
  test reports for the bundle being served; not per-upload accuracy), `GET /` (the page). Every `/predict`
  response also carries `provenance.head_runtime`. r4 adds `POST /explain` (section 2, "Iteration r4").
* **Page features (r3-int8).** Besides upload and mode choice, the page has a Reset button, a thumbnail of the
  chosen photo, and a "Model comparison" panel. The panel sends the same photo through `POST /predict` once per
  mode (classical, deep, hybrid) and shows each mode's official test results, read from
  `reports/e2e_test_<bundle>.json` through `/benchmarks`. The r4 page is described in section 2, "Iteration r4".
* `cnn_diagnostic` in the response: in r3-int8 always `unavailable` ("optional; not implemented"). In r4 it is
  `{"state": "see explain", "reason": "Grad-CAM heat map on request: POST /explain"}` when recognition is loaded,
  else `unavailable`; the new `explain` object says whether `/explain` can be used for this result.
* **Example row.** The page offers four one-tap examples (Audi R8, Lamborghini Aventador, 2021 Kia EV6,
  motorcycle), Wikimedia Commons photos served as static files from `app/static/examples/`, with source,
  author and licence in [app/static/examples/credits.json](../app/static/examples/credits.json). They go
  through the same `POST /predict` path as any upload.

### Encoder input size

r1 and r2 run the encoder at 224 px; r3 and r3-int8 run it at 320 px; r4 runs its three members at 384, 384 and
336 px (one size per member, stored per member in the ensemble file and read by
`src/models/backbone.py: encoder_sizes`; the r4 `preprocess_version` joins the three strings with `+`). The size is
not a runtime setting: it travels with the backbone file. `scripts/promote_bundle.py` writes `input_size` into a released backbone whose training
config is not 224 (224 bundles stay byte-identical to the earlier releases), and
`src/models/backbone.py: backbone_input_size` reads it back (released file, else the training checkpoint's
config, else 224). `Predictor` (`src/models/inference.py`), `scripts/cache_features.py`, `scripts/optimize.py`
and `src/models/export_onnx.py` all take the size from there, and `crop_to_tensor` squashes the crop to it.
`preprocess_version(size)` puts the size into the version string (`crop_squash<size>_bilinear_imagenetnorm_v1`),
which is part of the feature-cache sidecars (`src/models/cache_io.py`) and of the app's `encoder_version`, so a
cache or reference index made at another size is refused. This is tested in `tests/test_input_size.py`.

### Hybrid head runtime

The hybrid head runtime is `sklearn` or `onnx_int8` (`src/models/head_onnx.py: RUNTIMES`). `configs/runtime.yaml`
defaults to `sklearn`; `artifacts/release_config.json` sets `hybrid_head_runtime: onnx_int8` for r3-int8.

* **What is INT8.** Only the final logistic layer of the hybrid head. `head_onnx.py` copies its coefficients into
  an ONNX MatMul+Add graph (columns in class-id order 0..195) and quantises it with onnxruntime
  `quantize_dynamic` (QInt8 weights, MatMulInteger). The fusion transform before it (scalers and PCA) stays the
  scikit-learn FP32 one from `head_hybrid.joblib`. The encoder, the detector and the deep and classical heads are
  unchanged.
* **Row-wise scoring.** Dynamic quantisation picks one activation scale per input tensor, so the graph is always
  run one image row at a time. Each image's logits then depend only on that image's features, not on the batch.
* **Deterministic build.** The same joblib gives a byte-identical file, so the manifest pins it by sha256 without
  a separate upload. `python -m src.release fetch` rebuilds it, and `python -m src.release check-derived`
  regenerates it into a temporary file and fails if the bytes differ from the manifest.
* **Wiring.** `Predictor` (`src/models/inference.py`) opens the INT8 graph when `hybrid_head_runtime` is
  `onnx_int8`, and refuses to start without the hybrid joblib and the INT8 file. Prediction rows of
  `scripts/evaluate.py` record the head runtime; `scripts/freeze.py` and `scripts/calibrate.py --final` refuse
  rows made with another runtime (`src/passport/calibration.py: check_rows_runtime`; see section 5).
* **Parity checks.** `tests/test_head_int8.py` compares the INT8 head with the scikit-learn head on real tune
  crops. `scripts/int8_parity_host.py` and `scripts/int8_parity_container.py` compare the host and the container
  on the same fused features of tune crops, computed once on the host
  ([reports/int8_container_parity.json](../reports/int8_container_parity.json)), because INT8 results depend on
  the CPU instruction set.

### Start-up and readiness

```mermaid
flowchart LR
    L["lifespan -> _load_models"] --> M["src/release.py:<br/>load_manifest + verify"]
    M -- "required asset missing or<br/>any checksum mismatch" --> NR["/readyz 503 with reasons"]
    M -- ok --> D["VehicleDetector + warm-up inference"]
    D --> R["_load_recognition"]
    R --> R1{"backbone, heads and calibration<br/>present and verified?"}
    R1 -- no --> DO["detection-only service<br/>recognition_reason explains why"]
    R1 -- yes --> R2{"calibration head_sha256 ==<br/>production head SHA256?"}
    R2 -- no --> DO
    R2 -- yes --> R2b{"calibration head runtime, head_int8_sha256<br/>and model fingerprint match<br/>the configured release?"}
    R2b -- no --> DO
    R2b -- yes --> R3["Predictor + warm-up of every mode<br/>ConformalQuantile, Hierarchy.load<br/>(r4, ONNX encoder: also load the PyTorch<br/>encoder for Grad-CAM)"]
    R3 --> R4{"reference index present and<br/>embedding_version matches?"}
    R4 -- yes --> OK["ready, references on"]
    R4 -- no --> R5{"r4: calibration records<br/>a similarity_threshold?"}
    R5 -- no --> OK2["ready, references off with reason"]
    R5 -- yes --> DO2["recognition off (fail closed):<br/>the open-set rule needs the index"]
```

The detector is built by `src/models/detector.py: detector_from_config` from `src/release.py: detector_config`
(`configs/runtime.yaml` `detector`, overridden by the release config's `detector` block in r4; see section 2,
"Iteration r4"), and warmed up before recognition loads.

`src/release.py: recognition_config` reads `configs/runtime.yaml` and then applies the overrides in
`artifacts/release_config.json`, which `scripts/promote_bundle.py` writes. These overrides set the backbone
file, its tag and status text, the calibration file, the precision (`precision` is the encoder's precision) and
the hybrid head runtime. The encoder runs in PyTorch unless `encoder_runtime` (or the `SEMEVIA_ENCODER_RUNTIME`
environment variable) is `onnx_fp32` and the ONNX file is in the build. r3-int8 uses `torch` with
`precision: fp32` for the encoder and `hybrid_head_runtime: onnx_int8` for the hybrid head; r4 uses
`encoder_runtime: onnx_fp32` with the same head runtime. When the head runtime is `onnx_int8`,
`head_hybrid_int8.onnx` is a required file for recognition. r4 adds `feature_name` and `members` to the
overridable keys (`src/release.py: OVERRIDABLE`; `encoder_runtime` was already one). The encoder input size is not among the
overrides; it is read from the backbone file (see "Encoder input size" above).

### Iteration r4 (branch semevia/v2)

This subsection lists what r4 changes in the runtime. Everything not named here (decoding, target rule, crop
margin, classical features, Passport precedence, conformal set, Evidence Challenge, references policy,
admission control) is unchanged from r3-int8.

```mermaid
flowchart TD
    CROP["crop (5% margin)"] --> PRE["Encoder.inputs / Predictor.learned<br/>one normalised batch per input size:<br/>384 px and 336 px"]
    PRE --> ONNX["encoder_fp32.onnx<br/>inputs input0, input1, input2<br/>output embedding"]
    ONNX --> EMB["joined embedding 3840-d<br/>ConvNeXt-Base 1024 | EfficientNetV2-S 1280 |<br/>DINOv2 ViT-B/14 1536"]
    CROP --> HC["extract_classical<br/>1816 handcrafted values"]
    EMB --> HEAD["pooled head (PoolFeatures + linear)<br/>z = mean_k (W_k e_k + b_k) / T_k<br/>hybrid: final layer as ONNX INT8"]
    HC --> HEAD
    HEAD --> PASS["softmax z / T, make_passport"]
    EMB --> NOV["_apply_novelty<br/>max cosine to the 588 references<br/>vs frozen similarity_threshold"]
    PASS --> NOV
    NOV --> RESP["response: passport with<br/>nearest_reference_similarity, similarity_threshold"]
    RESP -. "all_vehicles=1" .-> VEH["_identify_vehicles<br/>every box with score >= 0.25,<br/>de-duplicated, at most 6"]
    RESP -. "POST /explain" .-> XP["_run_explain<br/>Grad-CAM on the PyTorch members"]
```

**Ensemble file.** `scripts/pack_ensemble.py` calls `src/models/backbone.py: make_ensemble_file`, which packs the
members' `best_finetuned.pt` checkpoints into one file with `format: "semevia.ensemble.v1"`. Each member entry
holds its architecture, input size, run name, number of classes, weights, the sha256 of its source checkpoint,
its best fine-tuned tune top-1 and its completed fine-tuning epochs; a member with no completed fine-tuning epoch
is refused. Member order is the order given on the command line (ConvNeXt-Base, EfficientNetV2-S, DINOv2), and it
fixes the order of the joined embedding. The release copy is
`artifacts/store/release/backbone_ckpt_109253a42d72.pth`; its manifest entry lists the three source checkpoint
hashes. Heads, caches, the bundle id and the fingerprint treat this file as one backbone file, exactly like the
single EfficientNet-B0 file of r1 to r3.

**Encoder object.** `src/models/backbone.py: load_encoder` returns an `Encoder` for every backbone kind
(`imagenet_frozen`, a training checkpoint, a released single-backbone file, or an ensemble file). An `Encoder`
holds a list of `(network, input_size)` pairs in eval mode with `requires_grad_(False)`, plus the member names.
`inputs` builds one normalised batch per distinct input size (the two 384 px members share one), `embed`
concatenates the members' pooled embeddings in member order, `dims` gives each member's width (1024, 1280, 1536;
`EMBED_DIMS`), and `member_classifiers` returns each member's own 196-class linear layer `(W, b)`. ConvNeXt-Base
and EfficientNetV2-S are torchvision models; DINOv2 is rebuilt from a fixed copy of the `facebook/dinov2-base`
architecture (`DINOV2_BASE`), so a checkpoint loads without the Hugging Face hub, and its embedding is
`[CLS token, mean of patch tokens]`. All v2 networks use the `Net` layout (`features` -> pooled embedding,
`classifier` = dropout + linear); EfficientNet-B0 keeps its torchvision layout so r1 to r3 files still load.

**ONNX encoder graph.** `src/models/export_onnx.py: export` wraps the members in one module and exports it with
opset 17: a single-backbone file keeps one input named `input` (the r1 to r3 layout), an ensemble gets one input
per member named `input0`, `input1`, `input2` in member order (sizes 384, 384, 336, recorded in
`artifacts/store/release/encoder_fp32.json`), and one output `embedding` holding the joined vector. The batch axis
is dynamic. The export is refused unless ONNX Runtime reproduces the PyTorch embedding on a seeded random batch
within the tolerance (1e-4 for one backbone, 1e-3 for an ensemble). r4 also ran the pre-registered acceptance on
the 815 tune annotation crops (`scripts/onnx_parity_r4.py`, rule: maximum absolute embedding difference at most
1e-3 and identical argmax for every served head; result in `reports/onnx_parity_r4_ckpt_109253a42d72.json`).
`Predictor.learned` feeds the ONNX inputs by name in member order and builds each size's batch once. Because the
export passed the parity gate, the ONNX encoder shares the PyTorch encoder's embedding version
(`src/passport/references.py: reference_version`), so the same reference index serves both runtimes.

**Fusion heads.** `src/models/heads.py` has two families, both scikit-learn pipelines whose last step is a
logistic layer, so the INT8 path, `canonical_logits`, temperature, Passport and Grad-CAM code treat them alike:

* (i) `FusionFeatures` + fitted logistic regression on `[3840 learned | 1816 handcrafted]`; `n_learned` is now a
  parameter (1280 for r1 to r3, 3840 for r4; pickles made before r4 fall back to the class default 1280).
* (ii) `pooled_head`: log-linear pooling of the members' own classifiers,
  `z = mean_k (W_k e_k + b_k) / T_k`, with each `T_k` fitted on tune, optionally `+ w * classical logits`. It
  is built with fixed (not fitted) coefficients: `PoolFeatures` passes the 3840 embedding through (and, when
  `w > 0`, standardises the 1816 handcrafted values with the classical head's own scaler), and a
  `LogisticRegression` object carries the stacked coefficients. `configs/heads_r4.yaml` lists the weights
  `w` in {0, 0.05, 0.1, 0.2}; `w = 0` is `deep_pool`, the others `hybrid_pool_w<w>`.

`scripts/select_r4.py` chose family (ii) and `w = 0` on tune (rule in `NEXT.md`, "Iteration v2 (r4) decision
record"; numbers in [docs/design.md](design.md), section 5.7). With `w = 0` the hybrid head has no classical
input, so `hybrid_pool_w0` and `deep_pool` are byte-identical (same sha256 in the manifest), and the app's hybrid
mode gives the same answer as deep. The hybrid mode still computes the handcrafted features (they are part of
the input row and of the processing views), the classical mode and its contour proposal are unchanged, and the
release config names the served heads (`served_heads: {"deep": "deep_pool", "hybrid": "hybrid_pool_w0"}`).

**Detector variants and the release-config `detector` block.** r4 pre-registered three detectors:
(A) stock COCO YOLO11n, as in r1 to r3-int8; (B) YOLO11n fine-tuned as a single-class car detector on the
train-split Stanford boxes (`scripts/prepare_detector_data.py`, `scripts/train_detector.py`, validation on
tune); (C) the COCO detector as the vehicle gate, with each COCO vehicle candidate keeping its class and score but
taking the box of the fine-tuned detector's highest-scoring box with IoU >= 0.5 to it
(`src/models/detector.py: refine_candidates`; else the COCO box). `scripts/promote_bundle.py --detector-variant
{A,B,C}` writes the choice into `artifacts/release_config.json` as a `detector` block that
`src/release.py: detector_config` merges over `configs/runtime.yaml`: A writes no block, B writes
`{"weights": "artifacts/store/release/yolo11n_cars_r4.pt", "vehicle_coco_classes": {0: "car"}}`, C writes
`{"refine_weights": "artifacts/store/release/yolo11n_cars_r4.pt"}`. The variant is therefore part of the bundle:
editing `runtime.yaml` alone cannot switch it. `detector_from_config` looks every configured detector file up in
the release manifest for its checksum and refuses a file that is not listed. With C, `detector_version` becomes
`yolo11n:<sha12>+box:<sha12>`. The rule kept A, so the r4 release config has no `detector` block and the
fine-tuned detector is not in the r4 manifest.

**Fingerprint additions.** `src/passport/calibration.py: model_fingerprint` gained two optional payload keys,
each present only when used, so every r1 to r3-int8 fingerprint is unchanged (`tests/test_open_set.py`):
`detector` (`detector_descriptor`: weights file name, refiner file name, COCO class ids; omitted for the stock
`yolo11n.pt` with classes 2, 5, 7 and no refiner) and `reference_index` (name and sha256 of
`reference_index.npz`), added when the freeze or calibration record carries a `similarity_threshold`
(`record_open_set`). For r4, `detector` is absent (variant A) and `reference_index` is present, because the freeze
recorded a similarity threshold (see the next paragraph). The `.pth` ensemble file and the ONNX encoder
(`encoder_runtime: onnx_fp32`) were already covered by the earlier payload.

**Open-set rule.** r4 adds a second reject signal (GitHub issue #1): the cosine similarity of the request
embedding to its nearest entry in the curated training-reference index (`src/passport/references.py:
max_similarity`). `scripts/freeze.py --open-set` chooses the pair (probability threshold, similarity threshold)
with `choose_open_set`: the similarity grid is "no similarity rule" (stored as `-1.0`) plus six fixed quantiles
of the correctly classified tune positives' similarities (`SIM_QUANTILES`); among pairs that keep at least 95% of
the correctly classified tune positives, it takes the one that accepts the fewest tune negatives (ties: higher
retention, then lower thresholds). The r4 freeze chose probability threshold `0.4` and similarity threshold
`-1.0`, that is, **no similarity rule** (`artifacts/production_freeze.json`, `artifacts/calibration_final.json`,
`reject`). At runtime `app/main.py: _apply_novelty` runs after `make_passport`: whenever the reference index is
loaded and an embedding exists, it writes `nearest_reference_similarity` and `similarity_threshold` into the
Passport (all modes); in the production mode only, if a threshold exists and the similarity is below it (or
cannot be computed), it sets `decision_state` to `rejected`, clears `accepted_identity` and appends the reason
code `far_from_training_references`. Since cosine similarity is never below `-1.0`, with the r4 freeze this can
happen only when the similarity cannot be computed (zero or non-finite embedding). Because a threshold is recorded,
`_load_recognition` turns recognition off when the reference index is missing or built for another encoder
(fail closed), and the index is in the fingerprint.

**Grad-CAM (`POST /explain`).** `app/main.py: _run_explain` reads the request record (crop, mode and the top
probability class), and `src/passport/gradcam.py` computes the map. It is head-agnostic: for any SEMEVIA head
that is affine in the learned embedding (`FusionFeatures` or `PoolFeatures` followed by a linear layer),
`learned_gradient` gives the exact constant gradient `g = dz_c / de` of the class logit and the centring vector
`c` (the learned scaler's mean for family (i), zero for the pooled head), so that the learned branch contributes
`g . (e - c)` to the logit. For each member, the surrogate `g_k . (e_k - c_k)` is back-propagated to one map:
the last spatial feature map for the CNNs (output of `features[0]` for ConvNeXt-Base and EfficientNetV2-S,
`features` for EfficientNet-B0), and the token map entering the last transformer block for DINOv2 (so both the
CLS half and the patch-mean half of its embedding are mapped). Gradients are taken only with respect to that map,
never the weights. The member map is `ReLU(sum_c alpha_c A_c)` with `alpha` the mean spatial gradient per
channel, scaled to [0, 1] and resized to the crop. The member maps are averaged with weights equal to each
member's share of the positive evidence `max(g_k . (e_k - c_k), 0)` (equal weights if no member has positive
evidence; `share_definition` says which). `overlay` colours the map with a Turbo-like ramp and leaves responses
below 0.15 transparent; the blended crop (`heat_overlay.jpg`) and the RGBA layer (`heat.png`) are stored on the
request record and served by `/request-image`. Handcrafted features are treated as constants (no spatial
gradient); the Evidence Challenge measures them instead. Grad-CAM needs the PyTorch networks: with the ONNX
encoder runtime, `_load_recognition` loads the PyTorch ensemble from the verified backbone file at start-up, so
both encoders are in memory once the service is ready. The result is cached on the request record. Classical
mode, a request with no target, or an expired request get `unavailable` (409) or `expired` (404).

**All-vehicles mode (`all_vehicles` form field).** In deep or hybrid mode with a detected target,
`app/main.py: _identify_vehicles` identifies every other vehicle box too. De-duplication: candidates with score
at least the target threshold (0.25) are ranked by box area (largest first, ties by index), the primary target is
moved to the front, and a box is kept only if its IoU with every box already kept is below 0.6. This handles
the detector running NMS per COCO class, so one car can come back as both `car` and `truck`. The first
`MAX_VEHICLES` (6) kept boxes are re-sorted by area. Each non-primary box is cropped with the same 5% margin and
scored in one batch with the same encoder, head and runtime; the primary target's probabilities and embedding are
reused, not recomputed. Each vehicle gets its own Passport (temperature and calibration only in the production
mode) and the same `_apply_novelty` step. The response lists them in `vehicles` with `crop_url` pointing at
`vehicle_<index>.jpg`; when the mode is classical or there is no target, `vehicles_state` is
`not_available_for_this_result` (`not_requested` when the field was not sent). The main Passport, Challenge and
heat map still describe the primary target only.

**Page (r4).** `app/static/index.html`, `app.js` and `style.css` were redesigned. Light and dark themes follow
the system setting and can be switched (the choice is kept in `localStorage`); motion is reduced when the browser
asks for it (`prefers-reduced-motion`). Intake: a single-photo tab and a Batch tab (photos analysed one at a time,
each row opens its full report, Export CSV with formula-injection neutralised), drag and drop, paste from the
clipboard, and a camera dialog (`getUserMedia`, shown only when the browser supports it). Results: a verdict
banner, the detection figure, prediction, Passport (with the novelty reason when it applies), references, an
"All cars in this photo" panel (shown when `vehicles` is present; selecting a car highlights its box), the
"Where the model looked" heat-map panel (`POST /explain`; heat opacity and before/after wipe sliders; per-network
share bars), the Evidence Challenge, classical processing views, the model comparison and the reproducibility
record. A history drawer keeps the last 20 results in this browser only (small thumbnail and answer, never the
full photo). The page reads `members` and `features` from `/readyz` to describe the model and to show the
all-vehicles switch. `tests/test_static_ui.py` checks that every element id used by `app.js` exists and that the
page loads no external assets.

## 3. Sequence of one upload

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant B as Browser (app.js)
    participant T as Cloud Run front end (HTTPS)
    participant A as FastAPI app/main.py
    participant P as _run_pipeline (thread pool)
    participant Det as VehicleDetector
    participant Pr as Predictor
    participant Ps as make_passport
    participant S as RequestStore (memory)

    User->>B: choose photo and mode
    B->>T: POST /predict (multipart: file, mode)
    T->>A: forward
    A->>A: request_id, ready check, size check
    A->>P: _admit (1 active, queue at most 4)
    P->>P: decode_image
    P->>Det: detect(rgb), then select_target
    opt mode = classical
        P->>P: propose(rgb) (contour proposal gives the box)
    end
    P->>P: expand_box + crop
    P->>Pr: learned([crop]) (1280-d)
    P->>Pr: classical([crop]) (1816 + views)
    P->>Pr: score_features(mode) (196 logits)
    P->>P: references.query (top 3, cosine)
    P->>P: softmax (temperature only in production mode)
    P->>Ps: probabilities, calibration, conformal quantile, reject threshold
    Ps-->>P: decision state, candidate set, specificity
    P->>S: put(request_id, images, crop, logits, A and B)
    P-->>A: JSON semevia.v1
    A-->>B: 200 (status ok / uncertain / no_vehicle)
    B->>A: GET /request-image/{id}/{name} (crop, edges, ...)
    A->>S: get
    S-->>B: image bytes (Cache-Control no-store)
    opt user runs the Evidence Challenge
        B->>A: POST /challenge {request_id}
        A->>S: get record (404 if expired)
        A->>Pr: score_crops(mode, 6 blurred variants)
        Pr-->>A: 6 x 196 logits
        A-->>B: 200 cells with delta, new top-1, summary
    end
    opt r4: user asks for the heat map
        B->>A: POST /explain {request_id}
        A->>S: get record (404 if expired)
        A->>A: learned_gradient + gradcam on the PyTorch members
        A->>S: store heat_overlay.jpg, heat.png
        A-->>B: 200 class, members with share, overlay_url, heat_url
    end
```

In r4 the sequence is the same, with three differences: `learned([crop])` returns the 3840-d ensemble embedding
from the ONNX graph, `_apply_novelty` runs after `make_passport`, and with `all_vehicles=1` (deep or hybrid) the
pipeline also crops and scores the other vehicle boxes before the response is built (`_identify_vehicles`).

## 4. Offline training and evaluation pipeline

The scripts run in this order. Each one reads and writes versioned files: manifests carry a SHA256, caches
carry a sidecar that `src/models/cache_io.py: load_cache` checks, and reports carry the bundle id. Colours show
which data a step may read.

```mermaid
flowchart TD
    classDef dev fill:#e3f2fd,stroke:#1565c0,color:#000
    classDef freeze fill:#fff3e0,stroke:#ef6c00,color:#000
    classDef held fill:#fce4ec,stroke:#ad1457,color:#000
    classDef rep fill:#eeeeee,stroke:#616161,color:#000

    S1["1 prepare_data.py<br/>audit + frozen split manifests"]:::dev
    S2["2 declare_subsets.py<br/>stress and viewpoint keys only"]:::dev
    S3["3 train.py<br/>EfficientNet-B0 fine-tuning, GPU PC"]:::dev
    S4["4 cache_features.py<br/>classical + learned caches, annotation crops"]:::dev
    S5["5 fit_heads.py<br/>classical, deep, hybrid, ablations"]:::dev
    S6["6 calibrate.py --development<br/>dev temperature / threshold / quantile"]:::dev
    S7["7 build_references.py<br/>curated training index"]:::dev
    S9["9 optimize.py / optimize_head.py<br/>ONNX FP32 and INT8 trials;<br/>INT8 head sidecar"]:::dev
    S8["8 promote_bundle.py --hybrid-head ...<br/>release folder + manifest + release_config"]:::dev
    S10["10 evaluate.py --partition tune<br/>end-to-end on tune"]:::dev
    S11["11 evaluate_negatives.py --partition tune<br/>40 tune negatives"]:::dev
    S12["12 freeze.py --negatives ...<br/>production_freeze.json + model fingerprint"]:::freeze
    S13["13 evaluate.py --partition calibration"]:::held
    S14["14 calibrate.py --final<br/>calibration_final.json"]:::held
    S15["15 promote_bundle.py --hybrid-head ...<br/>--calibration artifacts/calibration_final.json"]:::freeze
    S16["16 evaluate.py --partition test --confirm-frozen<br/>+ --subset stress_test --condition x 7"]:::held
    S17["17 report_robustness.py --subset stress_test"]:::rep
    S18["18 analyze_results.py --partition test<br/>viewpoints + rule-based failures"]:::held
    S19["19 evaluate_negatives.py --partition test<br/>40 held-out negatives"]:::held
    S19b["19b evaluate_oracle.py --partition test --confirm-frozen<br/>standard protocol: ground-truth crop<br/>(r2, r3 and r4)"]:::held
    S20["20 report.py --team-id T35<br/>writes eval_P5_T35.md"]:::rep

    S1 --> S2 --> S3 --> S4 --> S5 --> S6 --> S7 --> S9 --> S8 --> S10 --> S11 --> S12
    S12 --> S13 --> S14 --> S15 --> S16 --> S17 --> S18 --> S19 --> S19b --> S20
```

Blue: train and tune only. Orange: freeze / promotion (writes no new predictions). Pink: held-out data,
locked until the freeze. Grey: reads reports only. Step 9 runs before step 8 because `promote_bundle.py
--hybrid-head onnx_int8` checks the sidecar that `optimize_head.py` writes.

The r3-int8 promotions were `scripts/promote_bundle.py --backbone <ckpt> --hybrid-head onnx_int8 --calibration
artifacts\development_calibration.json` (step 8), then, after the freeze and the final calibration,
`scripts/promote_bundle.py --backbone <ckpt> --hybrid-head onnx_int8 --calibration artifacts\calibration_final.json`
(step 15). `--hybrid-head {sklearn,onnx_int8}` is required on every promotion.

| # | Script | What it does | Data it may read | Main outputs |
|---|---|---|---|---|
| 1 | `scripts/prepare_data.py` | Checks published checksums, decodes every image, audits boxes and duplicates, assigns partitions (`src/data/manifest.py: assign_partitions`), fails if partitions overlap | all raw Stanford Cars files (audit only) | `artifacts/manifests/*_m1.csv`, `manifest_index.json`, `artifacts/class_metadata.json`, `reports/data_audit.json` |
| 2 | `scripts/declare_subsets.py` | Fixes stress and viewpoint subsets by seed. No model output is read | manifest keys and labels of test and tune | `stress_test_m1.csv` (392 = 2 per class), `stress_tune_m1.csv`, `viewpoint_test_m1.csv` (60), `subsets_index.json` |
| 3 | `scripts/train.py` -> `src/models/training.py: run` | Head stage, then a fine-tuning stage. r1 unfreezes `features.7`/`features.8`. r2 unfreezes all of `features` with a cosine LR and label smoothing. r3 is r2's recipe at `input_size: 320` | train (fitting), tune (model selection, early stopping) | `runs/<run>/best_finetuned.pt` in the artifact store, `reports/training/*` |
| 4 | `scripts/cache_features.py` | 1816-d classical and 1280-d learned features on annotation crops, tagged `ckpt_<sha12>`; the encoder input size comes from the backbone file | train, tune | feature caches in the artifact store |
| 5 | `scripts/fit_heads.py` | Logistic-regression heads. C is chosen from a fixed grid by tune top-1. Scalers and PCA are fit on train rows only | train, tune | head joblibs, `reports/classical_tune.json`, `reports/heads_tune_<tag>.json` |
| 6 | `scripts/calibrate.py --development` | Development temperature, threshold and quantile from tune predictions | tune | `artifacts/development_calibration.json` (`kind: development`) |
| 7 | `scripts/build_references.py` | 3 training images per class nearest the class centroid. `validate_index` refuses any tune, calibration or test key | train (index), tune (retrieval diagnostic) | `artifacts/store/release/reference_index.npz/.json`, `reports/references_tune_<tag>.json` |
| 8 | `scripts/promote_bundle.py --hybrid-head {sklearn,onnx_int8}` | Copies backbone and heads into the release folder (head hashes checked against the reports), writes the manifest and `release_config.json`. With `onnx_int8` it builds `head_hybrid_int8.onnx` from the hybrid joblib, checks it against the `optimize_head.py` sidecar and records it in the manifest as a derived asset | none (model files only) | `artifacts/release_manifest.json`, `artifacts/release_config.json` |
| 9 | `scripts/optimize.py`, `scripts/optimize_head.py` | ONNX FP32 parity; static and dynamic INT8 encoder; INT8 linear head, scored row by row. A variant is kept only if the tune top-1 drop is at most 1.0 point. Runs before step 8 | train (128 INT8 calibration crops), tune | `reports/optimization_<tag>.json`, `reports/optimization_head_hybrid_<tag>.json` (row-wise; the earlier batch-wise values are kept under `superseded_batchwise`), sidecar `<store>/optimized/head_hybrid_<tag>_int8.json` |
| 10 | `scripts/evaluate.py --partition tune` | Whole deployed pipeline on tune: detection, crop, all three heads | tune | `reports/e2e_tune_<bundle>.json`, predictions JSONL |
| 11 | `scripts/evaluate_negatives.py --partition tune` | Unsupported images through the deployed pipeline | `artifacts/negative_manifests/negatives_tune.csv` (40) | `reports/negatives_tune_<bundle>.json` |
| 12 | `scripts/freeze.py --mode <mode> --negatives ...` | Fits the temperature on matched-primary tune rows and picks the reject threshold (`src/passport/calibration.py: choose_reject_threshold`). Records the model fingerprint | tune predictions, tune negatives | `artifacts/production_freeze.json` |
| 13 | `scripts/evaluate.py --partition calibration` | Frozen pipeline on the untouched calibration partition | calibration (locked until step 12) | calibration predictions JSONL |
| 14 | `scripts/calibrate.py --final` | Conformal quantile from every calibration input. A detection failure gets the uniform fallback score 1 - 1/196 | calibration predictions | `artifacts/calibration_final.json` (`kind: final`) |
| 15 | `scripts/promote_bundle.py --hybrid-head <runtime> --calibration artifacts/calibration_final.json` | Re-promotes with the final calibration (same head runtime as step 8). The model fingerprint stays the same because calibration files are not part of it | none | new `bundle_id` in the manifest |
| 16 | `scripts/evaluate.py --partition test --resume --confirm-frozen`, then `--subset stress_test --condition <c>` for the 7 conditions in `configs/evaluation.yaml` | Single official test run and stress runs | test (8,041), stress_test (392) | `reports/e2e_test_<bundle>.json`, `reports/e2e_stress_test_<c>_<bundle>.json` |
| 17 | `scripts/report_robustness.py --subset stress_test` | Compares each condition with clean on the same images | reports only | `reports/robustness_stress_test_<bundle>.json/.md` |
| 18 | `scripts/analyze_results.py --partition test` | Viewpoint subgroups (60 labelled photos) and rule-based failure cases with an annotation-crop check | test predictions, `reports/viewpoint_labels.csv`, failure images | `reports/analysis_test_<bundle>.json` |
| 19 | `scripts/evaluate_negatives.py --partition test` | Held-out unsupported images | `negatives_test.csv` (40; locked until a freeze file exists) | `reports/negatives_test_<bundle>.json` |
| 19b | `scripts/evaluate_oracle.py --partition test --confirm-frozen` | Standard Stanford Cars protocol: the frozen encoder and heads classify the ground-truth box crop (same 5% margin, no detector), so the result is comparable with published numbers. Refuses to run unless the release matches the freeze; nothing is selected from it. Run for r2, r3 and r4; not re-run for r3-int8, as pre-registered | test (after the freeze) | `reports/oracle_test_<bundle>.json` |
| 19c | `scripts/compare_runs.py --a <r3 bundle> --b <r3-int8 bundle>`, `scripts/analyze_resolution.py` | Per-image comparison of two saved test prediction files (INT8 vs FP32 hybrid head; the unchanged deep head gives the run-to-run floor), and accuracy by native car-box width and by natural occlusion. No model run, no new test run | saved test predictions, `reports/viewpoint_labels.csv` | `reports/int8_vs_fp32_test_<bundle>.json`, `reports/resolution_test_<bundle>.json` |
| 20 | `scripts/report.py --team-id T35 --usns ... [--readme]` | Builds the evaluation file. Reports are chosen by bundle id and backbone tag, never by "latest file". It lists earlier releases archived under `artifacts/history/*/` (r1, r2, r3 and r3-int8) | reports and artifacts only | `eval_P5_T35.md` (with `--readme`, also a README block between `<!-- RESULTS:START -->` / `<!-- RESULTS:END -->` markers; the current README has none, so it is skipped) |

**r4 order of steps.** r4 follows the same chain, with these additions (each script's header gives its usage):

| Step | Script | What it does | Data it may read | Main outputs |
|---|---|---|---|---|
| 3 (x3) | `scripts/train.py` with `configs/train_v4_convnext_b.yaml`, `train_v4_effv2s.yaml`, `train_v4_dinov2.yaml` | One run per member, same train split, best epoch by tune top-1; bf16 autocast, AdamW, warmup + cosine, label smoothing 0.1, stochastic depth, and two augmentations for issue #2 (random downscale, random erasing; `src/models/training.py`) | train, tune | `runs/<run>/best_finetuned.pt`, `reports/training/*_r4_*` |
| 3b | `scripts/pack_ensemble.py` | Packs the three checkpoints into one ensemble file | checkpoints only | `ens_r4.pth` + `.json` |
| 3c | `scripts/prepare_detector_data.py`, `scripts/train_detector.py` | YOLO-format single-class dataset (train boxes; tune for validation) and the fine-tuned YOLO11n for candidates B and C | train, tune | `reports/training/detector_yolo11n_cars_r4_*` |
| 4-5 | `scripts/cache_features.py`, `scripts/fit_heads.py` (`configs/heads_r4.yaml`) | 3840-d ensemble caches; family (i) heads and ablations as before, plus `deep_pool` and `hybrid_pool_w<w>` | train, tune | `reports/heads_tune_ckpt_109253a42d72.json` |
| 5b | `scripts/select_r4.py` | Detector (A, B, C) and fusion family on one tune pass, by the pre-registered rule | tune, tune negatives | `reports/select_r4_tune.json` |
| 6-11 | `scripts/r4_stage_b.py` | Archives r3-int8 to `artifacts/history/r3-int8/`, development calibration, promotion with `--detector-variant`, `--deep-artifact`/`--hybrid-artifact`, ONNX export and 815-crop acceptance (`scripts/onnx_parity_r4.py`), INT8 head study, re-promotion, tune end-to-end and tune negatives, release rule (1) | train, tune, tune negatives | `reports/onnx_parity_r4_*.json`, `reports/optimization_head_hybrid_ckpt_109253a42d72.json`, `reports/e2e_tune_<bundle>.json`, `reports/negatives_tune_<bundle>.json` |
| rule (2), (3) | `scripts/r4_stage_c.py`, `scripts/latency_r4.py` | pytest, `src.release verify`, local container with the release folder mounted (`compose.r4-local.yaml`), `check-derived` in Linux, server p50 on tune photos | tune photos | `reports/latency_r4_<bundle>.json` |
| 12-16 | `scripts/r4_stage_d.py` | Freeze with `--open-set`, calibration partition, final calibration, final promotion, container reload, then the single test run (end to end, 7 stress conditions, held-out negatives) | as steps 12-19 | as steps 12-19 |

Side steps:

* `scripts/evaluate_detector.py --partition tune` measures the frozen YOLO11n detector alone and writes
  `reports/detector_tune.json`.
* `python -m src.models.export_onnx` makes a parity-checked FP32 ONNX encoder (unused by r3-int8; served by r4).
* `scripts/evaluate.py --subset stress_tune` checks the stress tooling on tune data.
* `scripts/make_figures.py` draws the report figures in `reports/figures/` from saved report files (no number
  typed in); iterations come from `artifacts/history/*/` plus the current release.
* `scripts/record_demo.py` records a silent, captioned demo video of the live URL with Playwright (separate
  environment, not in `requirements.lock`), following `docs/demo.md`. It only uploads photos to the public
  page; nothing is selected from it.

The viewpoint labels were made by an agent before any test result existed. A blind second pass by six
separate agents is recorded in [reports/viewpoint_label_check.json](../reports/viewpoint_label_check.json).
Neither pass is a human review.

## 5. Data partitions and the freeze guard

The official Stanford Cars train split (8,144 images) is divided into three partitions by
`src/data/manifest.py: assign_partitions`, seed `20261106`. The official test split (8,041 images) stays
whole.

| Partition | Images | Source | May be read by | Never used for |
|---|---|---|---|---|
| train | 6,514 | official train | network training, scalers, PCA, heads, reference index, INT8 calibration crops | any selection or reported score |
| tune | 815 (all 196 classes, stratified) | official train | checkpoint selection, head C, production mode, temperature, reject threshold, development calibration | final claims |
| calibration | 815 (seeded random) | official train | the final conformal quantile only, after the freeze | fitting or selection |
| test | 8,041 | official test | one final evaluation after the freeze, plus the predeclared stress (392) and viewpoint (60) subsets | anything before the freeze |
| negatives tune | 40 (10 per bucket) | Wikimedia Commons, licence per row | reject-threshold choice in `freeze.py` | final claims |
| negatives test | 40 (10 per bucket) | Wikimedia Commons, licence per row | held-out unsupported-input rate | selection |

The negative suite (80 = 40 + 40) has four buckets (`non_vehicle`, `two_wheeler`, `unsupported_vehicle_type`,
`unlisted_car_model`; `scripts/evaluate_negatives.py: BUCKETS`). Each row lists its source URL, licence and
author: [artifacts/negative_manifests/](../artifacts/negative_manifests/), see also
[docs/negative_suite.md](negative_suite.md).

### Freeze guard

The freeze is a file, `artifacts/production_freeze.json`. Its key field is `model_fingerprint`, computed by
`src/passport/calibration.py: model_fingerprint`: a hash over the names and SHA256 of every `.pt`, `.pth` and
`.joblib` asset (plus the ONNX encoder when it is used), the production mode and the encoder runtime. When the
hybrid head runtime is not `sklearn`, the hash also covers `head_hybrid_int8.onnx` and the head runtime; with
the default `sklearn` head the payload is the earlier one, so older freezes still verify. Any change to the
detector, backbone, heads or head runtime changes the fingerprint, and the held-out steps then refuse to run.
The r3-int8 freeze has fingerprint `2ef1643c...`, and the freeze and final calibration also record
`hybrid_head_runtime` and `head_int8_sha256`. r4 adds two optional keys, present only when used: the detector
variant (`detector_descriptor`) and, with the open-set rule, the reference index (section 2, "Iteration r4"). The
r4 freeze has fingerprint `41ce23d8...`; it covers the ensemble file, the heads, the ONNX encoder, the INT8 hybrid
head and `reference_index.npz`, and has no detector key (variant A). The r4 freeze also records
`reference_index_sha256` and the chosen `reject.similarity_threshold`.

```mermaid
flowchart TD
    FZ["scripts/freeze.py"] --> G0{"backbone_tag == imagenet_frozen?"}
    G0 -- yes --> X0["refuse: production backbone must be fine-tuned"]
    G0 -- no --> G1{"complete tune predictions<br/>for the current bundle?"}
    G1 -- no --> X1["refuse"]
    G1 -- yes --> G2{"negatives file is the TUNE set<br/>of the same bundle?"}
    G2 -- no --> X2["refuse"]
    G2 -- "yes / not given" --> W["write production_freeze.json<br/>temperature, reject threshold, fingerprint"]

    W --> EV["scripts/evaluate.py --partition calibration or test"]
    EV --> H1{"freeze file exists and<br/>fingerprint matches the current manifest?"}
    H1 -- no --> X3["refuse to touch held-out data"]
    H1 -- "yes, calibration" --> CALP["run calibration partition"]
    H1 -- "yes, test" --> H2{"--confirm-frozen and calibration kind final<br/>with the same fingerprint?"}
    H2 -- no --> X4["refuse the official test set"]
    H2 -- yes --> TESTP["run test / stress_test"]

    CALP --> CF["scripts/calibrate.py --final"]
    CF --> H3{"assets verify, fingerprint matches,<br/>predictions cover exactly the calibration manifest?"}
    H3 -- no --> X5["refuse"]
    H3 -- yes --> FIN["calibration_final.json"]
```

Other guards in the code:

* `scripts/prepare_data.py` stops if any two partitions share an image key, or if train or tune is missing a
  class.
* `scripts/fit_heads.py` stops if train and tune keys overlap.
* `src/passport/references.py: validate_index` stops if the reference index holds a non-training key.
* `scripts/promote_bundle.py` refuses a checkpoint with no completed fine-tuning epoch and a calibration file
  made for a different backbone. It also checks each head's SHA256 against its report. With
  `--hybrid-head onnx_int8` it refuses to promote unless the `optimize_head.py` sidecar exists, passed the
  policy and FP32 parity, was made from the same hybrid joblib, and matches the rebuilt INT8 file.
* Head runtimes are not mixed. `scripts/evaluate.py` on calibration or test and `scripts/calibrate.py --final`
  refuse to run if the configured encoder or hybrid head runtime is not the frozen one
  (`check_runtime_matches`). `scripts/freeze.py`, `scripts/calibrate.py --final` and a resumed
  `scripts/evaluate.py` refuse prediction rows made with another hybrid head runtime (`check_rows_runtime`), and
  `scripts/freeze.py` also refuses tune negatives scored with another one.
* `app/main.py: _load_recognition` turns recognition off if the calibration's `head_sha256` is not the
  production head's hash, if a final calibration was made for another hybrid head runtime or another INT8 file
  (`head_int8_sha256`), or if the model fingerprint does not match. It turns references off if the index's
  `embedding_version` differs from the encoder's; in r4, when the calibration records a `similarity_threshold`,
  a missing or mismatched index turns recognition off instead.
* `src/models/detector.py: detector_from_config` (r4) refuses a configured detector file that is not in the
  release manifest. `scripts/promote_bundle.py` refuses `--detector-variant` B or C without `--ft-detector`.
* `scripts/evaluate_negatives.py --partition test` only checks that a freeze file exists. It does not compare
  fingerprints.

These rules are tested with fixtures in `tests/test_calibration_freeze.py`, `tests/test_reference_index.py`,
`tests/test_bundle_parity.py` and `tests/test_head_int8.py`; the r4 additions in `tests/test_open_set.py`
(similarity rule choice, `max_similarity`, unchanged r3 fingerprints, reference index pinned with the open-set
rule), `tests/test_ensemble.py` (joined embedding order, member classifiers, pooled head, Grad-CAM) and
`tests/test_detector_policy.py` (`refine_candidates`).

### Continuous integration

[.github/workflows/ci.yml](../.github/workflows/ci.yml) runs on pushes to `semevia/implementation` and `main`
and on pull requests. Job `tests` installs `requirements.lock` (CPU PyTorch), runs
`python -m src.release fetch` and `verify`, then the whole `tests/` suite (tests that need Stanford Cars images
skip themselves, because the dataset is not redistributed). Job `container` builds the Dockerfile from a clean
checkout, starts it with `--network none` and requires `/readyz` to report `ready` and `recognition` true.
The build fetches model files from their manifest URLs (the r3 files on `model-v3`) and rebuilds the INT8 hybrid
head. The image build also runs `python -m src.release check-derived`.

## 6. Deployment and release

```mermaid
flowchart LR
    subgraph OFF["Offline, after promotion"]
        PB["promote_bundle.py"] --> MAN["artifacts/release_manifest.json<br/>name, path, sha256, bytes, url, optional"]
        PB --> RC["artifacts/release_config.json<br/>backbone, tag, calibration file,<br/>precision, hybrid_head_runtime"]
        UP["model files uploaded to<br/>GitHub Release model-v*"] -. "url filled in manifest" .-> MAN
    end
    subgraph BUILD["docker compose build (Dockerfile)"]
        B1["python:3.11-slim, pinned digest<br/>pip install requirements-infer.txt<br/>headless OpenCV"] --> B2["COPY src app configs artifacts reports<br/>scripts, tests, docs excluded by .dockerignore"]
        B2 --> B3["python -m src.release fetch<br/>download only missing assets with a url,<br/>rebuild derived INT8 head from its joblib,<br/>check SHA256, else fail"]
        B3 --> B4["python -m src.release verify<br/>python -m src.release check-derived"]
        B4 --> B5["non-root user semevia<br/>HEALTHCHECK curl /healthz<br/>CMD uvicorn app.main:app"]
    end
    subgraph RUN["compose.yaml (local run and fallback)"]
        R1["service semevia, image semevia:local<br/>port SEMEVIA_PORT to 8000<br/>2 CPUs, 4 GB, restart unless-stopped"]
    end
    subgraph CLOUD["Google Cloud Run (public)"]
        P1["docker tag + docker push<br/>asia-south1-docker.pkg.dev/semevia/semevia/semevia:r3-int8"] --> P2["gcloud run deploy semevia<br/>region asia-south1, 2 CPUs, 4 GiB,<br/>min 1 / max 2 instances, concurrency 8,<br/>timeout 300 s, CPU boost, public access"]
    end
    subgraph CHECK["Acceptance"]
        C1["scripts/check_container.py<br/>local /readyz, 5 test uploads,<br/>--network none container must reach ready<br/>reports/container_check.json"]
        C2["scripts/check_release.py --url public URL<br/>readiness, 20 fresh uploads, 4 concurrent,<br/>6 bad inputs<br/>reports/release_acceptance.json"]
    end
    MAN --> B3
    RC --> B2
    B5 --> R1 --> C1
    B5 --> P1
    P2 --> URL["https://semevia-298534486429.asia-south1.run.app"] --> C2
```

* `src/release.py: fetch` skips files already present with the right hash. If an optional file has no URL it
  skips it, and the service then runs detection-only and says so. A required file with no URL stops the build.
  A derived file (`head_hybrid_int8.onnx`) is rebuilt from its verified source joblib; a sha256 different from
  the manifest stops the build. `check-derived` then regenerates it into a temporary file and fails unless the
  Linux build is byte-identical to the pinned sha256. `verify` is also called by the app at start-up (see
  section 2).
* `.dockerignore` keeps `artifacts/store/release` in the build context and excludes the rest of the artifact
  store, datasets, `scripts/`, `tests/` and `docs/`. The image holds no training data.
* `scripts/check_container.py` proves the image works with no network. `scripts/check_release.py` measures the
  public URL from outside. Their results are in
  [reports/container_check.json](../reports/container_check.json) and
  [reports/release_acceptance.json](../reports/release_acceptance.json); deployed latency is reported in
  [eval_P5_T35.md](../eval_P5_T35.md).
* The public service is Google Cloud Run. The image is built locally with `docker compose build`, tagged and
  pushed to Artifact Registry, then deployed with `gcloud run deploy`. `scripts/check_release.py --url
  https://semevia-298534486429.asia-south1.run.app` then checks it from outside. The exact commands are in
  [docs/hosting_lock.md](hosting_lock.md).
* `scripts/prepare_hf_space.py` packages the same Dockerfile for a Hugging Face Docker Space. That host was not
  used (see `docs/hosting_lock.md`).
* **Changing the release behind the live URL.** Each iteration (r2, r3, then r3-int8) was deployed the same
  way: promote the bundle, rebuild the image, restart the container, then re-run `scripts/check_container.py`
  and `scripts/check_release.py`. Until 2026-11-07 the container ran on the team laptop behind a Cloudflare
  quick tunnel; for r2 and r3 the tunnel was not restarted, so the public URL stayed the same. Since 2026-11-07
  r3-int8 runs on Google Cloud Run. A new release is now a new image tag pushed to Artifact Registry and a
  `gcloud run deploy`; the Cloud Run URL does not change on redeploy. Readiness and every response carry the
  bundle id, and `/readyz` also shows `head_runtime`, `encoder_precision`, `head_int8_sha256` and
  `model_fingerprint`, so the served release can be checked from outside.
* **r4.** Not deployed during judging. Deploying it later needs the r4 model files published and their URLs
  written into the manifest (or another way to put them in the build context), then the same build, push,
  `gcloud run deploy` and `scripts/check_release.py` steps. The Cloud Run settings above (2 CPUs, 4 GiB) are the
  r3-int8 ones; the r4 latency rule was checked on the local container with 2 CPUs
  (`reports/latency_r4_<bundle>.json`), not on Cloud Run.

## 7. Module map

| Path | Responsibility |
|---|---|
| `app/main.py` | FastAPI service: start-up and readiness, `/predict` pipeline, `/challenge`, `/request-image`, `/benchmarks`, `/healthz`, `/readyz`; in-memory `RequestStore`; admission control. r4: `/explain` (`_run_explain`), all-vehicles mode (`_identify_vehicles`, `MAX_VEHICLES`), open-set step (`_apply_novelty`) |
| `app/static/index.html`, `app.js`, `style.css` | Single-page UI: upload with thumbnail, mode choice, Reset, Passport, references, processing views, challenge, "Model comparison" panel (all three modes on the photo, with each mode's official test results from `/benchmarks`), raw JSON view, Passport snapshot download (hashes and coordinates, no pixels). r4: themes, reduced motion, batch tab with CSV export, paste, camera, local history, all-vehicles panel, heat-map panel |
| `src/vision/decode.py` | `decode_image`: bounded, typed-error upload decoding to canonical RGB (EXIF applied, resized to long edge 1600) |
| `src/vision/coordinates.py` | Canonical box convention (0-based, half-open), `iou`, `expand_box`, `crop_bounds`, Stanford conversion |
| `src/vision/proposals.py` | `propose`: classical contour ROI proposal used by classical mode |
| `src/vision/features.py` | `extract_classical`: HOG 1764, LBP 10, HSV 32, geometry 8, flags 2 = 1816; processing views |
| `src/models/detector.py` | `VehicleDetector` (YOLO11n on CPU, car/bus/truck to vehicle), `select_target` (largest box with score at least 0.25); r4: `detector_from_config`, optional box refiner (`refine_candidates`, candidate C) |
| `src/models/backbone.py` | EfficientNet-B0 build, `backbone_input_size` and `preprocess_version` (input size read from the backbone file: 224 for r1/r2, 320 for r3 and r3-int8), `crop_to_tensor` (square squash to that size, ImageNet normalisation), `embed_and_logits` (1280-d), freezing helpers; r4: `Net` layout for ConvNeXt-Base, EfficientNetV2-S and DINOv2 ViT-B/14, `Encoder`, `make_ensemble_file`, `load_encoder`, `encoder_sizes` |
| `src/models/training.py` | Resumable staged training, augmentation, cosine schedule, label smoothing, `best_finetuned.pt`; r4: per-arch builds, bf16 autocast, gradient accumulation, random downscale and random erasing |
| `src/models/heads.py` | `FusionFeatures` (branch scaling, PCA 64; `n_learned` 1280 or 3840), `canonical_logits`, `softmax`, `topk_accuracy`; r4: `PoolFeatures`, `pooled_head`, `fit_temperature` |
| `src/passport/gradcam.py` | r4: `learned_gradient`, `gradcam` (per-member Grad-CAM, share-weighted), `overlay` |
| `src/models/head_onnx.py` | INT8 hybrid head: deterministic ONNX build from the hybrid joblib (`build_int8`), quantisation recipe, row-wise scoring, runtimes `sklearn` / `onnx_int8` |
| `src/models/inference.py` | `Predictor`, `CropInput`: one scoring path shared by the app, evaluation, negatives and the challenge; runs the hybrid head as scikit-learn or ONNX INT8 |
| `src/models/cache_io.py` | Versioned feature caches with sidecar checks; `store_dir` (`SEMEVIA_ARTIFACT_STORE`) |
| `src/models/export_onnx.py` | Optional parity-gated ONNX FP32 encoder export |
| `src/passport/decision.py` | `make_passport`: decision state and reason codes |
| `src/passport/conformal.py` | Split-conformal quantile (`calibrate`), `candidate_set`, failure set |
| `src/passport/hierarchy.py` | Make -> family -> category hierarchy and set specificity |
| `src/passport/calibration.py` | `fit_temperature`, `choose_reject_threshold`, `final_conformal_scores`, `model_fingerprint`; r4: `choose_open_set`, `detector_descriptor`, `record_open_set` |
| `src/passport/references.py` | Curated training-reference index: build, validate, save, load, `query`; r4: `max_similarity`, `reference_version`, `load_for` |
| `src/passport/challenge.py` | Six-cell blur Evidence Challenge and its summary |
| `src/release.py` | Release manifest: `fetch` (build time; also rebuilds derived assets), `verify` / `asset_status` (readiness), `check-derived` (byte-identical rebuild of the INT8 head), `recognition_config`; r4: `detector_config` |
| `src/data/manifest.py`, `metadata.py`, `crops.py` | Annotation loading, audit, partitions, manifests; class metadata and families; dataset crops |
| `src/evaluation/metrics.py` | Metrics with explicit numerators and denominators (top-k, localisation, COCO AP, ECE, NLL, set metrics) |
| `src/evaluation/stress.py` | Stress conditions (brightness, downsample, occlusion) and stratified subsets |
| `src/evaluation/analysis.py` | Viewpoint subgroup tables and rule-based failure selection |
| `src/evaluation/hardware.py` | CPU label for timing reports |
| `scripts/*.py` | Offline pipeline steps (section 4) and deployment checks (section 6) |
| `configs/data.yaml`, `train.yaml`, `train_v2.yaml`, `train_v3.yaml`, `train_v4_*.yaml`, `features.yaml`, `heads.yaml`, `heads_r4.yaml`, `calibration.yaml`, `evaluation.yaml`, `runtime.yaml` | Fixed settings: data and splits, the r1, r2, r3 and r4 (three members) training recipes, feature contract, head grids (r4 adds the pooling weights), calibration targets, stress and viewpoint subsets, runtime limits |
| `artifacts/manifests/`, `artifacts/negative_manifests/` | Frozen split and subset manifests; negative suite sources |
| `artifacts/release_manifest.json`, `release_config.json`, `production_freeze.json`, `calibration_final.json` | Release definition, freeze record, final calibration (on `semevia/v2` all describe r4; on `semevia/implementation`, r3-int8) |
| `artifacts/class_metadata.json` | Fixed 196-class hierarchy; the same for every iteration |
| `artifacts/history/r1/`, `r2/`, `r3/`, `r3-int8/` | Archived freeze, calibrations, release config and manifest of the earlier iterations (`r3-int8/` on `semevia/v2` only) |
| `compose.r4-local.yaml` | r4 local container check: mounts the release folder read-only because the r4 files have no public URL |
| `app/static/examples/` | One-tap example photos (Wikimedia Commons) and `credits.json` |
| `Dockerfile`, `compose.yaml`, `.dockerignore`, `requirements-infer.txt` | Inference image and how it runs |
| `.github/workflows/ci.yml` | CI: test suite with fetched and verified release assets; clean-build container that must reach ready offline |
| `tests/` | Fixture and contract tests for data, coordinates, features, detector policy, Passport, calibration and freeze, references, challenge, upload, prediction contract, bundle parity, encoder input size, INT8 hybrid head, training contract; r4: ensemble and Grad-CAM (`test_ensemble.py`), open-set rule (`test_open_set.py`), static UI (`test_static_ui.py`) |

## 8. Known architectural limitations

* **Dataset scope.** Stanford Cars covers 196 categories up to model year 2012. Newer cars and unlisted models
  can only be "closest known category" or be rejected. The data audit
  ([reports/data_audit.json](../reports/data_audit.json)) found exact duplicate images with conflicting labels.
  They are recorded, not removed, so the official populations stay unchanged.
* **Hosting on one small Cloud Run service.** At most 2 instances of 2 CPUs each serve the public URL, in one
  region (`asia-south1`). The minimum instance is billed while it runs (covered by the free-trial credit). If it
  is set to 0 after judging, the first request after an idle period waits for the models to load (`warmup_ms`
  in `/readyz`). Cloud Run's CPU differs from the team laptop, so deployed latency in
  [reports/release_acceptance.json](../reports/release_acceptance.json) is Cloud Run's, not the laptop's.
* **No reference thumbnails.** Licence decision explained in section 2; the app states the same reason.
* **Agent-made labels.** Both the viewpoint labels and the blind second pass were made by agents, not humans.
* **INT8 encoder not used; only the INT8 head is deployed.** All INT8 encoder variants failed the project's
  accuracy policy (`int8_passes_policy` in `reports/optimization_<tag>.json`), so the release runs the FP32
  PyTorch encoder. The deployed optimisation (PS5 item 4.6) is the hybrid head's final layer as ONNX INT8
  ([reports/optimization_head_hybrid_ckpt_98b1fb55cc6e.json](../reports/optimization_head_hybrid_ckpt_98b1fb55cc6e.json),
  evaluated end to end on test in
  [reports/e2e_test_ft_ckpt_98b1fb55cc6e_f3734d4f40.json](../reports/e2e_test_ft_ckpt_98b1fb55cc6e_f3734d4f40.json)
  and compared per image with r3 FP32 in
  [reports/int8_vs_fp32_test_ft_ckpt_98b1fb55cc6e_f3734d4f40.json](../reports/int8_vs_fp32_test_ft_ckpt_98b1fb55cc6e_f3734d4f40.json)).
  The head is a small part of the request time, so no end-to-end speed gain is claimed from it. INT8 results
  depend on the CPU instruction set; host and container were compared on the same laptop
  ([reports/int8_container_parity.json](../reports/int8_container_parity.json)). That per-image comparison was
  not repeated on Cloud Run's CPU; the acceptance check through the Cloud Run URL passed and shows the INT8
  head (`head_runtime`, `head_int8_sha256` in
  [reports/release_acceptance.json](../reports/release_acceptance.json)).
* **Single worker per instance.** Each instance runs one job at a time with a short queue, so heavy concurrent
  use gets `503 busy` rather than slow answers. Cloud Run sends up to 8 requests to one instance and starts at
  most 2 instances.
* **Negatives are a small stress set.** 80 images in four buckets. They do not measure open-world behaviour.
  The held-out negative step checks that a freeze exists but not its fingerprint.
* **Challenge cells are geometric**, not car parts. A positive `delta` means the prediction is sensitive to that
  region under blur. It does not prove the region identifies the car.
* **Test split used five times end to end.** One end-to-end run per iteration (r1, r2, r3, r3-int8, r4; files
  `reports/e2e_test_*.json`), plus three standard-protocol (ground-truth crop) runs, of r2 after its result was
  known (`8ca670c`), of r3 and of r4 (files `reports/oracle_test_*.json`). The stress subset was run for five
  bundles and the held-out negatives for four. All of this is disclosed in the status line of
  [eval_P5_T35.md](../eval_P5_T35.md). r2, r3, r3-int8 and r4 were each pre-registered in [NEXT.md](../NEXT.md)
  before their own test run, and all five results are published.
* **No ground-truth-crop result for r3-int8.** The ground-truth-crop study was not re-run for r3-int8, as
  pre-registered; r3 FP32's result stays in
  [reports/oracle_test_ft_ckpt_98b1fb55cc6e_5d755416fd.json](../reports/oracle_test_ft_ckpt_98b1fb55cc6e_5d755416fd.json).
  On `semevia/v2`, [eval_P5_T35.md](../eval_P5_T35.md) shows r4's own ground-truth-crop result.
* Open limitations are also tracked as GitHub issues #1-#5 on the repository.

r4 (branch `semevia/v2`) limitations, from the code and the r4 files:

* **Not deployed.** The live site serves r3-int8. r4's single test run is done; its results are in
  [eval_P5_T35.md](../eval_P5_T35.md) and the README "How well it works" table, not in this document.
* **No public model files.** The r4 backbone, ONNX encoder, pooled heads and reference index have no URL in the
  manifest, so CI and a clean build cannot serve r4 recognition until the team publishes them.
* **Hybrid is deep in r4.** The tune rule set the classical weight to 0, so the hybrid and deep modes run the
  same head file and give the same answer; the in-app "classical vs deep vs hybrid" comparison therefore shows no
  hybrid-over-deep difference for r4. The classical mode and the classical views are unchanged.
* **The similarity rule was implemented but not selected.** The r4 freeze recorded similarity threshold `-1.0`
  ("no similarity rule"), so open-set refusal still rests on the probability threshold alone (issue #1 is not
  closed by r4's data). Because a threshold value is recorded, the reference index is still required and
  fingerprinted.
* **The fine-tuned detector is not used.** It was trained and evaluated (candidates B and C), and the rule kept
  the stock detector (A); `detector_config` and `refine_candidates` are in the code but inactive in the r4 bundle.
* **Memory and compute.** With the ONNX encoder, the service also loads the PyTorch ensemble for Grad-CAM, so two
  copies of the three networks are in memory (the ensemble file and the ONNX encoder are each about 0.78 GB,
  `bytes` in `artifacts/release_manifest.json`, against about 17 MB for the r3 backbone file,
  `artifacts/history/r3-int8/release_manifest.json`). The measured r4
  server time per photo is in `reports/latency_r4_<bundle>.json`.
* **Grad-CAM is a gradient picture of the learned branch only.** It does not include the handcrafted features and
  is not a causal test; the member shares describe the explained class only.
* **All-vehicles results are per box, not per car.** De-duplication is a fixed IoU rule (0.6), so two boxes on one
  car with lower overlap are listed twice, and two touching cars with higher overlap are merged; at most 6 boxes
  are identified. No test set measures this mode.
* **No API test calls `/explain` or `all_vehicles`.** The Grad-CAM function and the static page are tested
  (`tests/test_ensemble.py`, `tests/test_static_ui.py`); the endpoint and the all-vehicles path are not.
