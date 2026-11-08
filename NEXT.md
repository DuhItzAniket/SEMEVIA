# NEXT: SEMEVIA handoff

## Current status (2026-11-08, branch `semevia/v2`, local only)
* **Branch policy:** `semevia/v2` stays on the team laptop (not pushed) and is **not merged** into
  `semevia/implementation` until the hackathon evaluation is over. The live site <https://semevia.web.app> still runs
  **r3-int8** and was not touched.
* **r4 on this branch** (bundle `ens_ckpt_109253a42d72_461a1a1755`, fingerprint `41ce23d8a05d`): three fine-tuned members
  (ConvNeXt-Base 384, EfficientNetV2-S 384, DINOv2 ViT-B/14 336), stock COCO YOLO11n (detector A),
  log-linear pooled heads (served `deep_pool` / `hybrid_pool_w0`; classical weight 0 chosen on tune),
  ONNX FP32 encoder and ONNX INT8 hybrid head, final calibration (T 1.0295, reject threshold
  0.4, no similarity threshold chosen).
* **Test (single run, `reports/e2e_test_ens_ckpt_109253a42d72_461a1a1755.json`):** hybrid end-to-end top-1 94.7%
  (7614/8041) vs r3-int8 91.8%; ground-truth-crop
  top-1 95.5%. Robustness: quarter resolution 89.3% (r3-int8
  77.0%), 30% occlusion 86.7% (r3-int8 70.4%). Held-out
  negatives accepted: 3/40 (r3-int8 5/40). Full write-up: `eval_P5_T35.md` (generated, audited).
* **Issues:** #1 open-set: similarity signal implemented and searched on tune, not selected (probability alone was
  as good on the tune negatives); held-out false accepts 5 -> 3. #2 robustness: training
  augmentations, large gains above (the networks changed too, so the augmentations' own effect is not measured).
  #4 viewpoint labels: still need the team's human review. #5 ONNX encoder: served by the r4 bundle (parity
  4.5e-05 on 815 tune crops; r4 itself is not deployed). Close/comment them after merging.
* **After judging (team):** (1) publish the r4 files (ensemble `.pth`, ONNX encoder, heads, reference index) and put
  their URLs in the manifest **before** merging: CI and clean Docker builds need them (without URLs CI's container job
  has no recognition); (2) review and merge `semevia/v2`; (3) deploy r4 to Cloud
  Run with **8 GiB** memory (the local container used 3.079GiB / 4GiB) and 2 vCPU (the local container with 2 CPUs
  took about 1.5 s server time per photo; not yet measured on Cloud Run, `docs/hosting_lock.md`); (4) set `--min-instances 0` on the r3 service
  when it is no longer needed; (5) review the 11 flagged viewpoint photos (issue #4).
* **Run r4 locally:** `docker compose -f compose.yaml -f compose.r4-local.yaml up -d --build`, then <http://localhost:8000>
  (this rebuilds and recreates only the local container; the live site is unaffected).

## Status before v2 (2026-11-07 ~11:20 IST)
* **Released model: r3-int8** (bundle `ft_ckpt_98b1fb55cc6e_f3734d4f40`): r3 with the hybrid head's final layer
  served as row-wise ONNX INT8 (PS5 4.6 now met). Results in `eval_P5_T35.md` (r1, r2, r3 FP32 listed as superseded).
  INT8 vs FP32 on the same test images (`reports/int8_vs_fp32_test_ft_ckpt_98b1fb55cc6e_f3734d4f40.json`): hybrid
  end-to-end top-1 91.80% vs 91.82%. Zenodo DOI 10.5281/zenodo.24026963 (v1.0.0, r3 FP32).
* **Hosting: <https://semevia.web.app>** (Firebase Hosting in front of Google Cloud Run; direct address <https://semevia-298534486429.asia-south1.run.app>; project
  `semevia`, region asia-south1, one warm instance;
  `docs/hosting_lock.md`). Acceptance passed on https://semevia.web.app (2026-11-07T06:12 UTC, `reports/release_acceptance.json`).
  The laptop and the Cloudflare tunnel are no longer needed. After judging, set `--min-instances 0` to save credit.
* **Commits today:** cf2b69e (UI fixes, comparison panel), b85ddae (r3-int8 decision record), 5b0961a (INT8
  implementation, checks passed before the test run), 2e55498 (r3-int8 test results), then docs and hosting.
* **PS5 audit:** 44 of 49 items met before today's work; 6.6 (in-app comparison) and 4.6 (optimisation deployed) are
  now met. Still partial: 4.2 illumination/viewpoint (brightness only; viewpoint labels need team review), 4.3
  occlusion (synthetic only, natural sample tiny).
* **Next (team):** review `reports/viewpoint_labels.csv` (issue #4), write the report PDF yourselves (AI-content
  limit 30%; kit in `docs/report_kit.md`), record the demo video, fill the submission form with the Cloud Run URL.

## Iteration v2 (r4) decision record (written 2026-11-07 while the members train; no r4 result of any kind exists)
* **Where:** branch `semevia/v2`, kept on the team laptop (not pushed) while judging runs, and **not merged** into
  `semevia/implementation` until the hackathon evaluation is over. The live service (r3-int8 on Cloud Run,
  https://semevia.web.app) is not touched by this iteration.
* **Why:** the PS5 comparison (`SEMEVIA_demo/PS5_comparison.md`) shows the top entries at 94-96% end-to-end with
  ConvNeXt-class backbones, fine-tuned detectors, ensembles and richer UIs. r4 targets those gaps and closes the
  open issues #1 (open-set), #2 (robustness), #5 (ONNX encoder) and the README inconsistencies; #4 (viewpoint
  labels) still needs a human review by the team.
* **Members (three architecture families, trained separately on the same train split, best epoch by tune top-1
  on annotation crops, as r1-r3):** ConvNeXt-Base @384 (`configs/train_v4_convnext_b.yaml`), EfficientNetV2-S @384
  (`configs/train_v4_effv2s.yaml`), DINOv2 ViT-B/14 @336 (`configs/train_v4_dinov2.yaml`). Recipes are fixed in
  those files before training: bf16 autocast, AdamW, warmup + cosine, label smoothing 0.1, stochastic depth, and
  two new augmentations for issue #2 (random downscale p 0.2 to 0.2-0.6x; random erasing p 0.25, 2-25% area).
* **Detector candidates:** (A) stock COCO YOLO11n (r3); (B) YOLO11n fine-tuned on the train-split Stanford boxes
  (validation on tune); (C) COCO YOLO11n as the vehicle gate: every COCO vehicle candidate keeps its class and
  score, its box is replaced by the fine-tuned detector's highest-scoring box with IoU >= 0.5 to it (else the COCO
  box), then the usual target policy selects (`src/models/detector.py: refine_candidates`). **Rule:** the candidate
  with the highest tune end-to-end top-1 of the fusion-(i) hybrid head, among those whose number of tune-negative
  photos with a selected target box is not higher than (A)'s; ties go to the earlier letter. The fine-tuned
  detector uses the same target policy (largest box with score >= 0.25).
* **Fusion candidates, each with a classical-feature (hybrid) and a learned-only (deep) variant:** (i) one logistic
  head on the concatenated member embeddings (+ PCA-64 handcrafted features for hybrid), fitted on train as in r3;
  (ii) the average of the three members' own classifier logits, each divided by its tune-fitted temperature
  (log-linear pooling; it is one linear layer over the joined embeddings, so it fits the existing head, INT8 and
  Passport code), and the hybrid variant adds the classical head's logits with a weight chosen on tune from
  {0, 0.05, 0.1, 0.2}. **Rule:** the highest tune end-to-end top-1;
  the best hybrid variant and the best deep variant are taken (ties go to (i)); hybrid is the production mode
  unless the best deep beats it by >= 0.5 pt on tune. The app's deep and hybrid modes both come from the family
  ((i) or (ii)) of the production head, so the in-app comparison stays matched. Detector and fusion are scored on
  the same tune pass by `scripts/select_r4.py` (`reports/select_r4_tune.json`); the chosen bundle is then
  re-scored by the standard `scripts/evaluate.py --partition tune`, which is the number the release rule uses.
* **Open-set (issue #1):** a second reject signal, the cosine distance from the query embedding to its nearest
  train references. Both thresholds (max probability and distance) are chosen on tune positives and the tune
  negative suite only: the pair that rejects the most tune negatives while keeping >= 95% of correctly classified
  tune positives.
* **ONNX encoders (issue #5):** each member is exported to ONNX FP32; the export is accepted only if, on the 815
  tune crops, the maximum absolute embedding difference vs PyTorch is <= 1e-3 and every argmax agrees. If accepted,
  the app serves the ONNX encoders (`encoder_runtime: onnx_fp32`), otherwise PyTorch.
* **Hybrid head runtime:** row-wise ONNX INT8 as in r3-int8 if the r3-int8 checks (1) to (3) pass for the r4
  hybrid head (`scripts/optimize_head.py` policy, byte-identical rebuild, parity on `tune[0:16]`); otherwise
  sklearn FP32. Either way the freeze, calibration and test run use the runtime that ships.
* **Release rule (fixed now, not loosened later):** r4 replaces r3-int8 only if (1) its tune end-to-end
  production top-1 is >= 772/815 (r3: 759/815, so at least +1.5 pt; tune also chose the epochs, detector and
  fusion, so this number is optimistic and is reported as such), (2) every pipeline check passes (tests, release
  verify, container check), and (3) the container on this laptop with 2 CPU threads has a server p50 <= 2.0 s per
  photo. If any part fails, r3-int8 stays the release, r4 is **not** run on the test split, and its tune result
  is reported as a negative result.
* **Test-split use:** if the rule passes, one end-to-end test run of the frozen r4 bundle (5th end-to-end use: r1,
  r2, r3, r3-int8, r4), the 7 stress conditions, the 40-photo held-out negatives and the ground-truth-crop oracle
  study (standard protocol, comparable with other teams' numbers; no decision depends on it; added to this record
  on 2026-11-08 before any r4 test number existed), all disclosed in
  `eval_P5_T35.md` next to the earlier iterations. Decision: team Hypermetropia (user: "make a secondary branch
  where we will complete the project and all the issues ... take your sweet time to make this project state of the
  art"), 2026-11-07.

* **Rule outcome (recorded after stages B-D; values from the files named):** tune selection
  (`reports/select_r4_tune.json`): detector A (eligible A, C), family (ii),
  production head `hybrid_pool_w0`; ONNX encoder accepted (4.5e-05, `reports/onnx_parity_r4_ckpt_109253a42d72.json`);
  INT8 head accepted (tune drop 0.0 pt, tune[0:16] parity passed, Linux rebuild byte-identical);
  rule (1) tune end-to-end hybrid top-1 778/815 >= 772 (`reports/e2e_tune_ens_ckpt_109253a42d72_5ec21584b7.json`);
  rule (2) 125 tests passed, verify and container checks passed (`reports/r4_stage_c_result.json`);
  rule (3) server p50 1513 ms <= 2000 (`reports/latency_r4_ens_ckpt_109253a42d72_5ec21584b7.json`). r4 was then frozen
  (`artifacts/production_freeze.json`, open-set search: threshold 0.4, no similarity threshold),
  calibrated on the calibration partition (`artifacts/calibration_final.json`, n 815), promoted as `ens_ckpt_109253a42d72_461a1a1755` and run
  once on test. Two pipeline restarts are disclosed: the INT8 study first crashed (a fitted-check bug in the pooled head,
  fixed in 9896511) and the INT8 parity check was first misread (fixed in 3911eda); both restarts happened on tune data
  before the freeze and changed no rule. Stage D also stopped once before reading any test data: the container still
  served the development bundle (the image bakes in `artifacts/*.json`), so it was rebuilt and stage D resumed after
  the already completed freeze and calibration (fixed in the stage D script; `reports/r4_stage_d_part1_result.json`).

## Iteration r3-int8 decision record (committed before any per-image, end-to-end, calibration or test INT8 number exists)
* **What changes:** r3-int8 is r3 (`ft_ckpt_98b1fb55cc6e_5d755416fd`) with one change: the final linear layer of the
  hybrid head (the logistic-regression coefficients in `head_hybrid.joblib`, sha256 `696ccd3b...`) is served as an
  **ONNX INT8** graph (onnxruntime `quantize_dynamic`, QInt8 per-tensor weights, MatMulInteger, opset 17 / IR 10).
  The graph is derived deterministically from the published joblib by `src/models/head_onnx.py` and pinned by sha256;
  no new public file is uploaded. The INT8 head scores **one image row at a time**, so each image's output depends
  only on that image's fused features (no activation scale shared across a batch). The app and the evaluator can
  still differ slightly because the FP32 encoder runs in different batch sizes (about 1e-6) and INT8 rounding can
  amplify that by up to one quantisation step; the head itself is batch-invariant.
* **What does not change:** detector, backbone (`f553f2e5...`), fusion transform (scalers + PCA, sklearn FP32),
  classical and deep heads (sklearn FP32, comparison modes), features, crop, detector threshold, encoder (PyTorch
  FP32; `precision: fp32` keeps meaning encoder precision) and production mode (hybrid). Motivation: PS5 item 4.6
  ("optimisation applied and evaluated") was only partial because the INT8 head was measured but not deployed.
* **What was already seen before this record:** `reports/optimization_head_hybrid_ckpt_98b1fb55cc6e.json` (batch-wise,
  one 815-row tensor of tune annotation crops: INT8 top-1 equal to FP32, max centred logit difference 0.047). The
  thresholds below were chosen knowing those numbers. That report is superseded by a per-row re-run (its old values
  are kept in a `superseded_batchwise` block). No per-row, end-to-end, calibration or test INT8 number exists yet.
* **Pipeline checks (all must pass; otherwise r3 FP32 stays released and no INT8 test run happens):**
  (1) `scripts/optimize_head.py` per row on the tune caches: ONNX FP32 matches sklearn within atol 1e-4, and the
  INT8 tune top-1 drop vs sklearn is <= 1.0 percentage point (existing policy);
  (2) the INT8 file's sha256 is identical across builds, equals the manifest entry, and the Docker (Linux) build
  regenerates it with the same sha256;
  (3) a parity test on tune crops `tune[0:16]`: max centred logit difference vs sklearn <= 0.20 and the same argmax
  on >= 15 of 16 (loose compared with the 0.047 already seen; disclosed);
  (4) the full pytest suite, `python -m src.release verify`, and `scripts/check_container.py` with `/readyz`
  showing recognition on and the hybrid head runtime `onnx_int8`;
  (5) container vs host parity: the in-container predictor scores the same tune crops as the host within
  max centred logit difference 1e-3 (INT8 results depend on the CPU's instruction set; both run on this laptop).
  These thresholds are fixed now and will not be loosened after a result is seen.
* **No accuracy rule beyond check (1):** if the checks pass, r3-int8 replaces r3 FP32 as the release **whatever its
  tune, calibration and test results**. Only an operational failure (service not ready, crash) can trigger a
  rollback, never a test result, and any rollback is disclosed. Decision: team Hypermetropia (user approval
  "Yes, deploy INT8"), 2026-11-07.
* **Procedure, as for r3:** promote a bundle with the INT8 head and the development calibration placeholder; run
  `evaluate.py --partition tune` and `evaluate_negatives.py --partition tune`; `freeze.py --mode hybrid --negatives
  <tune negatives>` re-derives temperature and reject threshold from INT8 logits with the unchanged rules and grid;
  `evaluate.py --partition calibration` and `calibrate.py --final` give the conformal q from INT8 logits (n = 815);
  promote the final bundle. Every prediction row records the hybrid head runtime, and the freeze and calibration
  refuse rows produced by a different runtime. The tune report of the first bundle mixes INT8 logits with the FP32
  development calibration, so its calibrated-set numbers are not cited.
* **Test-split use (each once, all disclosed in `eval_P5_T35.md`):** one end-to-end test run of the final r3-int8
  bundle (4th end-to-end use: r1, r2, r3, r3-int8); the 7 `stress_test` conditions (4th use); the 40-photo held-out
  negatives (3rd use; r1 had none). The ground-truth-crop oracle study is not re-run (r3 FP32's stays). Smoke checks
  that post a few test images (`check_container.py`, two pytest tests) and the failure-case re-scoring in
  `analyze_results.py` also touch test images without informing any decision; they are disclosed as well. An
  INT8-vs-FP32 per-image comparison is computed from the two saved test prediction files.
* **Outcome of the checks (recorded before the r3-int8 test run, values copied from the files named):**
  (1) per-row study `reports/optimization_head_hybrid_ckpt_98b1fb55cc6e.json`: FP32 parity passes (True), INT8 tune top-1 drop 0.0 pp, policy passed True, INT8 sha256 `6acf0061e332`;
  (2) the Docker (Linux) build regenerated `head_hybrid_int8.onnx` with the manifest sha256 (`src.release check-derived`);
  (3) `tests/test_head_int8.py::test_int8_head_parity_on_real_tune_crops` passed;
  (4) full pytest passed; `reports/container_check.json` passed True; `/readyz` shows hybrid head onnx_int8; public `reports/release_acceptance.json` passed True;
  (5) `reports/int8_container_parity.json`: max centred difference 0.0, argmax equal 16/16, passed True.
  Bundle at freeze `ft_ckpt_98b1fb55cc6e_0d835360cc` (tune end-to-end hybrid top-1 759/815, `reports/e2e_tune_ft_ckpt_98b1fb55cc6e_0d835360cc.json`; tune negatives `reports/negatives_tune_ft_ckpt_98b1fb55cc6e_0d835360cc.json`). Freeze: temperature 0.6585, reject threshold 0.5, fingerprint `2ef1643c29b6`. Final calibration `cal_fd26d5eb7362`: q 0.6023 (n 815). Final bundle `ft_ckpt_98b1fb55cc6e_f3734d4f40`. Next: the single r3-int8 test run.
* **History:** r3 FP32's release config, manifest, freeze and both calibrations are archived in
  `artifacts/history/r3/`; r3 FP32 is reported as a superseded iteration next to r3-int8.

## Iteration r3 decision record (written before r3 training starts; no r3 result exists)
* r3 = `configs/train_v3.yaml`: r2's recipe at 320 px input instead of 224 (same seed and data).
* **Release rule, fixed now:** r3 replaces r2 only if, on the **tune split**, its hybrid end-to-end top-1
  (`scripts/evaluate.py --partition tune`, same protocol) beats r2's 731/815 by **at least 1.0 percentage point
  (>= 740/815)** and every pipeline check passes (tests, verify, container). Hybrid stays the production mode.
* If the rule is not met: r2 stays the release, r3 is **not** evaluated on the test split, and its tune result is
  reported as a negative result. If met: r3 is frozen (tune negatives, as r2), then evaluated once on test, and
  all three iterations are reported. Decision taken by the team (team Hypermetropia) on 2026-11-07.
* **Rule outcome (recorded before any r3 test run):** r3 tune end-to-end hybrid top-1 = 759/815
  (`reports/e2e_tune_ft_ckpt_98b1fb55cc6e_f99e386191.json`) >= 740/815, so the rule is met. r3 was then frozen with
  the tune negatives (`artifacts/production_freeze.json`) and given its final calibration; r2's freeze is archived
  in `artifacts/history/r2/`. Next: the single r3 test run.

## Iteration r2 decision record (written before any r2 test result exists)
* Decided before r2's test run (this commit precedes it): iteration r2 (`configs/train_v2.yaml`, run effb0_r2)
  **replaces r1 as the release whatever its test result**, as long as its own pipeline checks pass. Its heads,
  calibration and freeze use tune/calibration data only; hybrid stays the production mode (tune tie with deep);
  the freeze uses the 40-photo tune negative suite; the test split and the 40 held-out negatives are evaluated
  once. Both r1 and r2 test results are reported in `eval_P5_T35.md`. r1's freeze and calibration are archived in
  `artifacts/history/r1/`.

## GPU PC run (2026-11-07, host LEGION) â€” in progress; this PC is the only one committing
* Machine: RTX 4050 Laptop GPU (6 GB), i7-14650HX, 15.7 GB RAM, **C: only (no E: drive)**, so the
  runbook's `E:\semevia` is `C:\semevia` here (data, venv, store, torch cache, tmp). Env: `C:\semevia\env.ps1`.
* Step 1 done: venv Python 3.11.9 with `requirements.lock` + **torch 2.14.1+cu126 / torchvision 0.29.1+cu126**
  (cu124's torch 2.6 conflicts with the locked sympy; runbook updated). Data: jhpohovey/StanfordCars at
  c742195 (8,144 train / 8,041 test). `prepare_data.py` reproduces the manifests (CSV bytes identical;
  `manifest_index.json` identical apart from CRLF line endings); `declare_subsets.py` leaves the tree clean.
  `pytest`: passes (data/bundle-dependent tests skipped before step 3).
* Step 1 commit: 1cdf976 (pushed).
* Step 2 done: `scripts/train.py` on CUDA, 361 s wall, `fine_tuning_requirement_met: true`, 6 last-stage
  epochs with `pretrained_changed` true for features.7/features.8. Evidence copied from the store:
  `reports/training/effb0_r1_summary.json` and `effb0_r1_train_log.jsonl`. Checkpoint (not in Git):
  `C:\semevia\store\runs\effb0_r1\best_finetuned.pt`, tag `ckpt_2339418979e1`.
* Step 2 commit: 42e7cbf (pushed).
* Step 3 done: caches, heads (`reports/heads_tune_ckpt_2339418979e1.json`), development calibration,
  references, bundle `ft_ckpt_2339418979e1_7aa5332188` promoted; `src.release verify` passes; pytest 91 passed,
  1 skipped (ONNX encoder parity: release keeps `encoder_runtime: torch`). Production mode stays **hybrid**
  (tune top-1 hybrid 0.7534 vs deep 0.7521: deep not clearly better). Optimization reports regenerated on
  this PC. Fixes made on the way: `test_bundle_parity.py` used a hard-coded `imagenet_frozen` tag; latency
  reports hard-coded the old laptop CPU name (now `src/evaluation/hardware.py`); the detector now runs on
  CPU explicitly (Ultralytics would pick the GPU here, so evaluation would not match the CPU deployment).
* Step 4 (negative suite): skipped, not collected by the team yet.
* Step 3 commit: 8ce22e7 (pushed).
* Step 5 done: tune evaluation (`reports/e2e_tune_ft_ckpt_2339418979e1_7aa5332188.json`), freeze
  (`artifacts/production_freeze.json`, hybrid, reject threshold from known tune images only because no
  negative suite exists), calibration evaluation, final conformal calibration
  (`artifacts/calibration_final.json`, 5 detection failures given the fallback score), bundle re-promoted
  as `ft_ckpt_2339418979e1_0920511710`; verify passes; pytest 91 passed, 1 skipped.
  **Frozen from here:** detector, backbone, heads, crop, features, runtime, thresholds.
* Step 5 commit: a05ee37 (pushed).
* Step 6 done: official test run once (8,041 images, `reports/e2e_test_ft_ckpt_2339418979e1_0920511710.json`),
  7 stress conditions on the 392-image test subset + robustness report, analysis (viewpoints, 3 failures).
  `scripts/report.py` rewritten (it never printed test values and hard-coded dev files); it now picks reports
  by bundle id / backbone tag and writes `eval_P5_T35.md` (old `eval_P5_TeamID.md` removed). A 6-agent check
  recomputed every number from the JSON: no wrong numbers; wording fixes applied. README updated (status,
  results pointer, team T35). On test, deep is +0.6 pt over hybrid top-1; hybrid stays (fixed on tune).
* Step 6 commit: 92ffbae (pushed).
* Step 8 (local) done: `docker compose build` (image 3.05 GB; Docker's disk is on C: on this PC), container ready
  with all three modes + final calibration; `--network none` container also reaches ready with recognition.
  Recorded by `scripts/check_container.py` in `reports/container_check.json`. Fix: `promote_bundle.py` stored the
  Windows path `artifacts\calibration_final.json`, which the Linux container could not open (recognition was
  silently off); paths are now POSIX, bundle id unchanged.
* Step 8 commit: b763e75 (pushed).
* Step 7 done (team approved): GitHub Release `model-v1` holds the backbone, heads and reference index; URLs in
  `artifacts/release_manifest.json` (each download re-checked against its SHA256).
* Step 7 commit: 900f483; clean-build check and Space builder: 2cebf30 (pushed).
* Step 9 done: Hugging Face refused Docker Spaces without PRO (402), so the team chose a Cloudflare quick tunnel
  from this laptop: **https://semevia-298534486429.asia-south1.run.app** (see `docs/hosting_lock.md`).
  `scripts/check_release.py` through the public URL passes (`reports/release_acceptance.json`: page, readiness,
  20 fresh uploads p50/p95, 4 concurrent clients, 6 bad inputs); phone width 375 px checked in a browser (no
  horizontal scroll, upload flow works). UI fixes: the banner and score type no longer say "development",
  `/benchmarks` serves the current bundle's test reports, static files carry a cache-busting version.
  The eval file now includes the deployed latency.
* Iteration r2 done (commits 4043f4e pre-registration, 38b1a62 freeze, cadcdc3 test, ae9a00b checks): full
  fine-tuning (`configs/train_v2.yaml`), freeze with the tune negatives, single test run, 40 held-out negatives,
  GitHub Release `model-v2`, redeployed behind the same URL. Results: `eval_P5_T35.md` (r1 listed under model
  iterations). Docs rewritten: `docs/architecture.md`, `docs/design.md`, `docs/timeline.md`, `docs/demo.md`,
  `docs/viva_prep.md`, `docs/ownership.md`, README (results block generated by `report.py --readme`).
* *(Superseded 2026-11-07: the public site now runs on Cloud Run behind https://semevia.web.app, so the laptop,
  Docker Desktop and `cloudflared` are no longer needed for judging; see "Current status" at the top.)*
* **Still needed from the team:** negative suite (`docs/negative_suite.md`), review of
  `reports/viewpoint_labels.csv`, thumbnail-rights decision, demo rehearsal and viva prep, PR into `main` if wanted.
  Deadline: target 12:00, hard 14:00 on 2026-11-07.

Updated 2026-11-06 at the P0/P1 checkpoint and partial P2. Branch `semevia/implementation`.
Commit SHA and push status: see the bottom of this file (updated after each push).

## What works (verified)
* Data: verified manifests (train 6,514 / tune 815 / calibration 815 / test 8,041), hierarchy, audit.
* Detection: YOLO11n, evaluated on tune (`reports/detector_tune.json`).
* Classical features + proposals + caches; classical, deep, hybrid and ablation heads on the
  **development backbone (frozen ImageNet)** (`reports/heads_tune_imagenet_frozen.json`).
* Passport (conformal set, hierarchy, decision states), Evidence Challenge, metrics: fixture-tested.
* App: three modes, Passport with **development calibration** (`artifacts/development_calibration.json`),
  challenge, processing views, JSON export. Verified in the browser locally. 77/77 tests pass.
* Details: `docs/checkpoints/P3_P4_dev.md`. Design: `docs/design.md`. Diagrams: `docs/architecture.md`.

## Open blockers
1. **Fine-tuning run** on the training PC (`docs/training_handoff.md`). Required for compliance.
2. **Docker container**: build and run verified locally after two fixes (see `docs/checkpoints/P1.md`);
   the offline (`--network none`) run is still open. Image deleted to free C:; Docker's disk file is on C:.
   **Ask the user before any Docker build** (writes about 3 GB into C:\Users\SCM Testing\AppData\Local\Docker\wsl\disk\docker_data.vhdx).
3. **No public host** (`docs/hosting_lock.md`).
4. **Heads have no public storage**: clean builds are detection-only until they get a URL.
5. Negative (unsupported-image) suite not collected; reject threshold is development-only.
6. Reference thumbnails withheld: image rights undecided (identifiers shown instead).
7. `gh` CLI missing (PR later); team names/USNs unknown.

## When best_finetuned.pt arrives (copy to D:/semevia_work/store/runs/effb0_r1/)
```bash
CK=D:/semevia_work/store/runs/effb0_r1/best_finetuned.pt
python -c "import json;print(json.load(open('D:/semevia_work/store/runs/effb0_r1/summary.json'))['fine_tuning_requirement_met'])"
python scripts/cache_features.py --features learned --backbone $CK --partitions train tune
# set learned.backbone and calibration.yaml backbone to the printed ckpt_<sha12> tag, then:
python scripts/fit_heads.py --head learned
python scripts/calibrate.py --development --mode hybrid      # or deep, if it is clearly better
# extend promote_bundle.py for checkpoint backbones (export state_dict), then promote and run pytest
```
Every cache, head, calibration and the bundle must be regenerated (cache invalidation matrix).

## Environment (outside Git)
* Training venv: `D:/semevia_work/venv` (Python 3.11.9), lock in `requirements.lock`.
* Data root: `D:/semevia_work/raw/StanfordCars/stanford_cars` (git commit c7421951 of
  jhpohovey/StanfordCars). Set `SEMEVIA_DATA_ROOT` to it.
* Set `TMP`/`TEMP` to `D:\semevia_work\tmp` while C: is short of space.
* Release weights: `python -m src.release fetch` (downloads + verifies YOLO11n).

## Exact next commands
```bash
export SEMEVIA_DATA_ROOT=D:/semevia_work/raw/StanfordCars/stanford_cars
D:/semevia_work/venv/Scripts/python -m pytest
D:/semevia_work/venv/Scripts/python scripts/prepare_data.py --config configs/data.yaml   # reproduces manifests byte-for-byte
docker compose up --build    # after Docker storage is on D:
```

## Single next bounded task
**The GPU / large-storage PC takes over the heavy work: follow `docs/runbook_other_pc.md` step by step**
(it ends with a ready prompt for Claude Code on that PC). The laptop stops committing while that PC works.

Code completed for that run (fixture-tested, guarded): checkpoint promotion + `artifacts/release_config.json`,
`scripts/freeze.py` (refuses the development backbone), `scripts/calibrate.py --final`, freeze-fingerprint
guards in `scripts/evaluate.py` (calibration/test locked until the freeze), `scripts/analyze_results.py`
(viewpoint subgroups + rule-based failures), `scripts/evaluate_negatives.py`, negative manifest templates.

### Remaining for completion
| Item | Who / where |
|---|---|
| Fine-tuning run, rebuild bundle on it (runbook 2-3) | GPU PC |
| P5 freeze, final conformal calibration (runbook 5) | GPU PC |
| Official test run, stress test, analysis, eval file (runbook 6) | GPU PC |
| Publish model files as a GitHub Release, fill URLs (runbook 7) | GPU PC (needs repo write + `gh` or web) |
| Docker image, offline check, deployment and release checks (runbook 8-9) | GPU PC + chosen host |
| Choose an always-on public host and billing | Team |
| Collect the negative suite (`docs/negative_suite.md`) | Team (licensed images with provenance) |
| Review agent viewpoint labels (`reports/viewpoint_labels.csv`) | Team |
| Team names and USNs (README, eval file first line) | Team |
| Thumbnail rights decision for references | Team |
| Demo rehearsal (3 minutes) and viva preparation | Team |
| Pull request into `main` (remote has no `main` yet) | Team decision |

## File ownership
See `docs/ownership.md`.

## Commit / push record
(filled in below after each push)
- 2026-11-06 P0/P1 checkpoint: commits 6c265d5, 83a18f4, 15d44d3, b446a65 pushed to origin/semevia/implementation (push succeeded). No gate tag yet: P1 container run and public deploy are open.
- 2026-11-06 partial P2: commits 00a6e22, e275c11, 1a9e948 pushed to origin/semevia/implementation (push succeeded). Fine-tuning still pending on the training PC.
- 2026-11-06 development P3/P4: commits 27b4dec, ecd7c2c, 31aa668, e34f645, 6140788, a738562, 8e612b3 pushed (push succeeded). No gate tags: fine-tuning, container run and hosting open.
