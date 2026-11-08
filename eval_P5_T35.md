1RUA24CSE0051,1RUA24CSE0097

# SEMEVIA comparative evaluation (PS5, T35)

Status: Bundle `ens_ckpt_109253a42d72_461a1a1755` (iteration r4): stock COCO YOLO11n detector + fine-tuned three-model ensemble: ConvNeXt-Base 384 px (convnext_b_r4, tune top-1 0.9558) + EfficientNetV2-S 384 px (effv2s_r4, tune top-1 0.9546) + DINOv2 ViT-B/14 336 px (dinov2_b_r4, tune top-1 0.9534); encoder runtime `onnx_fp32`, hybrid head runtime `onnx_int8`, served heads deep `deep_pool` / hybrid `hybrid_pool_w0`; reject rule: max probability only, the open-set search on tune chose no similarity threshold (`artifacts/production_freeze.json`); calibration kind `final`. The production pipeline was frozen (`artifacts/production_freeze.json`: mode `hybrid`, model fingerprint `41ce23d8a05dcd69`, bundle `ens_ckpt_109253a42d72_5ec21584b7`) before this bundle's test run; the final calibration was then added, which changes the bundle id but not the model fingerprint. Final values below come from the official Stanford Cars test split (8,041 images), evaluated once end to end for this bundle after its freeze. The same split was used earlier: 4 end-to-end run(s) of superseded iterations and 2 ground-truth-crop run(s) of superseded bundles (files `reports/e2e_test_*.json`, `reports/oracle_test_*.json`; see Model iterations). This run is end-to-end test use number 5, pre-registered in NEXT.md "Iteration v2 (r4) decision record". The ground-truth-crop oracle study of this bundle (`reports/oracle_test_ens_ckpt_109253a42d72_461a1a1755.json`, 8,041 test images) is a further use of the test split, ground-truth-crop test use number 3; it is pre-registered in NEXT.md "Iteration v2 (r4) decision record", added to that record on 2026-11-08 as an amendment to the record written 2026-11-07, before any r4 test number existed; no decision depends on it. The 392-image test stress subset has been run for 5 bundle(s) and the 40 held-out negatives for 4 (`reports/robustness_stress_test_*.json`, `reports/negatives_test_*.json`). A few test images are also posted by smoke checks (`scripts/check_container.py`, two pytest tests) and re-scored for the failure cases (`scripts/analyze_results.py`); none of these informs a decision. Tune-split numbers are selection-set diagnostics and are optimistic. For this iteration the tune split also chose the members' epochs, the detector candidate, the fusion family and classical weight, and the open-set threshold pair, so its tune numbers are more optimistic than earlier ones (`reports/select_r4_tune.json`: Tune chose the epochs, detector and fusion, so these numbers are optimistic; the release rule uses the standard evaluate.py tune run of the chosen bundle).

Fine-tuning: 3 ensemble members, each fine-tuned separately on the train split; each member's released checkpoint is its best fine-tuning epoch by tune top-1 (training configs `configs/train*.yaml`, summaries in `reports/training/`):

| Member run | Architecture | Pretrained weights | Input px | FT epochs completed / planned | Stop | Best FT epoch | Checked pretrained blocks changed | Best tune top-1 (training eval) | Own-classifier tune top-1 / top-5 (heads report) | Tune T | Embed dim | Source |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `convnext_b_r4` | ConvNeXt-Base | ImageNet weights | 384 | 24 / 30 | early stopping on tune | 16 | features.0.7 | 0.9558 | 0.9558 / 0.9975 | 0.6326 | 1024 | `reports/training/convnext_b_r4_summary.json` |
| `effv2s_r4` | EfficientNetV2-S | ImageNet weights | 384 | 23 / 30 | early stopping on tune | 15 | features.0.7 | 0.9546 | 0.9546 / 0.9951 | 0.7094 | 1280 | `reports/training/effv2s_r4_summary.json` |
| `dinov2_b_r4` | DINOv2 ViT-B/14 | `facebook/dinov2-base` (self-supervised DINOv2, not ImageNet labels) | 336 | 24 / 25 | early stopping on tune | 16 | features.vit.encoder.layer.11 | 0.9534 | 0.9521 / 0.9951 | 0.6309 | 1536 | `reports/training/dinov2_b_r4_summary.json` |

The two tune top-1 columns use different protocols (the training script's evaluation of the network's own classifier during training vs the same classifier on the cached tune features used by the heads report, `scripts/fit_heads.py`) and must not be mixed; they differ for `dinov2_b_r4` 0.9534 vs 0.9521. Fine-tuning requirement met by every member: True.
Figure: `reports/figures/training_tune_top1.png`.

Test protocol: end-to-end on every test image (8041 images, manifest `5eb7f6150857`); a prediction counts only if the runtime-selected box has IoU >= 0.5 with the annotation and the class is right (misses count as failures). Classical mode uses the contour-proposal box; deep and hybrid use the stock COCO YOLO11n primary target. Source `reports/e2e_test_ens_ckpt_109253a42d72_461a1a1755.json`.

Dataset: Stanford Cars, 16,185 images in 196 categories (49 makes, model years 1991-2012); official split 8,144 train / 8,041 test. Every image's bounding box and make/model/year label are used. The official train split is divided by a fixed seed into train 6,514 / tune 815 / calibration 815; the test split is only used for the runs listed here (`reports/data_audit.json`).

Preprocessing: uploads are checked (at most 10 MB and 25 MP, formats JPEG, PNG, WEBP, BMP, MPO), EXIF-rotated, flattened to RGB and capped at a 1600 px long edge. The detected box is expanded by 5% and cropped. Classical branch: grayscale, Gaussian blur (kernel 5), Canny (50/150), morphological close, external contours, all on a 256 px aspect-preserving resize; HOG and uniform LBP on a 128x128 grayscale ROI; HSV histograms normalised per channel (1816 features, version `hc_v1`, standardised before the heads). Deep branch: square resize to each encoder's training input size (384 / 384 / 336 px for ConvNeXt-Base, EfficientNetV2-S, DINOv2 ViT-B/14) and ImageNet mean/std normalisation.

Role of the classical branch: it gives the interpretable views and measurements shown in the app and a fully classical mode (contour box plus handcrafted features); the served hybrid head `hybrid_pool_w0` adds the classical head's logits to the pooled member logits with weight 0 (chosen by the pre-registered rule on tune end-to-end top-1, detector A, `reports/select_r4_tune.json`: `hybrid_pool_w0` 95.5% (778/815), `hybrid_pool_w0.05` 95.5% (778/815), `hybrid_pool_w0.1` 95.3% (777/815), `hybrid_pool_w0.2` 95.2% (776/815); `hybrid_pool_w0` tied with `hybrid_pool_w0.05` and the tie went to the first listed head); the weight is 0, so the served hybrid head comes from the same joblib as the served deep head (sha256 `b30b6bfc0ce6`), but only the hybrid head is served as its derived `onnx_int8` graph (hybrid head runtime, section 4) while deep uses the joblib, so deep and hybrid results are identical apart from INT8 rounding (test end-to-end top-5 deep 7939/8041 vs hybrid 7940/8041, `reports/e2e_test_ens_ckpt_109253a42d72_461a1a1755.json`), and the classical branch only drives classical mode and the views. Fusion-(i) heads that concatenate PCA handcrafted features with the fine-tuned encoders' embeddings are reported as candidates (sections 1 and 7); their stress-condition effect is not measured.

## Model iterations (each evaluated once on test after its own freeze)

| Iteration | Backbone | Detector | Encoder runtime | Hybrid head | Reject rule | Production mode | Tune E2E production top-1 | Hybrid E2E top-1 | Deep E2E top-1 | Hybrid E2E top-5 | Source |
|---|---|---|---|---|---|---|---|---|---|---|---|
| r1 (superseded) | fine-tuned EfficientNet-B0 (effb0_r1, best fine-tuning epoch 6 of 6 completed, best tune top-1 0.7644) | A | torch | sklearn FP32 | prob | hybrid | 75.6% (616/815) | 74.4% | 75.1% | 93.2% | `reports/e2e_test_ft_ckpt_2339418979e1_0920511710.json` |
| r2 (superseded) | fine-tuned EfficientNet-B0 (effb0_r2, best fine-tuning epoch 12 of 18 completed, best tune top-1 0.9166) | A | torch | sklearn FP32 | prob | hybrid | 89.7% (731/815) | 89.6% | 89.6% | 97.2% | `reports/e2e_test_ft_ckpt_4f3584f597d5_9662c2e703.json` |
| r3 (superseded) | fine-tuned EfficientNet-B0 (effb0_r3, best fine-tuning epoch 21 of 24 completed, best tune top-1 0.9485) | A | torch | sklearn FP32 | prob | hybrid | 93.1% (759/815) | 91.8% | 91.8% | 98.0% | `reports/e2e_test_ft_ckpt_98b1fb55cc6e_5d755416fd.json` |
| r3-int8 (superseded) | fine-tuned EfficientNet-B0 (effb0_r3, best fine-tuning epoch 21 of 24 completed, best tune top-1 0.9485) | A | torch | ONNX INT8 (row-wise) | prob | hybrid | 93.1% (759/815) | 91.8% | 91.8% | 98.0% | `reports/e2e_test_ft_ckpt_98b1fb55cc6e_f3734d4f40.json` |
| r4 (current) | fine-tuned three-model ensemble: ConvNeXt-Base 384 px (convnext_b_r4, tune top-1 0.9558) + EfficientNetV2-S 384 px (effv2s_r4, tune top-1 0.9546) + DINOv2 ViT-B/14 336 px (dinov2_b_r4, tune top-1 0.9534) | A | onnx_fp32 | ONNX INT8 (row-wise) `hybrid_pool_w0` | prob | hybrid | 95.5% (778/815) | 94.7% | 94.7% | 98.7% | `reports/e2e_test_ens_ckpt_109253a42d72_461a1a1755.json` |

Detector letters: A = stock COCO YOLO11n; B = YOLO11n fine-tuned on the train-split Stanford boxes; C = COCO YOLO11n vehicle gate with boxes refined by the fine-tuned YOLO11n. The tune column is the standard tune end-to-end run of the bundle each freeze was made from (`reports/e2e_tune_<bundle>.json`), so the tune-to-test gap is visible per iteration.

How the iterations came about, in order (each later iteration was designed after the previous one's test result was known, so each carries a decision record in `NEXT.md` written before its own test run):

* r2: full-network instead of last-stage fine-tuning (`configs/train_v2.yaml` says why). Its decision record ("Iteration r2 decision record") fixed, before its test run, that it replaces r1 whatever its test result, that hybrid stays the production mode, and that its freeze uses the tune negative suite.
* r3: r2's recipe at 320 px input instead of 224 (`configs/train_v3.yaml`). Its decision record ("Iteration r3 decision record") was written before r3 was trained and released r3 only if its tune end-to-end hybrid top-1 beat r2's by at least one point; otherwise r3 would never have touched the test split. The outcome was recorded before the test run (`reports/e2e_tune_<r3 bundle at freeze>.json`).
* r3-int8: r3 with one change, the hybrid head's final linear layer served as a row-wise ONNX INT8 graph derived from the released joblib (PS5 item 4.6). Its decision record ("Iteration r3-int8 decision record") was committed before any per-image, end-to-end, calibration or test INT8 number existed and releases it whatever its test result once five pipeline checks pass; temperature, reject threshold and conformal q were re-derived from INT8 logits on tune and calibration data only.
* r4: three separately fine-tuned members (ConvNeXt-Base, EfficientNetV2-S, DINOv2 ViT-B/14; backbone tag `ckpt_109253a42d72`) in one bundle. Its decision record ("Iteration v2 (r4) decision record" in `NEXT.md`) was written before any r4 result existed and fixed the detector, fusion and open-set selection rules and the release rule below. Tune selection (`reports/select_r4_tune.json`): detector A (stock COCO YOLO11n), fusion family (ii), production head `hybrid_pool_w0` (mode `hybrid`). Selection matrix: section 3; open-set rule: section 6; ONNX encoder and INT8 head: section 4.
* The reject rule changed across iterations (from the freeze files: r1: threshold 0.3, negatives used False; r2: threshold 0.4, negatives used True; r3: threshold 0.5, negatives used True; r3-int8: threshold 0.5, negatives used True; current: threshold 0.4 (open-set search: no similarity threshold chosen), negatives used True).

Release rule (NEXT.md "Iteration v2 (r4) decision record", fixed before any r4 result):

* (1) tune end-to-end production (`hybrid`) top-1 95.5% (778/815) (`reports/e2e_tune_ens_ckpt_109253a42d72_5ec21584b7.json`, the standard `scripts/evaluate.py` tune run) vs threshold r3-int8 759/815 (`reports/e2e_tune_ft_ckpt_98b1fb55cc6e_0d835360cc.json`) + ceil(1.5% x 815) = 759 + 13 = 772: passed True. Tune also chose the epochs, detector and fusion, so this number is optimistic.
* (2) pipeline checks: stage-B steps in `reports/r4_release_rule.json` (dev_calibration, promote_sklearn_torch, onnx_acceptance_reused, int8_study, promote_runtimes, int8_parity_tune16, verify, evaluate_tune, negatives_tune) all passed: True; stage-C record (`reports/r4_stage_c_result.json`, container serving bundle `ens_ckpt_109253a42d72_5ec21584b7`): full pytest 125 tests, 0 failures, 0 errors, 0 skipped (ok True), release verify ok True, container ready True, INT8 head byte-identical in the Linux container True (stage-C rule (2) flag True): passed True.
* (3) local container latency (`reports/latency_r4_ens_ckpt_109253a42d72_5ec21584b7.json`): server p50 1513 ms; rule 'server p50 <= 2000 ms (container, 2 CPUs, SEMEVIA_TORCH_THREADS=2)': passed True.
* Verdict: all three parts passed, so r4 replaces r3-int8 and gets its single end-to-end test run.

Heads, calibration and freeze were redone on tune/calibration data for every iteration before its single end-to-end test run. All 5 test results are reported; all numbers below are for the current iteration.

## 1. Classification performance (Top-1 and Top-5)

Final, official test:

| Mode | End-to-end top-1 | End-to-end top-5 | Matched-primary top-1 | Predicted-crop top-1 |
|---|---|---|---|---|
| classical | 6.3% (507/8041) | 14.8% (1192/8041) | 10.0% (507/5090) | 8.4% (519/6164) |
| deep | 94.7% (7614/8041) | 98.7% (7939/8041) | 95.5% (7614/7971) | 95.4% (7627/7992) |
| hybrid | 94.7% (7614/8041) | 98.7% (7940/8041) | 95.5% (7614/7971) | 95.4% (7627/7992) |

Standard Stanford Cars protocol on the same frozen model (classify the ground-truth car region, no detector; the usual way published results are reported; `reports/oracle_test_ens_ckpt_109253a42d72_461a1a1755.json`). The ground-truth-crop oracle study of this bundle (8,041 test images) is a further use of the test split, ground-truth-crop test use number 3; it is pre-registered in NEXT.md "Iteration v2 (r4) decision record", added to that record on 2026-11-08 as an amendment to the record written 2026-11-07, before any r4 test number existed; no decision depends on it.

| Mode | Top-1 (ground-truth crop) | Top-5 (ground-truth crop) |
|---|---|---|
| classical | 19.6% (1573/8041) | 40.9% (3285/8041) |
| deep | 95.5% (7678/8041) | 99.6% (8006/8041) |
| hybrid | 95.5% (7678/8041) | 99.6% (8006/8041) |

Comparison: on test the highest end-to-end top-1 is **deep and hybrid** (94.7%); deep minus hybrid is +0.00 pt top-1 and -0.01 pt top-5. Classical-only is far behind (6.3% top-1): its contour box is often wrong (section 2) and handcrafted features alone separate few of the 196 classes. The production mode `hybrid` was fixed before this bundle's test run (decision record in `NEXT.md`): on the tune split deep 778 vs hybrid 778 of 815 images (selection pass: best deep `deep_pool` minus best hybrid `hybrid_pool_w0` = +0.00 pt; rule: hybrid unless deep is ahead by >= 0.5 pt; `reports/select_r4_tune.json`). It was not changed after seeing test results.

Uncertainty (95% intervals from 2000 image-level bootstrap resamples of the saved test predictions; no new inference; `reports/extra_test_ens_ckpt_109253a42d72_461a1a1755.json`): end-to-end top-1 classical 6.3% [5.8%, 6.8%], deep 94.7% [94.2%, 95.2%], hybrid 94.7% [94.2%, 95.2%]. Paired deep minus hybrid top-1: +0.00 pt [+0.00, +0.00] pt, the served deep and hybrid heads come from the same file and hybrid is served as its `onnx_int8` graph, so they are identical apart from INT8 rounding (top-1 agreement 99.99%, 7991/7992 images scored in both).

Paired comparison with the previous iteration r3-int8 on the same 8,041 test images (`reports/compare_test_ft_ckpt_98b1fb55cc6e_f3734d4f40_vs_ens_ckpt_109253a42d72_461a1a1755.json`, `scripts/compare_runs.py --kind iteration`: re-scores the two saved test prediction files, no new test use): production-mode end-to-end top-1 91.8% (r3-int8) vs 94.7% (r4), difference +2.87 pt (paired bootstrap 95% CI +2.39 to +3.31); images correct under only one: 64 r3-int8-only vs 295 r4-only (exact McNemar p = 1.45e-36); modes with identical logits in both runs: classical.

Development, tune split (815 images, same protocol; `reports/e2e_tune_ens_ckpt_109253a42d72_5ec21584b7.json`):

| Mode | End-to-end top-1 | End-to-end top-5 | Matched-primary top-1 | Predicted-crop top-1 |
|---|---|---|---|---|
| classical | 6.5% (53/815) | 13.0% (106/815) | 10.5% (53/507) | 8.5% (54/634) |
| deep | 95.5% (778/815) | 99.3% (809/815) | 96.2% (778/809) | 96.2% (780/811) |
| hybrid | 95.5% (778/815) | 99.3% (809/815) | 96.2% (778/809) | 96.2% (780/811) |

Oracle-crop diagnostic (annotation crops, tune, used for head selection): classical 18.7% / 38.2%; deep (`deep_pool`) 96.2% / 100.0%; hybrid (`hybrid_pool_w0`) 96.2% / 100.0% (top-1 / top-5; `reports/heads_tune_ckpt_109253a42d72.json`, `reports/classical_tune.json`).

Fusion candidates (tune annotation crops, used for head selection; `reports/heads_tune_ckpt_109253a42d72.json`). Family (i): one logistic head on the concatenated member embeddings (hybrid adds PCA handcrafted features); family (ii): the members' own classifiers combined as recorded in the spec, with the classical head's logits added at the listed weight:

| Head | Fusion | Classical weight | Input dim | Tune top-1 | Tune top-5 | Tune NLL | Served as |
|---|---|---|---|---|---|---|---|
| `deep` | (i) concatenated embeddings | - | 3840 | 96.0% | 99.9% | 0.231 | - |
| `hybrid` | (i) concatenated embeddings | - | 3904 | 96.0% | 99.8% | 0.231 | - |
| `hybrid_equal_variance` | (i) concatenated embeddings | - | 3904 | 95.8% | 99.9% | 0.307 | - |
| `hybrid_no_hog` | (i) concatenated embeddings | - | 3889 | 96.0% | 99.9% | 0.229 | - |
| `hybrid_no_color_texture` | (i) concatenated embeddings | - | 3904 | 95.7% | 99.9% | 0.281 | - |
| `hybrid_no_geometry` | (i) concatenated embeddings | - | 3904 | 96.0% | 99.9% | 0.231 | - |
| `deep_pool` | (ii) log-linear pooling of member classifiers | 0 | 3840 | 96.2% | 100.0% | 0.216 | deep |
| `hybrid_pool_w0` | (ii) log-linear pooling of member classifiers | 0 | 3840 | 96.2% | 100.0% | 0.216 | hybrid |
| `hybrid_pool_w0.05` | (ii) log-linear pooling of member classifiers | 0.05 | 5656 | 96.0% | 100.0% | 0.216 | - |
| `hybrid_pool_w0.1` | (ii) log-linear pooling of member classifiers | 0.1 | 5656 | 96.0% | 99.9% | 0.217 | - |
| `hybrid_pool_w0.2` | (ii) log-linear pooling of member classifiers | 0.2 | 5656 | 96.0% | 99.9% | 0.219 | - |
| ConvNeXt-Base alone (own classifier) | single member | - | 1024 | 95.6% | 99.8% | - | - |
| EfficientNetV2-S alone (own classifier) | single member | - | 1280 | 95.5% | 99.5% | - | - |
| DINOv2 ViT-B/14 alone (own classifier) | single member | - | 1536 | 95.2% | 99.5% | - | - |
| previous iteration r3-int8: hybrid on fine-tuned EfficientNet-B0 (effb0_r3, best fine-tuning epoch 21 of 24 completed, best tune top-1 0.9485) (`reports/heads_tune_ckpt_98b1fb55cc6e.json`) | (i) | - | 1344 | 94.2% | 98.8% | 0.462 | - |

Notes (generated): gain of the best fused head `deep_pool` over the best single member (ConvNeXt-Base): +0.61 pt; `hybrid_pool_w0` has the same sha256 as `deep_pool` (`artifacts` block of the heads report), so the served deep and hybrid heads are one file.
These are annotation-crop numbers; the selection used the end-to-end tune matrix in section 3.

## 2. Object localization (IoU)

Final, official test (one-to-one: the runtime-selected box vs the single annotated car):

| Path (mode) | Mean IoU (valid boxes) | Mean IoU (0 for misses) | Recall@0.50 | No box | Wrong target |
|---|---|---|---|---|---|
| contour proposal (classical) | 0.680 | 0.521 | 63.3% (5090/8041) | 1877 | 1074 |
| stock COCO YOLO11n primary target (hybrid) | 0.944 | 0.939 | 99.1% (7971/8041) | 49 | 21 |

Development, tune (`reports/e2e_tune_ens_ckpt_109253a42d72_5ec21584b7.json`):

| Path (mode) | Mean IoU (valid boxes) | Mean IoU (0 for misses) | Recall@0.50 | No box | Wrong target |
|---|---|---|---|---|---|
| contour proposal (classical) | 0.666 | 0.518 | 62.2% (507/815) | 181 | 127 |
| stock COCO YOLO11n primary target (hybrid) | 0.944 | 0.939 | 99.3% (809/815) | 4 | 2 |

## 3. Object detection (mAP)

Final, official test: 196-category COCO AP (pycocotools bbox), at most one classified prediction per image, score = localisation score x top-1 probability:

| Mode | 196-category AP50 | 196-category AP50:95 | Predictions / ground truth |
|---|---|---|---|
| classical | 0.027 | 0.020 | 6164 / 8041 |
| deep | 0.928 | 0.857 | 7992 / 8041 |
| hybrid | 0.928 | 0.857 | 7992 / 8041 |

Generic vehicle AP of candidate A (stock COCO YOLO11n, all car/bus/truck detections as one category, the released detector), tune only (the detector evaluator does not run on test): AP50 0.847, AP50:95 0.771 (`reports/detector_tune.json`). Unannotated background cars count as false positives.

### Detector candidates (r4, tune only)

Detector and fusion selection on the tune split (`reports/select_r4_tune.json`, 815 tune photos, manifest `0f54c77a26c9`; cells are end-to-end top-1 (box IoU >= 0.5 with the annotation AND class right; misses count) numerators; NEXT.md "Iteration v2 (r4) decision record"):

| Detector | `deep` (i) | `hybrid` (i) | `deep_pool` (ii) | `hybrid_pool_w0` (ii) | `hybrid_pool_w0.05` (ii) | `hybrid_pool_w0.1` (ii) | `hybrid_pool_w0.2` (ii) | Tune negatives with a target box | Eligible |
|---|---|---|---|---|---|---|---|---|---|
| A (chosen): stock COCO YOLO11n (r3) | 775/815 | 775/815 | 778/815 | **778/815** | 778/815 | 777/815 | 776/815 | 17 | yes |
| B: fine-tuned single-class YOLO11n | 780/815 | 780/815 | 784/815 | 784/815 | 784/815 | 783/815 | 781/815 | 29 | no |
| C: A's candidates with each box replaced by B's highest-scoring box with IoU >= 0.5 to it, then the target policy | 775/815 | 775/815 | 778/815 | 778/815 | 778/815 | 777/815 | 775/815 | 17 | yes |

Rule outcome (generated from the report): detector A (eligible: A, C); best hybrid head `hybrid_pool_w0`, best deep head `deep_pool`, deep minus hybrid +0.00 pt; production head `hybrid_pool_w0` (mode `hybrid`, fusion family (ii)); served heads deep `deep_pool`, hybrid `hybrid_pool_w0`.

Notes (generated): the highest top-1 in the matrix was detector B (784/815, `deep_pool`), ineligible under the negative rule (29 tune negatives with a target box vs 17 for A); on the fusion-(i) hybrid head that decides the detector, C tied A (775/815); the tie went to the earlier letter (A); on detector A, `hybrid_pool_w0` tied `hybrid_pool_w0.05` (778/815); the pre-registered rule fixed only ties between families (ties go to (i)), so the within-family tie went to the first listed head (`hybrid_pool_w0`), a script choice; from the report: Tune chose the epochs, detector and fusion, so these numbers are optimistic; the release rule uses the standard evaluate.py tune run of the chosen bundle.
Figure: `reports/figures/select_r4_tune.png`.

Fine-tuned detector used by candidates B and C (run `yolo11n_cars_r4`, `reports/training/detector_yolo11n_cars_r4_summary.json`, `reports/training/detector_yolo11n_cars_r4_results.csv`): YOLO11n started from the stock COCO weights (sha256 `0ebbc80d4a76`) and trained on the train-split Stanford boxes (6,514 train / 815 tune images, `reports/training/detector_yolo11n_cars_r4_dataset_info.json`), single class True, imgsz 640, batch 32, optimizer AdamW lr0 0.001, cosine LR True, mosaic 1.0, patience 15; 60 of 60 planned epochs ran, validation (and the best.pt choice) on the tune split. Epoch with the highest tune mAP50-95: 48 (mAP50 0.995, mAP50-95 0.946, precision 1.000, recall 1.000); last epoch 60 (mAP50 0.995, mAP50-95 0.942, precision 1.000, recall 1.000). best.pt sha256 `6b2179fa5068` matches the selection report. These are single-class car AP values on tune with the best epoch chosen on tune (optimistic), not comparable with the 3-class COCO generic AP above.
Detector evaluator on tune for the fine-tuned candidates: candidate B: AP50 1.000, AP50:95 0.942 (`reports/detector_tune_B.json`); candidate C: AP50 0.847, AP50:95 0.795 (`reports/detector_tune_C.json`).
Figure: `reports/figures/detector_r4_training.png`.

## 4. Model efficiency (model size and inference time)

Release bundle files (`artifacts/release_manifest.json`, bundle `ens_ckpt_109253a42d72_461a1a1755`):

| File | Size |
|---|---|
| yolo11n.pt | 5.6 MB |
| backbone_ckpt_109253a42d72.pth | 781.4 MB |
| head_classical.joblib | 1.5 MB |
| head_deep.joblib | 6.0 MB |
| head_hybrid.joblib | 6.0 MB |
| head_hybrid_int8.onnx | 0.8 MB |
| encoder_fp32.onnx | 777.6 MB |
| reference_index.npz | 4.6 MB |
| reference_index.json | 0.3 KB |
| calibration_final.json | 1.9 KB |
| **total (sum of manifest entries)** | **1583.4 MB** |
| **total, distinct files (by sha256)** | **1577.4 MB** |

Duplicates in the manifest: `head_deep.joblib` and `head_hybrid.joblib` are the same file (sha256 `b30b6bfc0ce6`).

Both encoder files are listed: classification runs on `encoder_fp32.onnx` (encoder runtime `onnx_fp32`), which is exported from the PyTorch checkpoint `backbone_ckpt_109253a42d72.pth` (manifest `source` of the ONNX file).

Offline test-run timing (Intel(R) Core(TM) i7-14650HX CPU, 12 torch threads, 24 logical cores; offline batch timing, not user-visible latency): detector p50 38.7 ms, p95 53.8 ms per image; features + heads 586.5 ms per crop (mean, batched).

ONNX FP32 encoder acceptance (`reports/onnx_parity_r4_ckpt_109253a42d72.json`, 815 tune annotation crops, 12 threads): max |embedding diff| vs PyTorch 4.53e-05 (rule: max abs embedding diff <= 1e-3 and all argmax equal); `deep_pool` argmax equal on 815/815, max logit diff 1.96e-05; `hybrid_pool_w0` argmax equal on 815/815, max logit diff 1.96e-05; served heads checked: True; passed: True; deployed encoder runtime `onnx_fp32`. The reference index was built from the cached PyTorch train embeddings (`scripts/build_references.py`) and is used unchanged under ONNX; the parity bound above covers the difference.

INT8 linear head (`reports/optimization_head_hybrid_ckpt_109253a42d72.json`, row_wise scoring of 815 tune annotation crops): the hybrid head's final linear layer as an ONNX graph, 3.01 MB (FP32) -> 0.75 MB (INT8), tune top-1 96.2% (sklearn FP32) -> 96.2% (INT8), top-1 agreement with FP32 100.0%, max centred logit difference 0.058; head-only latency p50 37 us (ONNX FP32) vs 19 us (INT8) (Intel(R) Core(TM) i7-14650HX CPU, 2 torch threads, 24 logical cores, 200 runs) (passes the policy: True). The head is a tiny part of end-to-end time; no meaningful end-to-end speed gain is claimed from it. INT8 results depend on the CPU instruction set; head-only latency measured on the hardware named with it. **Deployed:** the release serves this INT8 graph for the hybrid (production) head, derived from the bundle's head joblib and pinned by sha256 (`eea3308bb5a0`); calibration, reject threshold and the test results above are for the INT8 head.

No FP32-head test comparison exists for this iteration (one test run, with the shipped INT8 head).

INT8 parity on `tune[0:16]` (`tests/test_head_int8.py::test_int8_head_parity_on_real_tune_crops`, recorded in `reports/r4_release_rule.json`): passed True, JUnit tests 1, failures 0, errors 0, skipped 0; INT8 head accepted: True.

Released and frozen runtime: encoder `onnx_fp32`, precision `fp32`, hybrid head `onnx_int8` (deployed optimisation); ONNX FP32 encoder deployed (acceptance above).

The public URL (https://semevia.web.app) still serves bundle `ft_ckpt_98b1fb55cc6e_f3734d4f40` (a superseded iteration); its acceptance timings (`reports/release_acceptance.json`) are not this bundle's.

Release rule (3), local container (`reports/latency_r4_ens_ckpt_109253a42d72_5ec21584b7.json`, bundle `ens_ckpt_109253a42d72_5ec21584b7`, 30 tune photos, encoder `onnx_fp32`, head runtime classical `sklearn`, deep `sklearn`, hybrid `onnx_int8`): server p50 1513 ms, p95 1624 ms, max 1701 ms; client p50 1532 ms, p95 1641 ms; rule 'server p50 <= 2000 ms (container, 2 CPUs, SEMEVIA_TORCH_THREADS=2)': passed True.

## 5. Robustness under varying conditions

Final: 392-image predeclared test stress subset (seeded, stratified, up to 2 images per class), conditions applied to stored pixels before detection (`reports/robustness_stress_test_ens_ckpt_109253a42d72_461a1a1755.json`). Caveat from the report: Synthetic, fixed conditions applied before detection (design choices, not a standard benchmark). Artificial darkening is not real night imagery; downsampling is not distance. The released model was trained with random downscaling and random erasing (training_augmentations), which resemble the downsample and occlusion conditions; gains there are partly in-distribution.

Training augmentations of the released members (from the report): `convnext_b_r4`: downscale_p 0.2, downscale_range [0.2, 0.6], erase_p 0.25, erase_area [0.02, 0.25]; `dinov2_b_r4`: downscale_p 0.2, downscale_range [0.2, 0.6], erase_p 0.25, erase_area [0.02, 0.25]; `effv2s_r4`: downscale_p 0.2, downscale_range [0.2, 0.6], erase_p 0.25, erase_area [0.02, 0.25].

Previous iteration (r3-int8) on the same subset: `reports/robustness_stress_test_ft_ckpt_98b1fb55cc6e_f3734d4f40.json`.

| Condition | Mode | E2E top-1 | Change vs clean | Box recall@0.5 | r3-int8 E2E top-1 |
|---|---|---|---|---|---|
| clean | classical | 4.8% | +0.0 pt | 63.3% | 4.8% |
| clean | deep | 93.4% | +0.0 pt | 99.0% | 91.8% |
| clean | hybrid | 93.4% | +0.0 pt | 99.0% | 92.3% |
| bright_0.5 | classical | 4.1% | -0.8 pt | 68.4% | 4.1% |
| bright_0.5 | deep | 93.1% | -0.3 pt | 99.0% | 91.6% |
| bright_0.5 | hybrid | 93.1% | -0.3 pt | 99.0% | 91.6% |
| bright_1.5 | classical | 3.8% | -1.0 pt | 58.2% | 3.8% |
| bright_1.5 | deep | 93.1% | -0.3 pt | 99.5% | 90.6% |
| bright_1.5 | hybrid | 93.1% | -0.3 pt | 99.5% | 90.1% |
| down_0.50 | classical | 4.8% | +0.0 pt | 65.1% | 4.8% |
| down_0.50 | deep | 93.6% | +0.3 pt | 99.2% | 91.6% |
| down_0.50 | hybrid | 93.6% | +0.3 pt | 99.2% | 91.3% |
| down_0.25 | classical | 3.1% | -1.8 pt | 50.8% | 3.1% |
| down_0.25 | deep | 89.3% | -4.1 pt | 97.2% | 77.6% |
| down_0.25 | hybrid | 89.3% | -4.1 pt | 97.2% | 77.0% |
| occl_0.15 | classical | 2.6% | -2.3 pt | 64.0% | 2.6% |
| occl_0.15 | deep | 91.6% | -1.8 pt | 98.7% | 86.2% |
| occl_0.15 | hybrid | 91.8% | -1.5 pt | 98.7% | 86.0% |
| occl_0.30 | classical | 2.0% | -2.8 pt | 63.3% | 2.0% |
| occl_0.30 | deep | 86.7% | -6.6 pt | 95.2% | 70.2% |
| occl_0.30 | hybrid | 86.7% | -6.6 pt | 95.2% | 70.4% |

Natural viewpoint subgroups: 60 seeded random test photos (disjoint from the stress subset), viewpoint labelled by an agent before any test result existed, team review pending (`reports/viewpoint_labels.csv`; `reports/analysis_test_ens_ckpt_109253a42d72_461a1a1755.json`). Descriptive; small and imbalanced groups (labelled before results).

| Viewpoint | Photos | deep E2E top-1 | deep E2E top-5 | hybrid E2E top-1 | hybrid E2E top-5 |
|---|---|---|---|---|---|
| front | 7 | 100.0% (7) | 100.0% (7) | 100.0% (7) | 100.0% (7) |
| indeterminate | 2 | 50.0% (1) | 50.0% (1) | 50.0% (1) | 50.0% (1) |
| rear | 1 | 100.0% (1) | 100.0% (1) | 100.0% (1) | 100.0% (1) |
| side | 8 | 87.5% (7) | 87.5% (7) | 87.5% (7) | 87.5% (7) |
| three_quarter_front | 36 | 100.0% (36) | 100.0% (36) | 100.0% (36) | 100.0% (36) |
| three_quarter_rear | 6 | 100.0% (6) | 100.0% (6) | 100.0% (6) | 100.0% (6) |

Native resolution: all 8,041 test images grouped by the width of the annotated car box in the original photo (bins fixed in `scripts/analyze_resolution.py` before computing; from the saved test predictions, no new test run; `reports/resolution_test_ens_ckpt_109253a42d72_461a1a1755.json`; previous iteration r3-int8: `reports/resolution_test_ft_ckpt_98b1fb55cc6e_f3734d4f40.json`).

| Car box width | Photos | deep E2E top-1 | hybrid E2E top-1 | deep E2E top-1 (r3-int8) | hybrid E2E top-1 (r3-int8) |
|---|---|---|---|---|---|
| under 150 px | 102 | 76.5% (78) | 76.5% (78) | 78.4% (80) | 78.4% (80) |
| 150-299 px | 1,609 | 94.8% (1525) | 94.8% (1525) | 91.7% (1476) | 91.7% (1476) |
| 300-499 px | 2,173 | 94.5% (2054) | 94.5% (2054) | 92.2% (2004) | 92.2% (2004) |
| 500 px and over | 4,157 | 95.2% (3957) | 95.2% (3957) | 92.0% (3825) | 92.0% (3823) |

Natural occlusion in the labelled sample: deep: none 54/56, partial 4/4; hybrid: none 54/56, partial 4/4. Labelled sample from reports/viewpoint_labels.csv (team review pending); groups are tiny and descriptive only.

## 6. Confidence and threshold analysis

Final, official test, production mode `hybrid`, calibration `final` (temperature 1.029 from the frozen tune fit, conformal quantile q 0.2587 from the untouched 815-image calibration partition, alpha 0.1):

* Calibration (matched-primary rows, n=7971; 70 misses/wrong targets excluded): ECE (10 bins) raw 0.015, temperature-scaled 0.016; NLL 0.204 -> 0.204.
* Reject threshold 0.4 (max calibrated probability; the open-set search on tune chose no similarity threshold): retention 98.2% (7900/8041), accepted end-to-end accuracy 95.8% (7567/7900).
* Passport candidate sets (all inputs): coverage 91.9% (7388/8041), mean size 2.13, median size 1, singletons 93.7% (7538/8041) with singleton accuracy 97.4% (7339/7538), empty sets 5.6% (454/8041).

Reject-rule choice (`artifacts/production_freeze.json`, tune known images and the tune negative suite, before the test run): rule 'fewest tune negatives accepted subject to >= 95% of correctly classified tune positives accepted; ties: higher retention, lower thresholds' (target recorded in the freeze: 95.0% of correctly classified tune positives); feasible: True; chosen pair: max calibrated probability >= 0.4 and no similarity rule (grid value -1). Similarity grid: no similarity rule, plus quantiles of the correctly classified tune positives' nearest-reference cosine (q0.005 = 0.289, q0.01 = 0.347, q0.02 = 0.388, q0.03 = 0.414, q0.05 = 0.459, q0.1 = 0.501). Rows below: every similarity threshold at the chosen probability threshold, plus the probability-only rule at every other probability threshold.

| Probability threshold | Similarity threshold | Correct tune positives kept | All tune known kept | Tune negatives accepted |
|---|---|---|---|---|
| **0.4** | none | 99.4% | 98.5% | 1 (2.5%) |
| 0.4 | 0.289 | 99.0% | 98.0% | 1 (2.5%) |
| 0.4 | 0.347 | 98.6% | 97.7% | 1 (2.5%) |
| 0.4 | 0.388 | 97.6% | 96.6% | 1 (2.5%) |
| 0.4 | 0.414 | 96.8% | 95.7% | 1 (2.5%) |
| 0.4 | 0.459 | 94.9% | 93.9% | 1 (2.5%) |
| 0.4 | 0.501 | 90.0% | 89.0% | 1 (2.5%) |
| 0.05 | none | 100.0% | 99.5% | 17 (42.5%) |
| 0.1 | none | 100.0% | 99.5% | 12 (30.0%) |
| 0.15 | none | 100.0% | 99.5% | 7 (17.5%) |
| 0.2 | none | 100.0% | 99.5% | 6 (15.0%) |
| 0.25 | none | 100.0% | 99.4% | 4 (10.0%) |
| 0.3 | none | 99.7% | 99.0% | 4 (10.0%) |
| 0.5 | none | 99.4% | 98.4% | 1 (2.5%) |

Figure: `reports/figures/open_set_tune.png`.

Retrieval diagnostic (`reports/references_tune_ckpt_109253a42d72.json`, 815 tune annotation crops): reference index `refidx_e82488b56331` with 588 train references (3 per class); the nearest reference has the true class for 94.7% (772/815), one of the three nearest for 97.2% (792/815). The open-set search on tune chose no similarity threshold, so in this release the nearest-reference cosine does not reject any input.
Confident test errors and the similarity rule (`reports/extra_test_ens_ckpt_109253a42d72_461a1a1755.json`): of 357 correctly localised test images with a wrong top-1, 39 were rejected by the probability threshold and 0 only by the similarity threshold (none can be: no similarity threshold was chosen).


Unsupported inputs (held-out negative suite, 40 licensed Wikimedia Commons photos, evaluated after the freeze; `reports/negatives_test_ens_ckpt_109253a42d72_461a1a1755.json`, sources in `artifacts/negative_manifests/negatives_test.csv`). A photo is falsely accepted when the system returns a confident car identity (calibrated max probability >= 0.4); a detector miss counts as a correct rejection. Whole-system rejection (a detector miss counts as a success); classifier-level open-set ability is only measured on images that reached the classifier. Small stress set, not open-world.

| Bucket | Photos | Reached classifier | Rejected by probability | Rejected by similarity | Falsely accepted | Whole-system false acceptance | Among photos that reached the classifier | r3-int8 falsely accepted |
|---|---|---|---|---|---|---|---|---|
| non_vehicle | 10 | 0 | 0 | 0 | 0 | 0.0% | n/a | 0/10 |
| two_wheeler | 10 | 0 | 0 | 0 | 0 | 0.0% | n/a | 0/10 |
| unsupported_vehicle_type | 10 | 5 | 4 | 0 | 1 | 10.0% | 20.0% | 4/10 |
| unlisted_car_model | 10 | 10 | 8 | 0 | 2 | 20.0% | 20.0% | 1/10 |
| **all** | 40 | 15 | 12 | 0 | 3 | 7.5% | 20.0% | 5/40 |

Most non-cars are stopped by the detector (it only accepts car/bus/truck boxes). Once an unsupported vehicle reaches the classifier, the softmax reject rule stops only part of them; false acceptances among photos that reached the classifier occur equally often in every bucket that reached it (`unsupported_vehicle_type` 1/5 (20.0%); `unlisted_car_model` 2/10 (20.0%)): rejection by a confidence threshold is not an open-set detector. The open-set search on tune chose no similarity threshold (`similarity_threshold` -1 in the report), so only the probability rule rejects here.

The reject pair was chosen on the separate 40-photo tune negative set together with known tune images (`artifacts/production_freeze.json`); the chosen similarity value is -1, i.e. no similarity rule.

Reliability (production mode `hybrid`, 7971 correctly localised test images, `reports/extra_test_ens_ckpt_109253a42d72_461a1a1755.json`, figure `reports/figures/reliability_test.png`): ECE 0.015 with raw softmax, 0.016 after temperature scaling.

| Confidence bin | Images | Raw: mean confidence / accuracy | Calibrated: mean confidence / accuracy |
|---|---|---|---|
| 0.0-0.1 | 2 / 2 | 9.8% / 50.0% (n=2) | 9.3% / 50.0% (n=2) |
| 0.1-0.2 | 14 / 15 | 14.9% / 21.4% (n=14) | 14.4% / 20.0% (n=15) |
| 0.2-0.3 | 24 / 28 | 25.8% / 62.5% (n=24) | 25.5% / 67.9% (n=28) |
| 0.3-0.4 | 36 / 41 | 34.8% / 63.9% (n=36) | 35.1% / 58.5% (n=41) |
| 0.4-0.5 | 62 / 65 | 45.6% / 51.6% (n=62) | 45.6% / 56.9% (n=65) |
| 0.5-0.6 | 90 / 101 | 54.7% / 56.7% (n=90) | 55.4% / 58.4% (n=101) |
| 0.6-0.7 | 135 / 136 | 65.5% / 74.1% (n=135) | 65.5% / 75.7% (n=136) |
| 0.7-0.8 | 164 / 177 | 75.5% / 77.4% (n=164) | 75.5% / 78.5% (n=177) |
| 0.8-0.9 | 267 / 303 | 85.6% / 88.0% (n=267) | 85.9% / 89.8% (n=303) |
| 0.9-1.0 | 7177 / 7103 | 98.9% / 97.9% (n=7177) | 98.8% / 97.9% (n=7103) |

## 7. Ablations

Cross-validation of the classical head (5-fold stratified, 6514 training images, C=0.005, `reports/crossval_classical.json`): top-1 17.6% +/- 0.8 pt, top-5 37.4% +/- 0.7 pt (tune top-1 for reference 18.7%). The fine-tuned ensemble members were each trained on the training split, so their features on any training fold are optimistic; cross-validating the deep or hybrid head there would overstate accuracy. Their uncertainty is reported with bootstrap intervals on the test predictions (reports/extra_test_<bundle>.json).

Component ablations (tune, annotation crops; fusion-(i) variants refit on train with the same C grid and selected by tune top-1; the fusion-(ii) rows are not refit: they pool the members' own classifiers, each divided by a temperature fitted on tune (ConvNeXt-Base 0.6326 / EfficientNetV2-S 0.7094 / DINOv2 ViT-B/14 0.6309), and add the classical head's logits at a weight from the grid [0, 0.05, 0.1, 0.2], chosen on tune end-to-end top-1 (section 3), a further use of the tune split; the single-member rows are each member's own classifier from fine-tuning; `reports/heads_tune_ckpt_109253a42d72.json`, classical row from `reports/classical_tune.json`, groups from `configs/heads_r4.yaml`). The handcrafted branch is reduced by PCA to at most 64 components, so removing a group can leave the input size unchanged.

| Variant | Fusion | Handcrafted groups | Branch balance | Input dim | C | Tune top-1 | Tune top-5 | Tune NLL |
|---|---|---|---|---|---|---|---|---|
| deep | (i) concatenated embeddings | none | per_feature | 3840 | 0.1 | 96.0% | 99.9% | 0.231 |
| hybrid | (i) concatenated embeddings | hog, lbp, hsv, geometry, flags | per_feature | 3904 | 0.1 | 96.0% | 99.8% | 0.231 |
| hybrid_equal_variance | (i) concatenated embeddings | hog, lbp, hsv, geometry, flags | equal_variance | 3904 | 0.005 | 95.8% | 99.9% | 0.307 |
| hybrid_no_hog | (i) concatenated embeddings | lbp, hsv, geometry, flags | per_feature | 3889 | 0.1 | 96.0% | 99.9% | 0.229 |
| hybrid_no_color_texture | (i) concatenated embeddings | hog, geometry, flags | per_feature | 3904 | 0.005 | 95.7% | 99.9% | 0.281 |
| hybrid_no_geometry | (i) concatenated embeddings | hog, lbp, hsv, flags | per_feature | 3904 | 0.1 | 96.0% | 99.9% | 0.231 |
| deep_pool (served) | (ii) log-linear pooling of member classifiers, classical w=0 | none | - | 3840 | - | 96.2% | 100.0% | 0.216 |
| hybrid_pool_w0 (served) | (ii) log-linear pooling of member classifiers, classical w=0 | none | - | 3840 | - | 96.2% | 100.0% | 0.216 |
| hybrid_pool_w0.05 | (ii) log-linear pooling of member classifiers, classical w=0.05 | all, via the classical head (1816 features) | - | 5656 | - | 96.0% | 100.0% | 0.216 |
| hybrid_pool_w0.1 | (ii) log-linear pooling of member classifiers, classical w=0.1 | all, via the classical head (1816 features) | - | 5656 | - | 96.0% | 99.9% | 0.217 |
| hybrid_pool_w0.2 | (ii) log-linear pooling of member classifiers, classical w=0.2 | all, via the classical head (1816 features) | - | 5656 | - | 96.0% | 99.9% | 0.219 |
| ConvNeXt-Base alone (own classifier) | single member | none | - | 1024 | - | 95.6% | 99.8% | - |
| EfficientNetV2-S alone (own classifier) | single member | none | - | 1280 | - | 95.5% | 99.5% | - |
| DINOv2 ViT-B/14 alone (own classifier) | single member | none | - | 1536 | - | 95.2% | 99.5% | - |
| classical only (no learned features) | - | all | - | - | 0.005 | 18.7% | 38.2% | 3.966 |
| hybrid on the frozen ImageNet EfficientNet-B0 (no fine-tuning, 224 px; `reports/heads_tune_imagenet_frozen.json`) | - | as hybrid | per_feature | 1344 | 0.1 | 64.9% | 89.8% | 1.371 |
| previous iteration r3-int8: hybrid (`reports/heads_tune_ckpt_98b1fb55cc6e.json`) | - | as hybrid | per_feature | 1344 | 0.02 | 94.2% | 98.8% | 0.462 |

Change in tune top-1 versus the served hybrid head `hybrid_pool_w0`: deep: -0.2 pt; hybrid: -0.2 pt; hybrid_equal_variance: -0.4 pt; hybrid_no_hog: -0.2 pt; hybrid_no_color_texture: -0.5 pt; hybrid_no_geometry: -0.2 pt; deep_pool: +0.0 pt; hybrid_pool_w0.05: -0.2 pt; hybrid_pool_w0.1: -0.2 pt; hybrid_pool_w0.2: -0.2 pt; released fine-tuned ensemble (served hybrid head `hybrid_pool_w0`) vs the frozen ImageNet EfficientNet-B0 hybrid: +31.3 pt (fine-tuned at 384/384/336 px vs frozen at 224 px, so this mixes ensembling, architecture, input resolution and fine-tuning). Within fusion (i), removing handcrafted feature groups (no_hog +0.0 pt, no_color_texture -0.2 pt, no_geometry +0.0 pt) moves tune top-1 by at most 0.2 pt versus the fusion-(i) hybrid head, so with fine-tuned features the handcrafted branch adds little accuracy; the fusion-(i) deep-only head is within 0.0 pt of it. Equal-variance branch weighting changes top-1 by -0.1 pt and raises tune NLL from 0.231 to 0.307. These are 815-image tune differences without a significance test.
Figure: `reports/figures/ablations_tune.png`.

## 8. Failure analysis

Where the production mode goes wrong (357 correctly localised test images with a wrong top-1, `reports/extra_test_ens_ckpt_109253a42d72_461a1a1755.json`, figure `reports/figures/confusions_test.png`): same make, other model: 237 (66.4%); same family, other model year: 41 (11.5%); different make: 40 (11.2%); badge-engineered twin: 39 (10.9%).

| True class | Predicted as | Times | Kind |
|---|---|---|---|
| Chevrolet Express Van 2007 | Chevrolet Express Cargo Van 2007 | 13 | same make, other model |
| Dodge Caliber Wagon 2007 | Dodge Caliber Wagon 2012 | 13 | same family, other model year |
| Chevrolet Silverado 1500 Regular Cab 2012 | Chevrolet Silverado 2500HD Regular Cab 2012 | 11 | same make, other model |
| Bugatti Veyron 16.4 Convertible 2009 | Bugatti Veyron 16.4 Coupe 2009 | 11 | same make, other model |
| Audi TT Hatchback 2011 | Audi TTS Coupe 2012 | 11 | same make, other model |
| Dodge Caliber Wagon 2012 | Dodge Caliber Wagon 2007 | 11 | same family, other model year |
| Chevrolet Express Cargo Van 2007 | Chevrolet Express Van 2007 | 9 | same make, other model |
| Audi TTS Coupe 2012 | Audi TT Hatchback 2011 | 8 | same make, other model |
| Audi S5 Coupe 2012 | Audi A5 Coupe 2012 | 8 | same make, other model |
| Bentley Continental GT Coupe 2012 | Bentley Continental GT Coupe 2007 | 8 | same family, other model year |
| GMC Savana Van 2012 | Chevrolet Express Cargo Van 2007 | 8 | badge-engineered twin |

The 11 most frequent pairs (the top 10 plus every pair tied at the cut-off count 8).

Rule-selected individual cases:

Selected by fixed rules from the test predictions (`reports/analysis_test_ens_ckpt_109253a42d72_461a1a1755.json`). Image sizes from `artifacts/manifests/test_m1.csv`; duplicate lists from `reports/data_audit.json`; partitions of duplicates from `artifacts/manifests/train_m1.csv`; class names from `artifacts/class_metadata.json`.

1. **localisation failure (no box, or lowest IoU below 0.5)**: `test/00076.jpg`, true class *AM General Hummer SUV 2000*; no vehicle box selected.
   * Runtime top-1: none (no crop); annotation-crop top-1: *AM General Hummer SUV 2000* (p = 0.9990), correct.
   * HYPOTHESIS: localisation/crop caused the error (annotation crop is classified correctly)
   * Evidence: image 96x64 px, annotated car 74x48 px (58% of the image); not listed as a duplicate in the data audit; no vehicle box was selected; likely cause: the whole photo is a small thumbnail, so the car carries little detail at the detector's input size.
2. **close-category error (same make), highest confidence**: `test/01821.jpg`, true class *Aston Martin V8 Vantage Coupe 2012*; selected box IoU 0.936, detector score 0.814.
   * Runtime top-1: *Aston Martin Virage Coupe 2012* (p = 0.9990); annotation-crop top-1: *Aston Martin Virage Coupe 2012* (p = 0.9989), still wrong.
   * HYPOTHESIS: classifier confusion persists on the annotation crop
   * Evidence: image 1280x949 px, annotated car 919x378 px (29% of the image); true class ranked 3 in the runtime top-5; prediction is a sibling model of the same make; data audit: perceptual near-duplicate (pHash distance 2) of `train/01179.jpg` (train partition, labelled *Aston Martin Virage Coupe 2012*); likely cause: not localisation (the box is good and the annotation crop gives the same wrong answer) and not generic sibling confusion: a near-identical photo in the train partition carries the predicted label, so the confident prediction follows that photo.
3. **confident cross-make error, highest confidence**: `test/05250.jpg`, true class *Dodge Durango SUV 2007*; selected box IoU 0.958, detector score 0.891.
   * Runtime top-1: *Chrysler Aspen SUV 2009* (p = 0.9979); annotation-crop top-1: *Chrysler Aspen SUV 2009* (p = 0.9983), still wrong.
   * HYPOTHESIS: classifier confusion persists on the annotation crop
   * Evidence: image 550x413 px, annotated car 541x224 px (53% of the image); true class ranked 2 in the runtime top-5; prediction is a different make; data audit: byte-exact copy with a conflicting label: `train/03371.jpg` (tune partition, labelled *Chrysler Aspen SUV 2009*); likely cause: not localisation (the box is good and the annotation crop gives the same wrong answer) and not generic sibling confusion: a byte-exact copy of this test photo is in the official train split (tune partition) with the predicted label, a label conflict in Stanford Cars itself, so the confident prediction matches the dataset's other label for the same image.

