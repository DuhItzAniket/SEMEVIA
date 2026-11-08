<p align="center"><img src="docs/assets/semevia-mark.svg" alt="SEMEVIA logo" width="96"></p>

<h1 align="center">SEMEVIA</h1>

<p align="center"><b>Vehicle identity through evidence</b><br>
Upload a photo of a car. SEMEVIA tells you its make, model and year, and how sure it really is.</p>

<p align="center">
<a href="https://semevia.web.app"><img src="https://img.shields.io/badge/demo-live%20(r3--int8)-brightgreen?logo=googlecloud&logoColor=white" alt="Live demo (serves r3-int8)"></a>
<a href="https://github.com/DuhItzAniket/SEMEVIA/actions/workflows/ci.yml"><img src="https://github.com/DuhItzAniket/SEMEVIA/actions/workflows/ci.yml/badge.svg?branch=semevia/implementation" alt="CI"></a>
<a href="https://doi.org/10.5281/zenodo.24026963"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.24026963.svg" alt="DOI 10.5281/zenodo.24026963"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/license-AGPL--3.0-blue" alt="License: AGPL-3.0"></a>
<a href="eval_P5_T35.md"><img src="https://img.shields.io/badge/r3--int8%20test%20top--1-91.8%25-success" alt="r3-int8 test top-1 91.8%"></a>
</p>

<p align="center">
<img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white" alt="Python 3.11">
<img src="https://img.shields.io/badge/PyTorch-2.15-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.15">
<img src="https://img.shields.io/badge/ONNX%20Runtime-1.31-005CED?logo=onnx&logoColor=white" alt="ONNX Runtime 1.31">
<img src="https://img.shields.io/badge/YOLO11n-Ultralytics-111F68" alt="YOLO11n (Ultralytics)">
<img src="https://img.shields.io/badge/FastAPI-0.162-009688?logo=fastapi&logoColor=white" alt="FastAPI 0.162">
<img src="https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white" alt="Docker ready">
<img src="https://img.shields.io/badge/dataset-Stanford%20Cars%20(196%20classes)-8C1515" alt="Dataset: Stanford Cars, 196 classes">
</p>

<p align="center">
<a href="https://semevia.web.app"><b>Try it live</b></a> ·
<a href="eval_P5_T35.md">Results</a> ·
<a href="#video-showing-it-live">Demo video</a>
</p>

---

## Introduction

Many cars look almost the same: the same brand, the same shape, only a different year or trim. SEMEVIA is our
answer to **Intelligent Fine-Grained Vehicle Recognition and Analysis**.

You give it a photo. It finds the car, names it among **196 car models** from the Stanford Cars dataset, and shows its top 5 guesses. It also gives an **Evidence Passport**: instead of
always claiming one exact answer, it says what the photo actually supports. Sometimes that is the exact model;
sometimes only the model family or just the brand.

> **This branch (`semevia/v2`) is iteration r4 (v2).** The live site still runs the released model **r3-int8**
> (one EfficientNet-B0 network). r4 is not deployed. Its single test run is done: its results are in
> [eval_P5_T35.md](eval_P5_T35.md) and in [How well it works](#how-well-it-works) below.

**Live app (r3-int8):** <https://semevia.web.app> (direct Cloud Run address: <https://semevia-298534486429.asia-south1.run.app>)

## Project Documents

Everything the problem statement asks for, in one place:

| Deliverable | Where to find it |
|---|---|
| Live hosted application | <https://semevia.web.app> (serves r3-int8) |
| Complete source code | This repository: [app/](app/) (website), [src/](src/) (vision and models), [scripts/](scripts/) (training and evaluation) |
| System architecture diagram | [docs/architecture.md](docs/architecture.md) |
| Design document | [docs/design.md](docs/design.md) |
| Comparative evaluation results | [eval_P5_T35.md](eval_P5_T35.md) (Top-1/Top-5, IoU, mAP, model size and speed, robustness, confidence) |
| Ablation study | [eval_P5_T35.md, section 7](eval_P5_T35.md#7-ablations) |
| Failure-case analysis | [eval_P5_T35.md, section 8](eval_P5_T35.md#8-failure-analysis) |
| Raw result files and charts | [reports/](reports/), charts in [reports/figures/](reports/figures/) |
| r4 decisions (written before any r4 result) | [NEXT.md](NEXT.md), section "Iteration v2 (r4) decision record" |
| How to reproduce the results | [Reproduce the Results](#reproduce-the-results) below, full commands in [docs/runbook_other_pc.md](docs/runbook_other_pc.md) |
| Limitations and ethics | [Limitations](#limitations) and [Ethics and Privacy](#ethics-and-privacy) below |
| Demo script and viva notes | [docs/demo.md](docs/demo.md), [docs/viva_prep.md](docs/viva_prep.md) |
| Licences | [LICENSE](LICENSE) (code), [LICENSE-MODELS.md](LICENSE-MODELS.md) (model files and third-party material) |


## Technologies Used

| Area | Tools |
|---|---|
| Language | Python 3.11 |
| Finding the car in the photo | YOLO11n (Ultralytics), the stock COCO weights. For r4 we also fine-tuned it on Stanford Cars boxes, but the selection rule did not pick it (see [The Process](#the-process)) |
| Recognising the model (r4, this branch) | Three networks, each fine-tuned on a GPU, packed into one ensemble file: ConvNeXt-Base at 384 px and EfficientNetV2-S at 384 px (PyTorch/torchvision, ImageNet-1K weights), and DINOv2 ViT-B/14 at 336 px (`facebook/dinov2-base`, Apache-2.0, through Hugging Face Transformers) |
| Recognising the model (r3-int8, live site) | EfficientNet-B0 (PyTorch/torchvision), fine-tuned on a GPU |
| Classic image features | OpenCV, scikit-image (edges, shapes, texture, colour) |
| Final classifier and confidence | scikit-learn |
| Heat maps | Grad-CAM, computed with PyTorch |
| Website | FastAPI (backend), plain HTML, CSS and JavaScript (frontend) |
| Packaging and hosting | Docker, Google Cloud Run (r3-int8); r3 model files on GitHub Releases. The r4 model files are not published yet |
| Speed-up and compression | ONNX Runtime. r4: the three-network encoder runs as one ONNX FP32 file and the hybrid classifier in 8-bit (INT8). r3-int8: only the hybrid classifier is 8-bit |

## Features

- **Upload, take a photo or tap an example.** Works on phone and laptop; four one-tap example photos are built in.
- **Finds the car** and draws a box around it.
- **Names the car**: make, model and year, with the top 5 guesses and a confidence score.
- **Three recognition modes**:
  - **Classical**: hand-made image features only.
  - **Deep**: the trained neural networks.
  - **Hybrid** (default): both together. In r4 the classical part got weight 0 on the tuning photos, so hybrid
    gives the same answers as deep (see [Limitations](#limitations)).
- **Evidence Passport**: shows which car models are still possible and whether the photo supports the exact
  model, only the family, or only the brand.
- **Six-region challenge**: blurs one part of the car at a time to show which parts the answer depends on.
- **Similar training cars**: the closest matches from the training data.
- **Behind the scenes**: the cropped car, edges, outlines and simple measurements.
- **Compare all three modes** on the same photo with one click.
- **Download the result** as a small JSON file.
- **Clear messages** for wrong files (not an image, too large, empty) and for photos with no car.
- **Privacy**: uploaded photos are never saved on the server; they are kept in memory briefly and then deleted.

New in r4 (this branch only; not on the live site yet):

- **Heat map ("Where the model looked")**: a Grad-CAM map over the car for the deep or hybrid answer. It works
  with any of SEMEVIA's deep or hybrid classifiers; with the ensemble, each network's map is weighted by its share
  of the evidence. Hand-made features are not mapped (the six-region challenge covers them).
- **All-vehicles mode**: names every car in the photo (up to 6, largest first), not only the largest one, and
  shows them in an "All cars in this photo" view.
- **Batch mode**: analyse several photos at once, see them in a table and export it as a CSV file.
- **Local history**: the last 20 results, with small thumbnails, kept only in your own browser.
- **Camera and paste**: take a photo with the in-page camera, or paste an image with Ctrl+V.
- **Redesigned interface**: light and dark themes (following the system setting unless you switch), animations
  that are turned off when the system asks for reduced motion, and a menu to jump between result sections.

## What Makes SEMEVIA Different

Most car-recognition projects stop at "here is the model name and a confidence score". SEMEVIA also tries to
show how far that answer can be trusted.

| | A typical approach | SEMEVIA |
|---|---|---|
| **The answer** | One model name with a confidence % | An Evidence Passport that says when the photo only supports the model family or the brand |
| **Explaining it** | A heatmap over the image | A six-region challenge that measures how hiding each part changes the answer; r4 adds a Grad-CAM heat map next to it |
| **Comparing methods** | One model | Classical, deep and hybrid compared on the same photos |
| **Choosing the model** | Pick whatever scores best | Rules for r4's detector, fusion and reject thresholds were written down before any r4 result existed, and followed even when they rejected the more accurate detector |
| **Testing** | Test photos often reused while tuning | Each version locked first, then tested once on photos kept aside; every result reported |
| **Scoring** | Accuracy on ready-cut car images | A hit counts only if both the box and the name are right |
| **Hard cases** | Clean photos only | Darker, blurred and partly hidden photos, plus non-car photos; known failures listed |
| **Running it** | Works on the team's laptop | Always-on public site, one-command Docker setup, automatic tests |
| **Sharing it** | Code on GitHub | Also archived on Zenodo with a permanent, citable DOI |


## The Process

1. **Prepare the data.** We used Stanford Cars (16,185 photos, 196 models). We checked every photo and box, then
   split the photos into four groups: training, tuning, calibration and a test set that stayed untouched until
   the very end.
2. **Find the car.** A small ready-made detector (YOLO11n) finds the car. It already worked on over 99% of
   photos, so for r1 to r3 we did not train our own.
3. **Recognise the model.** We first tried classic hand-made image features, then a pretrained neural network
   (EfficientNet-B0), which we fine-tuned on a GPU over three training rounds. The third round, trained on
   larger images, was the best and is the one in the live app. Combining both kinds of features gives the Hybrid mode.
4. **Make the confidence honest.** We tuned the confidence on a separate set of photos, so the Passport only
   claims what the evidence supports.
5. **Lock it, then test once.** Each version was frozen before it saw the 8,041 test photos and was tested on them
   once. There were four versions before r4, and all four results are reported, including the ones that were replaced.
6. **Try to make it smaller and faster.** We converted the network to ONNX and tried 8-bit compression.
   Compressing the whole network lost too much accuracy, so it stays full precision. Only the small final
   classifier runs in 8-bit, with the same test accuracy.
7. **Ship it.** We packaged everything in Docker and put it online on Google Cloud Run (r3-int8).

**Iteration r4 (this branch).** The rules below were written in [NEXT.md](NEXT.md) ("Iteration v2 (r4) decision
record") before any r4 result existed. All numbers in this part are from the **tuning** photos (815 images).
Tuning also chose the training epochs, the detector and the fusion, so these numbers are optimistic; they are not
test results.

8. **Train three different networks.** ConvNeXt-Base (384 px), EfficientNetV2-S (384 px) and DINOv2 ViT-B/14
   (336 px), each fine-tuned on the same training photos. Two new training augmentations were added for robustness
   (issue #2): random downscaling (probability 0.2, to 0.2 to 0.6 of the size) and random erasing (probability 0.25,
   2% to 25% of the area) (`configs/train_v4_*.yaml`). Best tuning top-1 on the annotated car crops: 95.6%, 95.5%
   and 95.3% (`reports/training/convnext_b_r4_summary.json`, `effv2s_r4_summary.json`, `dinov2_b_r4_summary.json`).
   The three are packed into one ensemble file.
9. **Fine-tune a detector, then not use it.** We fine-tuned YOLO11n as a single-class car detector on the
   training boxes (`reports/training/detector_yolo11n_cars_r4_summary.json`). It was more accurate on tuning
   (end-to-end top-1 784 of 815 against 778 for the stock detector) but it found a "car" box in 29 of the 40 tuning
   photos that should be rejected, against 17 for the stock detector (it also boxed motorbikes and non-vehicle
   photos). The rule excluded any detector that lets more of these through than the stock one, so the stock COCO
   YOLO11n stays. A third option (stock detector, box refined by the fine-tuned one) scored the same as the stock
   detector, 778 of 815 (`reports/select_r4_tune.json`).
10. **Choose how to combine the three.** Two fusion methods were compared by the pre-registered rule: one new
    classifier on the joined features (775 of 815) and log-linear pooling, which averages the three networks' own
    classifier outputs after scaling each by a tuned temperature (778 of 815). Pooling won. Adding the classical
    features' scores with a weight of 0.05, 0.1 or 0.2 did not do better than weight 0 (778, 777 and 776 of 815
    against 778) (`reports/select_r4_tune.json`), so the served hybrid classifier has classical weight 0 and gives
    the same answers as deep. The separate classical mode and the classical views stay in the app.
11. **Check the faster formats.** The whole three-network encoder was exported to ONNX FP32: on the 815 tuning
    crops the largest difference from PyTorch was 4.5e-5 and all 815 top answers matched
    (`reports/onnx_parity_r4_ckpt_109253a42d72.json`), so r4 serves the ONNX encoder (issue #5). The hybrid classifier
    in 8-bit lost 0.0 points of tuning top-1 (96.2% before and after, on annotated crops), and its file shrank from
    3,011,514 to 754,192 bytes (`reports/optimization_head_hybrid_ckpt_109253a42d72.json`); a rebuild inside the
    Linux container was byte-identical.
12. **Open-set check (issue #1).** We added a second reject signal: how similar the photo is to its nearest
    training reference. The pre-registered search over both thresholds on the tuning photos and the 40 tuning
    negatives picked **no** similarity threshold: the probability threshold 0.4 alone already let only 1 of the 40
    tuning negatives through, and no grid point using the similarity threshold did better
    (`artifacts/production_freeze.json`). The code is in place, but it is switched off in this bundle.
13. **Release rule.** r4 replaces r3-int8 only if (1) its tuning end-to-end top-1 is at least 772 of 815 (r3: 759),
    (2) all pipeline checks pass, and (3) the container answers in at most 2.0 s per photo (median) with 2 CPUs.
    r4 got 778 of 815 (`reports/e2e_tune_ens_ckpt_109253a42d72_5ec21584b7.json`) and a server median of 1,512.7 ms
    (`reports/latency_r4_ens_ckpt_109253a42d72_5ec21584b7.json`). All three parts passed, so r4 was frozen and
    run once on the test split; its test results are in [How well it works](#how-well-it-works) below and in
    [eval_P5_T35.md](eval_P5_T35.md).

### How well it works

Test-split results, copied by a script from the generated report files behind
[eval_P5_T35.md](eval_P5_T35.md). r4 is the model on this branch; r3-int8 is still the model on the live site.

Measured on the 8,041 unseen test photos (a hit needs the right box, IoU >= 0.5, and the right name):

| Mode | r4 Top-1 | r4 Top-5 | r3-int8 Top-1 | r3-int8 Top-5 |
|---|---|---|---|---|
| **Hybrid** (used in the app) | **94.7%** | **98.7%** | 91.8% | 98.0% |
| Deep | 94.7% | 98.7% | 91.8% | 97.9% |
| Classical | 6.3% | 14.8% | 6.3% | 14.8% |

- On the standard protocol (classify the true car region, no detector) r4 scores **95.5%** top-1 and
  99.6% top-5 (`reports/oracle_test_ens_ckpt_109253a42d72_461a1a1755.json`).
- The car was found correctly in **99.1%** of the photos.
- Evidence Passport: the candidate set contains the true car 91.9% of the time (target 90%); accepted answers
  are right 95.8% of the time while 98.2% of photos are accepted.
- Harder photos (392 test photos each): quarter resolution 89.3% (r3-int8 77.0%),
  30% hidden 86.7% (r3-int8 70.4%).
- Photos that should be rejected (40 held-out): r4 wrongly accepts 3, r3-int8 5.
- Speed: r4 needs about **1.5 s** of server time per photo in the local container with 2 CPUs
  (`reports/latency_r4_*.json`); r3-int8 answers in about 1.1 seconds on the live site including the network
  (`reports/release_acceptance.json`). r4 is more accurate but slower.
- The classical features on their own are weak at telling 196 similar models apart; the neural networks make
  the big difference.

## What We Learnt

- **Finding a car is easy; telling similar cars apart is hard.** The ready-made detector was enough, and almost
  all the effort went into recognising the model.
- **Pretrained networks are powerful.** Fine-tuning one took us from about 6% (classic features) to about 92%.
- **Keep the test set hidden until the end.** Otherwise it is easy to fool yourself with results that are too good.
- **A confidence score is not a guarantee.** It has to be checked on separate photos before you can trust it.
- **Smaller is not always better.** Compressing the model made it faster but broke its accuracy.
- **Deployment takes real work.** Disk space, Docker images and free hosting limits took as much care as the model.
- **More accurate is not always better (r4).** The fine-tuned detector named more tuning cars correctly, but it
  only knows "car", so it also put a car box on motorbikes and other photos that should be rejected. Writing the
  rule down first made us keep the stock detector.
- **The simple combination won (r4).** Averaging the three networks' own outputs did better on tuning than a new
  classifier trained on their joined features, and the hand-made features added nothing once the networks were strong.
- **A good idea can still fail its test (r4).** The nearest-reference reject signal did not stop more tuning
  negatives than the probability threshold alone, so the rule left it off. 40 tuning negatives are also very few
  to decide this.
- **Accuracy costs speed (r4).** Three large networks are much slower on a CPU than one small one (see Limitations).

## Limitations

- **Only 196 car models, up to 2012.** Newer cars and other vehicles are outside the dataset, so the app can
  give a wrong name for them.
- **Rejecting non-car photos is not perfect.** For the released r3-int8, on 40 held-out test photos that should be
  rejected, 5 were wrongly accepted: 4 of 10 other vehicle types and 1 of 10 newer cars (0 of 10 non-vehicle photos
  and 0 of 10 motorbikes). A coach and a tram were named as a GMC Savana Van, a tipper lorry and a tuk-tuk as a
  Hummer SUV, and a 2022 Lucid Air as a Nissan 240SX. r4 wrongly accepted 3 of the same 40: 1 of 10 other
  vehicle types and 2 of 10 newer cars (0 non-vehicle photos, 0 motorbikes;
  `reports/negatives_test_ens_ckpt_109253a42d72_461a1a1755.json`, [eval_P5_T35.md](eval_P5_T35.md), section 6).
- **The r4 open-set signal is not used.** The nearest-reference similarity check is implemented, but the tuning
  search chose no similarity threshold, so r4 rejects photos by the probability threshold (0.4) alone
  (`artifacts/production_freeze.json`). Issue #1 is therefore not solved by r4.
- **Hybrid is the same as deep in r4.** The classical features got weight 0 on tuning
  (`reports/select_r4_tune.json`), so in r4 the hybrid answer equals the deep answer. Only the separate classical
  mode and the classical views use the hand-made features.
- **r4 is much slower and larger.** In the local container with 2 CPUs, r4 takes a median of 1,512.7 ms of server
  time per photo (30 tuning photos; almost all of it is the three networks, 1,310 to 1,575 ms per photo)
  (`reports/latency_r4_ens_ckpt_109253a42d72_5ec21584b7.json`). The released r3-int8 takes about 230 ms of server
  time on Cloud Run (`reports/release_acceptance.json`); the machines differ, so this is not an exact comparison.
  After those requests the r4 container used 3.079 GiB of its 4 GiB memory limit (`docker stats`, recorded in
  `reports/r4_stage_c_result.json` by `scripts/r4_stage_c.py`). The ensemble file is
  781,407,299 bytes and the ONNX encoder 777,596,879 bytes, against 17,335,257 bytes for r3's network
  (`artifacts/release_manifest.json`, `artifacts/history/r3-int8/release_manifest.json`).
- **r4 tuning numbers are optimistic.** Tuning photos chose the epochs, the detector and the fusion. Only the
  test results in [eval_P5_T35.md](eval_P5_T35.md) count.
- **One car per photo by default.** The app picks the largest car; r4's all-vehicles mode names up to 6, and each
  extra car runs the three networks again.
- **Some dataset labels disagree.** Stanford Cars has 37 groups of duplicate photos with different labels,
  mostly neighbouring model years, so some years cannot be told apart reliably.
- **Viewing-angle results are a small sample.** They come from 60 test photos whose angle labels were made
  automatically and are still to be checked by us (issue #4).
- **The six-region challenge does not name car parts.** It only measures how much blurring each region changes
  the answer. The r4 heat map shows only the neural networks, not the hand-made features.
- **Only part of the model is compressed.** 8-bit compression of the whole network lost too much accuracy in r3,
  so only the final classifier is 8-bit. An 8-bit r4 encoder was not tried.
- **The r4 model files are not published yet.** Apart from the classical classifier (reused from r3), they have
  no public download address, so r4 can only be run where
  the files already are (see [How to Run](#how-to-run-the-project)).
- **Hosting runs on free-trial credit.** The live site stays up while the Google Cloud credit lasts.

### Issue status on this branch

| Issue | Status |
|---|---|
| [#1](https://github.com/DuhItzAniket/SEMEVIA/issues/1) Open-set rejection | Nearest-reference similarity implemented; not selected on tuning, so not active in r4 |
| [#2](https://github.com/DuhItzAniket/SEMEVIA/issues/2) Robustness | Random downscaling and random erasing added to r4 training. On the test stress photos r4 holds up much better than r3-int8 at quarter resolution and 30% hiding ([eval_P5_T35.md](eval_P5_T35.md), section 5), but the networks changed too, so the augmentations' own effect is not measured |
| [#3](https://github.com/DuhItzAniket/SEMEVIA/issues/3) Hosting depended on the team laptop | Closed (the site moved to Google Cloud Run) |
| [#4](https://github.com/DuhItzAniket/SEMEVIA/issues/4) Viewpoint labels | Still needs the team's review of `reports/viewpoint_labels.csv` |
| [#5](https://github.com/DuhItzAniket/SEMEVIA/issues/5) ONNX FP32 encoder | Passed the parity check and is served in r4 |

## How It Could Be Improved

- **Newer cars.** The dataset stops at 2012 models; newer cars and other vehicle types are not recognised.
- **A faster r4.** Distil the three networks into one smaller network, or try an 8-bit encoder, so a photo takes
  well under a second on a CPU again.
- **A detector that can say "not a car".** Our fine-tuned detector only knew one class, so it boxed motorbikes.
  Training it with other vehicle classes or with negative photos might keep its accuracy without that problem.
- **Better open-set rejection.** A much larger set of photos that should be rejected, to choose the reject
  thresholds on; 40 tuning negatives are too few to show the effect of the similarity signal.
- **Publish the r4 model files** so anyone can run r4 with one command.
- **Show pictures of similar cars.** Reference matches are shown as names only, because of the dataset's image rights.

## Ethics and Privacy

- **Uploaded photos are never stored on the server.** They are kept in memory for a short time to show the
  result, then deleted. They are not written to disk or logs, and the downloadable result contains no image pixels.
- **r4's history stays in your browser.** The history panel keeps up to 20 recent results with small thumbnails in
  your browser's local storage only; it is never sent to the server and can be cleared from the panel.
- **It identifies car models, not people.** It does not read number plates, track vehicles or recognise faces,
  and its answer is not proof of a car's identity.
- **Dataset rights are respected.** Stanford Cars is for non-commercial research only. Its photos are not copied
  into this repository or the app, which is also why similar cars are shown as names, not pictures. The trained
  model files carry the same non-commercial condition.
- **Other photos are credited.** The example and test photos we added are openly licensed, with their sources
  and authors recorded ([app/static/examples/credits.json](app/static/examples/credits.json),
  [artifacts/negative_manifests/](artifacts/negative_manifests/)).
- **Results are reported honestly.** Every number comes from saved result files, the test set was used once
  per model version, and known failures are listed instead of hidden.

## How to Run the Project

You need [Docker](https://www.docker.com/) and about 4 GB of free disk space. No passwords or keys are needed.
These steps run the released model, r3-int8, the same one as the live site:

```bash
git clone https://github.com/DuhItzAniket/SEMEVIA
cd SEMEVIA
git checkout semevia/implementation
docker compose up --build
```

Open <http://localhost:8000> in your browser. The first build downloads the model files automatically and
checks them.

<details>
<summary>Run r4 from this branch (only where the r4 model files already exist)</summary>

```bash
docker compose -f compose.yaml -f compose.r4-local.yaml up -d --build
```

Why the extra file: the r4 model files have no public download address yet (`"url": null` in
[artifacts/release_manifest.json](artifacts/release_manifest.json)), so the build cannot fetch them. It can only
use them where they already sit in `artifacts/store/release/` ([.dockerignore](.dockerignore) lets that folder
into the build context, and the build checks them); [compose.r4-local.yaml](compose.r4-local.yaml) also mounts
that folder read-only into the container. On a machine without those files the container starts without
recognition. The app checks every file against its SHA-256 in the manifest before it reports ready. The same limits as the live site apply (2 CPUs,
4 GB memory, from [compose.yaml](compose.yaml)); start-up takes longer than r3 because three networks are loaded.
Stop it with `docker compose -f compose.yaml -f compose.r4-local.yaml down`.
</details>

<details>
<summary>Without Docker (for development)</summary>

```bash
python -m venv venv
venv/Scripts/pip install -r requirements.lock --extra-index-url https://download.pytorch.org/whl/cpu
venv/Scripts/python -m src.release fetch
venv/Scripts/python -m uvicorn app.main:app --port 8000
```

On macOS or Linux use `venv/bin/` instead of `venv/Scripts/`. Optional local settings: copy `.env.example`
to `.env`.
</details>

## Reproduce the Results

Running the app needs no dataset. Retraining and re-testing do, and a GPU is strongly recommended. The full,
step-by-step commands (with checks after each step) are in [docs/runbook_other_pc.md](docs/runbook_other_pc.md).
In short:

1. **Get the data.** `git clone --depth 1 https://github.com/jhpohovey/StanfordCars.git`, then set
   `SEMEVIA_DATA_ROOT` to its `stanford_cars` folder (see [.env.example](.env.example)).
2. **Rebuild and check the splits.** `python scripts/prepare_data.py --config configs/data.yaml`. The result must
   match [artifacts/manifests/](artifacts/manifests/) exactly, so everyone gets the same train, tune,
   calibration and test photos.
3. **Fine-tune the network.** `python scripts/train.py --config configs/train_v3.yaml --resume auto`
4. **Build the classifiers and calibration**, then **lock the model** with `scripts/freeze.py`.
5. **Test once** on the 8,041 test photos with `scripts/evaluate.py --partition test --confirm-frozen`.
6. **Write the results file.** `python scripts/report.py --team-id T35 --usns "1RUA24CSE0051,1RUA24CSE0097"`
   regenerates [eval_P5_T35.md](eval_P5_T35.md) from the saved result files.

The released model files are on GitHub Release `model-v3`, with their checksums in
[artifacts/history/r3-int8/release_manifest.json](artifacts/history/r3-int8/release_manifest.json) on this
branch, so the app can be checked without retraining.

<details>
<summary>r4 (this branch), after steps 1 and 2</summary>

`<store>` is the folder in `SEMEVIA_ARTIFACT_STORE`; `<tag>` is the `ckpt_<sha12>` tag that `pack_ensemble.py` prints.

1. **Fine-tune the three networks**, one at a time:
   `python scripts/train.py --config configs/train_v4_convnext_b.yaml --resume auto`, then the same with
   `configs/train_v4_effv2s.yaml` and `configs/train_v4_dinov2.yaml`.
2. **Fine-tune the detector candidate.** `python scripts/prepare_detector_data.py --out <dir>`, then
   `python scripts/train_detector.py --data <dir>/data.yaml`.
3. **Pack the ensemble.** `python scripts/pack_ensemble.py --runs convnext_b_r4 effv2s_r4 dinov2_b_r4 --out <store>/ensembles/ens_r4.pth`
4. **Cache the features.** `python scripts/cache_features.py --features learned --backbone <store>/ensembles/ens_r4.pth --partitions train tune --device cuda`
5. **Fit the classifiers.** `python scripts/fit_heads.py --head learned --config configs/heads_r4.yaml --backbone <tag> --ensemble-file <store>/ensembles/ens_r4.pth`
   (the classical classifier is reused from r3, `reports/classical_tune.json`).
6. **Select detector and fusion on tuning.** `python scripts/select_r4.py --ensemble-file <store>/ensembles/ens_r4.pth --ft-detector <best.pt> --heads-report reports/heads_tune_<tag>.json`
7. **Stage B** (calibration on tuning, ONNX and INT8 checks, tuning evaluation, release rule 1):
   `python scripts/r4_stage_b.py --ensemble <store>/ensembles/ens_r4.pth --ft-detector <best.pt>`
8. **Stage C** (tests, release verify, container build, Linux INT8 rebuild, latency rule): `python scripts/r4_stage_c.py`
9. **Stage D** (freeze with the open-set search, final calibration, the single test run, stress and held-out
   negatives): `python scripts/r4_stage_d.py`
10. **Report.** `python scripts/report.py --team-id T35 --usns "1RUA24CSE0051,1RUA24CSE0097"` regenerates
    [eval_P5_T35.md](eval_P5_T35.md). (Its `--readme` option only rewrites a block between
    `<!-- RESULTS:START -->` and `<!-- RESULTS:END -->` markers, which this README does not have; the
    "How well it works" table was copied from the same report files.)
</details>

## Video Showing It Live

<p align="center"><img src="docs/assets/demo_preview.gif" alt="15-second preview of the SEMEVIA demo: an Audi R8 recognised at 99.8%, the edge view, a Lamborghini Aventador, a newer Kia EV6 rejected and a motorcycle ignored" width="640"></p>

<!-- Full video player: paste the GitHub video link on the line below (see the note in the commit message). -->

**[Watch the 3-minute demo on YouTube](https://youtu.be/6CdDN6YsZAE)**: a short intro, how SEMEVIA works, then a live
demo on a photo the model has never seen (all six PS5 outputs, in order). The video shows the r3-int8 app. The
narration uses synthetic voices (Kokoro TTS) and the music was generated in code for this video. Photo credits:
Bugatti Veyron by M 93 (CC BY-SA 3.0 DE) and the app's example photos (Wikimedia Commons, credited in the app and
in the video description).

## Citation

If you use SEMEVIA, please cite it as:

> Aniket Kumar and C Lakshanaa (2026). *SEMEVIA: fine-grained vehicle recognition with an Identity Evidence
> Passport* (Version 1.0.0). Zenodo. <https://doi.org/10.5281/zenodo.24026963>

The project is archived on Zenodo (the DOI above covers all versions; v1.0.0 alone is
[10.5281/zenodo.24026964](https://doi.org/10.5281/zenodo.24026964)). GitHub's **Cite this repository** button,
in the sidebar, gives the same citation in APA and BibTeX from [CITATION.cff](CITATION.cff).

<details>
<summary>BibTeX (for LaTeX)</summary>

```bibtex
@software{kumar_lakshanaa_2026_semevia,
  author    = {Kumar, Aniket and Lakshanaa, C},
  title     = {SEMEVIA: fine-grained vehicle recognition with an Identity Evidence Passport},
  year      = {2026},
  version   = {1.0.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24026963},
  url       = {https://doi.org/10.5281/zenodo.24026963}
}
```
</details>

**Dataset used:** Stanford Cars, by J. Krause, M. Stark, J. Deng and L. Fei-Fei, "3D Object Representations
for Fine-Grained Categorization", 4th IEEE Workshop on 3D Representation and Recognition, at ICCV 2013.

---

**Team Hypermetropia (T35)**: Aniket Kumar (1RUA24CSE0051), C Lakshanaa (1RUA24CSE0097)

**More detail:** [results](eval_P5_T35.md) · [how it works](docs/architecture.md) ·
[design](docs/design.md) · [licences](LICENSE-MODELS.md) (code AGPL-3.0; model files non-commercial,
because Stanford Cars is for non-commercial research only)
