# Hosting lock

Status on 2026-11-07: **live at <https://semevia.web.app>** (also <https://semevia.firebaseapp.com>), Firebase
Hosting in front of the Google Cloud Run service whose direct address is
<https://semevia-298534486429.asia-south1.run.app>. It no longer depends on the team laptop.
The live service runs **r3-int8**. The v2 iteration (r4, branch `semevia/v2`) is **not deployed** while the
hackathon judging runs; see "v2 (r4): not deployed during judging" below.

## Short address (Firebase Hosting)

* Firebase was added to the same Google Cloud project (`semevia`); its default Hosting site `semevia` serves
  `semevia.web.app`. `deploy/firebase/firebase.json` forwards every path to the Cloud Run service `semevia` in
  `asia-south1`; nothing is served from Firebase itself (`deploy/firebase/public/` is empty).
* Firebase Hosting limits a request to 60 seconds (a prediction takes about a second). The extra hop adds some
  latency compared with the direct address; both are measured with `scripts/check_release.py` (the current
  [reports/release_acceptance.json](../reports/release_acceptance.json) is for the address named in its `url`).
* Redeploy the forwarding rule only if it changes (`deploy/firebase/README.md`); a new Cloud Run revision is picked
  up automatically.

## What runs where

* Google Cloud Run service `semevia` in project `semevia`, region `asia-south1` (Mumbai). It runs the same release
  image as `docker compose` on branch `semevia/implementation` (bundle named in that branch's
  `artifacts/release_manifest.json`; iteration r3-int8; on `semevia/v2` the top-level manifest names r4 and the
  r3-int8 one is archived in `artifacts/history/r3-int8/`), pushed to Artifact Registry as
  `asia-south1-docker.pkg.dev/semevia/semevia/semevia:r3-int8`.
* Settings: 2 CPUs, 4 GiB memory (the same limits as `compose.yaml`), one minimum instance so the models are
  always loaded (no cold start), at most 2 instances, 8 concurrent requests per instance, 300 s request timeout,
  startup CPU boost, `SEMEVIA_TORCH_THREADS=2`, public (unauthenticated) access.
* The r3-int8 image is built from `semevia/implementation` with `docker compose build`, which fetches the model
  files from GitHub Release `model-v3`, rebuilds the INT8 hybrid head and checks every SHA256 (`python -m src.release fetch`, `verify`,
  `check-derived`). The same Dockerfile builds in CI from a clean checkout.
* Checks through the public URL: [reports/release_acceptance.json](../reports/release_acceptance.json)
  (`scripts/check_release.py --url https://semevia-298534486429.asia-south1.run.app`); local container checks:
  [reports/container_check.json](../reports/container_check.json).

## Redeploy after a new release

```
docker compose build
docker tag semevia:local asia-south1-docker.pkg.dev/semevia/semevia/semevia:<tag>
docker push asia-south1-docker.pkg.dev/semevia/semevia/semevia:<tag>
gcloud run deploy semevia --image asia-south1-docker.pkg.dev/semevia/semevia/semevia:<tag> --region asia-south1
python scripts/check_release.py --url https://semevia-298534486429.asia-south1.run.app
```

The URL stays the same across redeploys.

On the team laptop the Google Cloud CLI is at `C:\semevia\google-cloud-sdk` and its sign-in is stored in
`C:\semevia\gcloud_config`, so set that first in each new PowerShell window (otherwise gcloud reports that no
project is set):

```
$env:CLOUDSDK_CONFIG = "C:\semevia\gcloud_config"
C:\semevia\google-cloud-sdk\bin\gcloud.cmd run services update semevia --region asia-south1 --project semevia --min-instances 0
```

## Limits the team must manage

* The minimum instance is billed while it runs (covered by the Google Cloud free-trial credit). After judging,
  set `--min-instances 0` to stop that cost; the first request after an idle period then waits for the models to
  load (about 15 s of warm-up, `warmup_ms` in `/readyz`).
* The CPU differs from the team laptop, so latency in `reports/release_acceptance.json` is Cloud Run's, not the
  laptop's.

## v2 (r4): not deployed during judging

r4 lives on branch `semevia/v2` on the team laptop. It is not pushed, not merged and not deployed until the
hackathon evaluation is over (`NEXT.md`, "Iteration v2 (r4) decision record"). Until the team redeploys,
<https://semevia.web.app> and every live check in `reports/release_acceptance.json` describe r3-int8, not r4. Deploy
r4 only if its pre-registered release rule passed and the team has decided to replace r3-int8.

**What was measured locally (team laptop, `docker compose` with the `compose.yaml` limits of 2 CPUs and 4 GiB,
`SEMEVIA_TORCH_THREADS=2`):**

* Memory: after the latency run, `docker stats` reported about 3.1 GiB used of the 4 GiB limit, in the local
  container check (stage C, `scripts/r4_stage_c.py`; `docker_stats` in `reports/r4_stage_c_result.json`). The
  container holds the ONNX FP32 encoder and, for Grad-CAM, the three PyTorch networks as well (`app/main.py` loads
  them before readiness), so r4 fits in 4 GiB with little headroom. That check did not measure peak memory during
  `/explain` or all-vehicles requests.
* Latency on 30 tune photos, server p50 1512.7 ms, p95 1624.4 ms, warm-up 21161 ms (`/readyz` `warmup_ms`):
  `reports/latency_r4_ens_ckpt_109253a42d72_5ec21584b7.json`. Most of each request is the three encoders
  (`features_and_classifier_ms` in the same file's rows). These are laptop numbers; Cloud Run's CPU is different,
  so re-measure there with `scripts/check_release.py`. The r3-int8 public-URL numbers in
  `reports/release_acceptance.json` are client times over the network and cannot be compared with them.
* Image size: `docker image inspect semevia:local` reported 9,490,996,489 bytes for the r4 image built on
  2026-11-07 (22:28 UTC), against 3,241,832,918 bytes for the pushed r3-int8 image (same command, tag
  `asia-south1-docker.pkg.dev/semevia/semevia/semevia:r3-int8`). In that image `docker history semevia:local`
  showed the `COPY artifacts` layer (1.64 GB) stored a second time by the `RUN useradd ... chown -R semevia /srv`
  layer (1.64 GB). Commit `9eb7e7b` removed the recursive `chown` from the `Dockerfile` (the app only reads under
  `/srv`); the image rebuilt without it (created 2026-11-08 00:38 UTC) reports 6,329,252,593 bytes with the same
  command, and its history has the 1.64 GB `COPY artifacts` layer only once.

**Recommended Cloud Run settings for r4 (not yet tried on Cloud Run):** 8 GiB memory and 2 vCPU (Cloud Run needs at
least 2 vCPU above 4 GiB; 4 vCPU if the team wants more speed). 4 GiB would leave too little headroom for Grad-CAM
and all-vehicles requests. With 4 vCPU set `SEMEVIA_TORCH_THREADS=4`; r4 latency at 4 threads has not been
measured. Keep one minimum instance during any demo, because a cold start loads both encoder files
(`encoder_fp32.onnx`, 777,596,879 bytes, and `backbone_ckpt_109253a42d72.pth`, 781,407,299 bytes, in
`artifacts/release_manifest.json`). A concurrency of 5 matches the app's own limit (one active job plus a queue of
four, `configs/runtime.yaml`), so Cloud Run sends further requests to a second instance (up to `--max-instances 2`)
instead of the first one answering "busy".

**Model files.** The r4 learned files have no public URL yet (`"url": null` in `artifacts/release_manifest.json`).
The image must therefore be built on the team laptop, where they are in `artifacts/store/release/` (the
`.dockerignore` lets that folder into the build). A clean build elsewhere would start without recognition until the
files are published and their URLs added.

**Deploy commands for later (after judging, after the team decides):**

```
$env:CLOUDSDK_CONFIG = "C:\semevia\gcloud_config"
$gcloud = "C:\semevia\google-cloud-sdk\bin\gcloud.cmd"
& $gcloud auth configure-docker asia-south1-docker.pkg.dev
docker compose build
docker tag semevia:local asia-south1-docker.pkg.dev/semevia/semevia/semevia:r4
docker push asia-south1-docker.pkg.dev/semevia/semevia/semevia:r4
# deploy as a tagged revision that receives NO traffic, check it, then move traffic
& $gcloud run deploy semevia --project semevia --region asia-south1 `
  --image asia-south1-docker.pkg.dev/semevia/semevia/semevia:r4 `
  --memory 8Gi --cpu 2 --concurrency 5 --min-instances 1 --max-instances 2 `
  --timeout 300 --cpu-boost --set-env-vars SEMEVIA_TORCH_THREADS=2 --no-traffic --tag r4
python scripts/check_release.py --url https://r4---semevia-298534486429.asia-south1.run.app
& $gcloud run services update-traffic semevia --project semevia --region asia-south1 --to-tags r4=100
python scripts/check_release.py --url https://semevia.web.app
```

Check that `/readyz` names the r4 bundle (`bundle_id` starting `ens_ckpt_109253a42d72_`) and `encoder_runtime:
onnx_fp32`, then commit the new `reports/release_acceptance.json` and update the status lines at the top of this
file, `README.md` and `docs/viva_prep.md`. Firebase Hosting needs no change (`deploy/firebase/firebase.json` already
forwards to the service).

**Rollback to r3-int8** (the r3-int8 image stays in Artifact Registry):

```
& $gcloud run deploy semevia --project semevia --region asia-south1 `
  --image asia-south1-docker.pkg.dev/semevia/semevia/semevia:r3-int8 --memory 4Gi --cpu 2 --concurrency 8
```

After judging, `--min-instances 0` (see above) also saves credit with r4; the first request after an idle period
then waits for the r4 warm-up.

## Options considered

* Cloudflare quick tunnel to the team laptop: used until 2026-11-07 (address
  `readings-agency-respond-bacteria.trycloudflare.com`); it worked only while the laptop, Docker Desktop and
  `cloudflared` were running.
* Hugging Face Docker Space: Hugging Face answered `402 Payment Required` (Docker Spaces on free CPU need a PRO
  subscription). Ready to use with `scripts/prepare_hf_space.py` if the team subscribes.
* Render or a VPS: not needed after Cloud Run.
