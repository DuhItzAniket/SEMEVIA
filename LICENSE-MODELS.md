# Licences for model files, data products and third-party material

The **source code** in this repository is licensed under the GNU Affero General Public License v3.0
(see [LICENSE](LICENSE)). AGPL-3.0 was chosen because the application ships Ultralytics YOLO11n, which is
itself AGPL-3.0.

## Trained model files

The fine-tuned EfficientNet-B0 backbones, the classical / deep / hybrid heads and the training-only reference
indexes published as GitHub Releases `model-v1`, `model-v2` and `model-v3` (listed with SHA256 in
[artifacts/release_manifest.json](artifacts/release_manifest.json)) are licensed under
**Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)**,
<https://creativecommons.org/licenses/by-nc/4.0/>.

They were trained on the Stanford Cars dataset, which its authors make available for non-commercial research
purposes only; the non-commercial condition is carried over to the trained weights.

## v2 (r4) model files (branch `semevia/v2`; not yet published)

The r4 files are listed with SHA256 in `artifacts/release_manifest.json` on branch `semevia/v2`. At the time of
writing none of the new r4 learned files has a public download URL (`"url": null`, `public_storage: "not yet
published"`); the only exception is `head_classical.joblib`, which is the r3 classical head reused unchanged (same
sha256) and is already on GitHub Release `model-v3`. The live site still serves r3-int8. When the team publishes them, the same terms as above apply
to everything that was fine-tuned or fitted on Stanford Cars:

| r4 file | Built from | Licence of the r4 file |
|---|---|---|
| `backbone_ckpt_109253a42d72.pth` (one file holding the three fine-tuned networks) | ConvNeXt-Base and EfficientNetV2-S from torchvision ImageNet-1K weights (`IMAGENET1K_V1`); DINOv2 ViT-B/14 from `facebook/dinov2-base` (Apache-2.0); all three fine-tuned on Stanford Cars train images | CC BY-NC 4.0, with the Apache-2.0 notice for the DINOv2 part (below) |
| `encoder_fp32.onnx` | ONNX FP32 export of the file above (`src/models/export_onnx.py`) | Same as the file above |
| `head_deep.joblib`, `head_hybrid.joblib`, `head_hybrid_int8.onnx`, `head_classical.joblib` | Heads fitted on Stanford Cars train features; the INT8 graph is derived from `head_hybrid.joblib` | CC BY-NC 4.0 |
| `reference_index.npz`, `reference_index.json` | Embeddings of Stanford Cars training images (no pixels) | CC BY-NC 4.0 |
| `yolo11n.pt` | Stock COCO YOLO11n, used unmodified (detector A, the one r4 serves) | AGPL-3.0 (Ultralytics) |

**Fine-tuned detector (not shipped).** A single-class YOLO11n was fine-tuned from the Ultralytics COCO `yolo11n.pt`
weights on the Stanford Cars train-split boxes (`reports/training/detector_yolo11n_cars_r4_summary.json`). The
pre-registered selection rule did not choose it, so it is not in the r4 bundle and is not published. Its weights
are a derivative of AGPL-3.0 weights, so AGPL-3.0 applies to them; they were also trained on Stanford Cars, whose
terms allow non-commercial research use only. These two conditions do not combine cleanly (AGPL-3.0 does not allow
extra restrictions), which is a further reason the file is kept private. The team should get advice before
publishing it.

**DINOv2 notice.** The DINOv2 member starts from `facebook/dinov2-base` by Meta AI, released under the Apache
License 2.0 (<https://www.apache.org/licenses/LICENSE-2.0>). The r4 ensemble file contains a modified (fine-tuned)
version of those weights. Apache-2.0 allows this; anyone redistributing the r4 file must keep this notice and the
Apache-2.0 licence text with it.

## Reports, figures and documentation

Files under `reports/`, `docs/` and the evaluation file `eval_P5_T35.md` are licensed under
**Creative Commons Attribution 4.0 International (CC BY 4.0)**, <https://creativecommons.org/licenses/by/4.0/>.

## Third-party material (not covered by the licences above)

| Material | Licence | Notes |
|---|---|---|
| Stanford Cars dataset (Krause et al., 2013) | Non-commercial research use | Not redistributed by this repository or the container |
| YOLO11n weights and the Ultralytics library | AGPL-3.0 | Downloaded at build time from the Ultralytics release |
| torchvision ImageNet EfficientNet-B0 weights (starting point for fine-tuning) | BSD-3-Clause (torchvision) | Used only to initialise training |
| torchvision ImageNet-1K ConvNeXt-Base and EfficientNetV2-S weights (`IMAGENET1K_V1`; r4 starting points) | BSD-3-Clause (torchvision) | Used only to initialise r4 training (`configs/train_v4_convnext_b.yaml`, `configs/train_v4_effv2s.yaml`); the weights were trained by the torchvision authors on ImageNet-1K, whose own terms of access are set by the ImageNet project |
| DINOv2 ViT-B/14 weights `facebook/dinov2-base` (Meta AI; r4 starting point) | Apache-2.0 | Used to initialise r4 training (`configs/train_v4_dinov2.yaml`); the container builds the architecture from a fixed config and loads the r4 weights, with Hugging Face hub access off (`HF_HUB_OFFLINE=1` in the `Dockerfile`) |
| Hugging Face `transformers` library (builds the DINOv2 member) | Apache-2.0 | Installed from `requirements-infer.txt` |
| Example photos in `app/static/examples/` | CC BY 2.0 / CC BY-SA 4.0 | Authors and sources in `app/static/examples/credits.json` and on the app page |
| Negative-suite photos | CC0, public domain, CC BY, CC BY-SA | Sources, authors and licences in `artifacts/negative_manifests/`; images not in Git |
