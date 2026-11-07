"""Fine-tune YOLO11n (COCO weights) as a single-class car detector on the train-split Stanford boxes.

Usage:
  python scripts/train_detector.py --data C:/semevia/yolo_cars/data.yaml

Validation uses the tune partition only (scripts/prepare_detector_data.py). Writes
<store>/runs/detector/yolo11n_cars_r4/ (weights/best.pt, last.pt, results.csv) and a summary JSON. Resumes from
last.pt when present. Plots are off so Ultralytics never fetches fonts; the run happens in a work folder that
holds a copy of yolo11n.pt so its AMP self-check does not download weights either.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.detector import disable_ultralytics_pil_autoinstall  # noqa: E402

RUN = "yolo11n_cars_r4"
HYPER = dict(epochs=60, imgsz=640, batch=32, patience=15, cos_lr=True, close_mosaic=10, seed=20261107,
             deterministic=True, single_cls=True, plots=False, workers=6, optimizer="AdamW", lr0=0.001,
             degrees=0.0, fliplr=0.5, mosaic=1.0, scale=0.5)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--weights", default=str(ROOT / "artifacts/store/release/yolo11n.pt"))
    args = ap.parse_args()
    store = Path(os.environ.get("SEMEVIA_ARTIFACT_STORE", "C:/semevia/store"))
    project = store / "runs" / "detector"
    work = project / "_work"
    work.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.weights, work / "yolo11n.pt")
    os.chdir(work)
    disable_ultralytics_pil_autoinstall()
    from ultralytics import YOLO

    last = project / RUN / "weights" / "last.pt"
    t = time.time()
    if last.exists():
        YOLO(str(last)).train(resume=True)
    else:
        YOLO(str(work / "yolo11n.pt")).train(data=args.data, project=str(project), name=RUN, exist_ok=True, **HYPER)
    best = project / RUN / "weights" / "best.pt"
    summary = {"run": RUN, "hyper": HYPER, "data": args.data, "start_weights_sha256":
               hashlib.sha256(Path(args.weights).read_bytes()).hexdigest(), "wall_seconds": round(time.time() - t, 1),
               "best": str(best), "best_sha256": hashlib.sha256(best.read_bytes()).hexdigest() if best.exists() else None}
    (project / RUN / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
