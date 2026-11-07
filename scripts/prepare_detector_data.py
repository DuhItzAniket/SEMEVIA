"""Write a YOLO-format, single-class ("car") detection dataset from the train and tune manifests.

Usage:
  python scripts/prepare_detector_data.py --out C:/semevia/yolo_cars

Only the train partition is used for training and the tune partition for validation; calibration and test
images are never written. Images are hard links to the original files (no copy), except the few with an EXIF
orientation tag, which are saved already rotated so the label frame matches what any loader sees. Labels are the
manifest's canonical boxes (ltrb, half-open, 0-based, in the oriented frame) as normalised YOLO xywh.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.manifest import read_manifest  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-root", default=os.environ.get("SEMEVIA_DATA_ROOT"))
    args = ap.parse_args()
    data_root, out = Path(args.data_root), Path(args.out)
    idx = json.loads((ROOT / "artifacts/manifests/manifest_index.json").read_text(encoding="utf-8"))
    counts = {}
    for part, split in (("train", "train"), ("tune", "val")):
        recs = read_manifest(ROOT / "artifacts/manifests" / idx["partitions"][part]["file"])
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        rotated = 0
        for r in recs:
            stem = f"{r.source_split}_{Path(r.rel_path).stem}"
            src = data_root / r.rel_path
            dst = out / "images" / split / f"{stem}{src.suffix.lower()}"
            if not dst.exists():
                if r.exif_orientation != 1:
                    from PIL import Image

                    from src.data.crops import load_rgb

                    Image.fromarray(load_rgb(src)).save(dst.with_suffix(".png"))
                    dst = dst.with_suffix(".png")
                    rotated += 1
                else:
                    os.link(src, dst)
            l, t, rr, b = r.box
            cx, cy = (l + rr) / 2 / r.width, (t + b) / 2 / r.height
            bw, bh = (rr - l) / r.width, (b - t) / r.height
            (out / "labels" / split / f"{dst.stem}.txt").write_text(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n",
                                                                     encoding="utf-8")
        counts[part] = {"images": len(recs), "rotated_copies": rotated,
                        "manifest_sha256": idx["partitions"][part]["sha256"]}
    (out / "data.yaml").write_text(f"path: {out.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: car\n",
                                   encoding="utf-8")
    (out / "dataset_info.json").write_text(json.dumps(counts, indent=1), encoding="utf-8")
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
