"""Pack the r4 members' best fine-tuned checkpoints into one ensemble file and print its tag.

Usage:
  python scripts/pack_ensemble.py --runs convnext_b_r4 effv2s_r4 dinov2_b_r4 --out C:/semevia/store/ensembles/ens_r4.pth

Member order is the order given (and is the order of the joined embedding). Each member must have completed at
least one fine-tuning epoch. Writes <out> and <out>.json (members, tune top-1 of each, source checkpoint hashes).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.backbone import make_ensemble_file  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    store = Path(os.environ.get("SEMEVIA_ARTIFACT_STORE", "C:/semevia/store"))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    info = make_ensemble_file([store / "runs" / r / "best_finetuned.pt" for r in args.runs], out)
    info["sha256"] = hashlib.sha256(out.read_bytes()).hexdigest()
    info["tag"] = "ckpt_" + info["sha256"][:12]
    out.with_suffix(".json").write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
