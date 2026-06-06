from __future__ import annotations

import argparse
import shutil
from datetime import datetime
from pathlib import Path


def copy_with_backup(src: Path, dst: Path, tag: str):
    if not src.exists():
        raise FileNotFoundError(str(src))
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        bak = dst.with_name(dst.name + ".bak_" + tag)
        shutil.copy2(dst, bak)
        print(f"[BAK] {bak}")
    shutil.copy2(src, dst)
    print(f"[COPY] {src} -> {dst}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", default=r"D:\code\grain_web")
    args = ap.parse_args()

    root = Path(args.project_root)
    here = Path(__file__).resolve().parent
    tag = datetime.now().strftime("stagevis_%Y%m%d_%H%M%S")

    files = [
        (
            here / "CA" / "ca_surrogate" / "train_ca_shape_surrogate.py",
            root / "CA" / "ca_surrogate" / "train_ca_shape_surrogate.py",
        ),
        (
            here / "CA" / "ca_surrogate" / "infer_ca_shape_surrogate.py",
            root / "CA" / "ca_surrogate" / "infer_ca_shape_surrogate.py",
        ),
    ]

    for src, dst in files:
        copy_with_backup(src, dst, tag)

    print("[DONE] CA shape stage visualization and inference patch installed.")


if __name__ == "__main__":
    main()
