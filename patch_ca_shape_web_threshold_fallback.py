# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import re
import time
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", default=r"D:\code\grain_web")
    args = ap.parse_args()

    root = Path(args.project_root)
    p = root / "CA" / "ca_surrogate" / "infer_ca_shape_surrogate_web.py"

    if not p.exists():
        raise FileNotFoundError(p)

    text = p.read_text(encoding="utf-8")
    old_text = text

    pattern = (
        r'\n[ \t]*if args\.threshold_mode == "fixed" and not supports_threshold_mode:\n'
        r'[ \t]*raise RuntimeError\(\n'
        r'[ \t]*"You requested --threshold-mode fixed, but base infer script does not support --threshold-mode\. "\n'
        r'[ \t]*f"Please patch this file first: \{base_infer\}"\n'
        r'[ \t]*\)\n'
    )

    repl = (
        '\n'
        '    if args.threshold_mode == "fixed" and not supports_threshold_mode:\n'
        '        print(f"[WARN] base infer does not support --threshold-mode; fallback to --gb-threshold={args.gb_threshold}")\n'
    )

    text2, n = re.subn(pattern, repl, text, count=1)

    if n == 0:
        old = '''    if args.threshold_mode == "fixed" and not supports_threshold_mode:
        raise RuntimeError(
            "You requested --threshold-mode fixed, but base infer script does not support --threshold-mode. "
            f"Please patch this file first: {base_infer}"
        )
'''
        new = '''    if args.threshold_mode == "fixed" and not supports_threshold_mode:
        print(f"[WARN] base infer does not support --threshold-mode; fallback to --gb-threshold={args.gb_threshold}")
'''
        text2 = text.replace(old, new)
        n = 1 if text2 != old_text else 0

    if n == 0:
        raise RuntimeError("Target block not found. Please send infer_ca_shape_surrogate_web.py lines around supports_threshold_mode.")

    tag = time.strftime("%Y%m%d_%H%M%S")
    bak = p.with_suffix(p.suffix + f".bak_threshold_fallback_{tag}")
    bak.write_text(old_text, encoding="utf-8")
    p.write_text(text2, encoding="utf-8")

    print(f"[OK] patched: {p}")
    print(f"[BAK] {bak}")


if __name__ == "__main__":
    main()
