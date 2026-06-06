#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
patch_train_ca_progress_true_oneline.py

修复 train_ca_morph_surrogate_cached.py 的进度显示：
  - 当前版本使用 print(msg, end="", flush=True)，所以进度会连在同一行后面，不会覆盖。
  - 这个补丁改成 print("\r" + msg.ljust(220), end="", flush=True)，在 PowerShell/Windows Terminal 中会原地刷新。
  - 每个 epoch 后仍然会打印 train/val 的 iou、dice、frac_mae、loss、score。

运行：
  conda activate grains
  cd D:\code\grain_web\CA
  python .\patch_train_ca_progress_true_oneline.py
"""

from pathlib import Path

p = Path(r"D:\code\grain_web\CA\ca_surrogate\train_ca_morph_surrogate_cached.py")
if not p.exists():
    raise FileNotFoundError(p)

s = p.read_text(encoding="utf-8")
bak = p.with_suffix(".py.bak_true_oneline")
bak.write_text(s, encoding="utf-8")

old = 'print(msg, end="", flush=True)'
new = 'print("\\\\r" + msg.ljust(220), end="", flush=True)'

count = s.count(old)
if count == 0:
    print("[WARN] 没找到需要替换的 print(msg, end=\"\", flush=True)。可能已经修过了。")
else:
    s = s.replace(old, new)
    # 更清楚地显示上一轮 best 值
    s = s.replace(
        'f"score={score:.4f} best={best_score:.4f} "\\n                f"{\\\'[BEST]\\\' if is_best else \\\'\\\'}",',
        'f"score={score:.4f} prev_best={best_score:.4f} "\\n                f"{\\\'[BEST]\\\' if is_best else \\\'\\\'}",'
    )
    p.write_text(s, encoding="utf-8")
    print(f"[OK] replaced {count} progress print calls")
    print(f"[FILE] {p}")
    print(f"[BAK]  {bak}")
    print("现在 PowerShell/Windows Terminal 中 train/eval 进度会原地刷新；每个 epoch 后仍会输出完整指标。")
