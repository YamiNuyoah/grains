#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Patch backend DAMASK visualization mapping to expose E_store_proxy_hotspot.

Usage:
  cd ~/grain_web
  python3 patch_damask_hotspot_mapping.py

The script scans Python files under the current project and patches any file that has
build_damask_visualizations(...) with E_store_proxy_* items.
It also patches hotspot_vis / pred_res fallback mapping if present.
"""

from pathlib import Path
import re
from datetime import datetime

ROOT = Path(".").resolve()
SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv", "env", "data", "web_jobs", "outputs", "runs"}

def should_skip(path: Path) -> bool:
    return any(part in SKIP_DIRS for part in path.parts)

def patch_text(text: str):
    changed = False

    pattern = r'''def build_damask_visualizations\(output_dir\):\n    out = Path\(output_dir\)\n    items = \{.*?\n    \}\n    vis = \{\}'''
    replacement = '''def build_damask_visualizations(output_dir):
    out = Path(output_dir)
    items = {
        "E_store_proxy_density": ("DAMASK E_store Proxy Density", "E_store_proxy_density.npy", "E_store_proxy_density.png", "proxy density"),
        "E_store_proxy_log10": ("log10(DAMASK E_store Proxy)", "E_store_proxy_log10.npy", "E_store_proxy_log10.png", "log10(proxy)"),
        "E_store_proxy_norm01": ("DAMASK E_store Proxy Norm01", "E_store_proxy_norm01.npy", "E_store_proxy_norm01.png", "0-1"),
        "E_store_proxy_hotspot": ("DAMASK Hotspot Probability", "E_store_proxy_hotspot.npy", "E_store_proxy_hotspot.png", "probability"),
        "hotspot": ("DAMASK Hotspot Probability", "E_store_proxy_hotspot.npy", "E_store_proxy_hotspot.png", "probability"),
        "E_store_proxy_raw": ("DAMASK E_store Proxy Raw", "E_store_proxy_raw.npy", "E_store_proxy_raw.png", "raw proxy"),
        "gamma_abs_sum": ("DAMASK gamma abs sum", "gamma_abs_sum.npy", "gamma_abs_sum.png", "gamma"),
        "xi_sum": ("DAMASK xi sum", "xi_sum.npy", "xi_sum.png", "xi"),
    }
    vis = {}'''

    text2, n = re.subn(pattern, replacement, text, count=1, flags=re.S)
    if n:
        text = text2
        changed = True

    replacements = {
        '"hotspot_vis": result_payload.get("hotspot_vis") or visualizations.get("hotspot", {}).get("url") or visualizations.get("E_store_proxy_hotspot", {}).get("url") or visualizations.get("E_store_proxy_raw", {}).get("url"),':
        '"hotspot_vis": result_payload.get("hotspot_vis") or visualizations.get("hotspot", {}).get("url") or visualizations.get("E_store_proxy_hotspot", {}).get("url") or visualizations.get("E_store_proxy_raw", {}).get("url"),',

        '"pred_res": result_payload.get("pred_res") or visualizations.get("hotspot", {}).get("npy_url") or visualizations.get("E_store_proxy_hotspot", {}).get("npy_url") or visualizations.get("E_store_proxy_raw", {}).get("npy_url"),':
        '"pred_res": result_payload.get("pred_res") or visualizations.get("hotspot", {}).get("npy_url") or visualizations.get("E_store_proxy_hotspot", {}).get("npy_url") or visualizations.get("E_store_proxy_raw", {}).get("npy_url"),',

        '"hotspot_vis": visualizations.get("hotspot", {}).get("url") or visualizations.get("E_store_proxy_hotspot", {}).get("url") or visualizations.get("E_store_proxy_raw", {}).get("url"),':
        '"hotspot_vis": visualizations.get("hotspot", {}).get("url") or visualizations.get("E_store_proxy_hotspot", {}).get("url") or visualizations.get("E_store_proxy_raw", {}).get("url"),',

        '"pred_res": visualizations.get("hotspot", {}).get("npy_url") or visualizations.get("E_store_proxy_hotspot", {}).get("npy_url") or visualizations.get("E_store_proxy_raw", {}).get("npy_url"),':
        '"pred_res": visualizations.get("hotspot", {}).get("npy_url") or visualizations.get("E_store_proxy_hotspot", {}).get("npy_url") or visualizations.get("E_store_proxy_raw", {}).get("npy_url"),',
    }

    for old, new in replacements.items():
        if old in text:
            text = text.replace(old, new)
            changed = True

    return text, changed

patched = []
candidates = [p for p in ROOT.rglob("*.py") if not should_skip(p)]
for p in candidates:
    try:
        text = p.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        continue

    if "E_store_proxy" not in text and "build_damask_visualizations" not in text:
        continue

    new_text, changed = patch_text(text)
    if not changed:
        continue

    backup = p.with_suffix(p.suffix + f".bak_hotspot_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    backup.write_text(text, encoding="utf-8")
    p.write_text(new_text, encoding="utf-8")
    patched.append((str(p.relative_to(ROOT)), str(backup.relative_to(ROOT))))

print("[DONE] patched files:")
for file, backup in patched:
    print(f"  {file}  (backup: {backup})")

if not patched:
    print("[WARN] no file was patched. Run this to locate the mapping manually:")
    print(r'  grep -RIn "build_damask_visualizations\|E_store_proxy_raw" .')
