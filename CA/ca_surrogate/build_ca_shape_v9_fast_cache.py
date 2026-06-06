#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
build_ca_shape_v9_fast_cache.py

把 v9 多通道数据集从压缩 npz 转成训练友好的 fast cache。

解决的问题：
  原始训练每个 batch 都要反复读取 / 解压 x_damask.npz，CPU 等待严重，GPU 吃不满。
  本脚本提前完成：
    1) 读取 manifest.csv
    2) 计算或读取通道 mean/std
    3) 把每个唯一 x_*.npz 标准化后保存成未压缩 .npy
    4) 把每个 y.npz 打包成 y_cache.npy
    5) 生成 manifest_fast.csv

输出：
  cache-root\
    manifest_fast.csv
    channel_stats.npz
    build_report.json
    cache_x\
      <hash>.npy       # float16 or float32, shape=(C,H,W), 已标准化裁剪
    cache_y\
      <hash>.npy       # uint8, shape=(4,H,W), final/srx/new/erase

推荐命令：
  conda activate grains
  cd D:\code\grain_web\CA

  python .\ca_surrogate\build_ca_shape_v9_fast_cache.py `
    --manifest "D:\ca_dataset\ca_shape_v9_multichannel\manifest.csv" `
    --data-root "D:\ca_dataset\ca_shape_v9_multichannel" `
    --cache-root "D:\ca_dataset\ca_shape_v9_multichannel_fastcache" `
    --source-name damask `
    --dtype float16 `
    --force
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

try:
    from tqdm import tqdm
except Exception:
    tqdm = None


def progress(x, desc=""):
    return tqdm(x, desc=desc) if tqdm is not None else x


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        keys = []
        for r in rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        fieldnames = keys
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def write_json(path: Path, obj: Any):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def as_path(p: str | Path, root: Path | None = None) -> Path:
    p = Path(str(p))
    if p.is_absolute():
        return p
    return (root / p) if root is not None else p


def rel(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except Exception:
        return str(path)


def safe_float(x, default=0.0) -> float:
    try:
        return float(x)
    except Exception:
        return float(default)


def filter_rows(rows, source_name: str, target_fractions: list[float] | None):
    out = []
    tf = None
    if target_fractions:
        tf = {round(float(x), 3) for x in target_fractions}
    for r in rows:
        sn = str(r.get("source_name", "damask")).lower()
        if source_name != "all" and sn != source_name.lower():
            continue
        if tf is not None:
            f = round(safe_float(r.get("target_fraction", 0.0)), 3)
            if f not in tf:
                continue
        out.append(r)
    return out


def unique_paths(rows, col: str, data_root: Path) -> list[Path]:
    seen = set()
    out = []
    for r in rows:
        p = as_path(r[col], data_root)
        s = str(p)
        if s not in seen:
            seen.add(s)
            out.append(p)
    return out


def path_hash(path: Path) -> str:
    return hashlib.sha1(str(path).encode("utf-8", errors="ignore")).hexdigest()[:16]


def load_x_npz(path: Path) -> np.ndarray:
    d = np.load(path)
    if "x" not in d:
        raise KeyError(f"{path} has no key 'x'")
    x = d["x"].astype(np.float32)
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def load_y_npz(path: Path) -> np.ndarray:
    d = np.load(path)
    final = d["y_final_gb"] if "y_final_gb" in d else d["final_gb"]
    srx = d["y_srx"] if "y_srx" in d else d["srx"]
    new = d["y_new_gb"] if "y_new_gb" in d else np.zeros_like(final)
    erase = d["y_erase_gb"] if "y_erase_gb" in d else np.zeros_like(final)
    y = np.stack([final, srx, new, erase], axis=0)
    return (y > 0.5).astype(np.uint8)


def compute_stats(rows, data_root: Path, stats_path: Path, sample_pixels: int, seed: int, force: bool):
    if stats_path.exists() and not force:
        d = np.load(stats_path)
        return d["mean"].astype(np.float32), d["std"].astype(np.float32)

    rng = np.random.default_rng(seed)
    x_paths = unique_paths(rows, "x_path", data_root)
    if not x_paths:
        raise RuntimeError("no x paths")

    sum_c = None
    sum2_c = None
    count = 0

    for p in progress(x_paths, desc="[stats x]"):
        x = load_x_npz(p)
        c, h, w = x.shape
        n = h * w
        m = min(int(sample_pixels), n)
        idx = rng.choice(n, size=m, replace=False) if m < n else np.arange(n)
        xs = x.reshape(c, n)[:, idx].astype(np.float64)

        if sum_c is None:
            sum_c = np.zeros(c, dtype=np.float64)
            sum2_c = np.zeros(c, dtype=np.float64)

        sum_c += xs.sum(axis=1)
        sum2_c += (xs * xs).sum(axis=1)
        count += m

    mean = (sum_c / max(count, 1)).astype(np.float32)
    var = sum2_c / max(count, 1) - mean.astype(np.float64) ** 2
    std = np.sqrt(np.maximum(var, 1e-8)).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)

    stats_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(stats_path, mean=mean, std=std, x_paths=np.array([str(p) for p in x_paths]))
    return mean, std


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--cache-root", required=True, type=Path)
    ap.add_argument("--source-name", default="damask", choices=["damask", "pred", "all"])
    ap.add_argument("--target-fractions", nargs="*", type=float, default=None)
    ap.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    ap.add_argument("--sample-pixels", type=int, default=20000)
    ap.add_argument("--normalize-clip", type=float, default=6.0)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    rows0 = load_csv(args.manifest)
    rows = filter_rows(rows0, args.source_name, args.target_fractions)

    if not rows:
        raise RuntimeError("No rows after filtering.")

    cache_root = args.cache_root
    x_dir = cache_root / "cache_x"
    y_dir = cache_root / "cache_y"
    x_dir.mkdir(parents=True, exist_ok=True)
    y_dir.mkdir(parents=True, exist_ok=True)

    stats_path = cache_root / "channel_stats.npz"
    mean, std = compute_stats(rows, args.data_root, stats_path, args.sample_pixels, args.seed, force=args.force)

    dtype = np.float16 if args.dtype == "float16" else np.float32

    # x cache
    x_map = {}
    x_paths = unique_paths(rows, "x_path", args.data_root)
    for p in progress(x_paths, desc="[cache x]"):
        h = path_hash(p)
        out = x_dir / f"x_{h}_{args.dtype}.npy"
        if args.force or not out.exists():
            x = load_x_npz(p)
            if x.shape[0] != mean.shape[0]:
                raise RuntimeError(f"x C={x.shape[0]} != stats C={mean.shape[0]}: {p}")
            x = (x - mean[:, None, None]) / std[:, None, None]
            if args.normalize_clip > 0:
                x = np.clip(x, -args.normalize_clip, args.normalize_clip)
            np.save(out, x.astype(dtype))
        x_map[str(p)] = out

    # y cache
    y_map = {}
    y_paths = unique_paths(rows, "y_path", args.data_root)
    for p in progress(y_paths, desc="[cache y]"):
        h = path_hash(p)
        out = y_dir / f"y_{h}.npy"
        if args.force or not out.exists():
            y = load_y_npz(p)
            np.save(out, y.astype(np.uint8))
        y_map[str(p)] = out

    # manifest_fast
    fast_rows = []
    for r in rows:
        xp = as_path(r["x_path"], args.data_root)
        yp = as_path(r["y_path"], args.data_root)
        rr = dict(r)
        rr["x_cache_path"] = rel(x_map[str(xp)], cache_root)
        rr["y_cache_path"] = rel(y_map[str(yp)], cache_root)
        rr["cache_root"] = str(cache_root)
        rr["cache_dtype"] = args.dtype
        rr["base_n_channels"] = len(mean)
        fast_rows.append(rr)

    save_csv(cache_root / "manifest_fast.csv", fast_rows)
    write_json(cache_root / "build_report.json", {
        "manifest": str(args.manifest),
        "data_root": str(args.data_root),
        "cache_root": str(cache_root),
        "source_name": args.source_name,
        "n_rows": len(fast_rows),
        "n_unique_x": len(x_paths),
        "n_unique_y": len(y_paths),
        "dtype": args.dtype,
        "base_n_channels": int(len(mean)),
        "runtime_channels": 4,
        "normalize_clip": args.normalize_clip,
        "stats_path": str(stats_path),
    })

    print("\n[DONE]")
    print(f"fast manifest: {cache_root / 'manifest_fast.csv'}")
    print(f"stats        : {stats_path}")
    print(f"unique x     : {len(x_paths)}")
    print(f"unique y     : {len(y_paths)}")
    print(f"rows         : {len(fast_rows)}")


if __name__ == "__main__":
    main()
