#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
build_ca_shape_v9_multichannel_dataset.py

用途：
  把三类数据配对并整理成 CA shape surrogate v9 的多通道训练数据集：

  1) CA compact 结果:
       D:\ca_compact\proxy_raw_ca_f0025_parallel
     每个 case 内应有:
       case_summary.json
       input\labels.npy
       input\E_store_proxy_log10.npy
       frames\*\frame_state.npz
       frames\*\frame_meta.json

  2) DAMASK 结果:
       D:\damask_output
     每个 case 内优先使用:
       proxy_targets\final_increment\E_store_proxy_log10.npy
       proxy_targets\final_increment\E_store_proxy_raw.npy
       pipeline_output\labels.npy
       pipeline_output\pixel_size.json

  3) 已清洗 / allfast 特征:
       D:\code\CA\data_clean
     每个 case 内应有:
       features\step_0\useful_channels_allfast_v2.txt
       features\step_0\*.npy

匹配规则：
  从文件夹名中提取 RGMaskXX_X_X，例如 RGMask11_1_3。
  只要三类数据的 RGMaskXX_X_X 相同，就认为是同一个 case。

输出：
  out-root\
    manifest.csv
    match_report.csv
    channel_manifest.json
    build_report.json
    split_train.txt
    split_val.txt
    cases\
      RGMask11_1_3\
        x_damask.npz
        x_damask_channels.txt
        case_info.json
        targets\
          fraction_0.050\
            y.npz
            meta.json

推荐先 dry-run 检查配对：
  conda activate grains
  cd D:\code\grain_web\CA

  python .\ca_surrogate\build_ca_shape_v9_multichannel_dataset.py ^
    --ca-root "D:\ca_compact\proxy_raw_ca_f0025_parallel" ^
    --damask-root "D:\damask_output" ^
    --clean-root "D:\code\CA\data_clean" ^
    --out-root "D:\ca_dataset\ca_shape_v9_multichannel" ^
    --dry-run

正式构建：
  python .\ca_surrogate\build_ca_shape_v9_multichannel_dataset.py ^
    --ca-root "D:\ca_compact\proxy_raw_ca_f0025_parallel" ^
    --damask-root "D:\damask_output" ^
    --clean-root "D:\code\CA\data_clean" ^
    --out-root "D:\ca_dataset\ca_shape_v9_multichannel" ^
    --target-fractions 0.05 0.10 0.20 0.40 0.60 0.80 0.99 ^
    --max-fraction-error 0.035 ^
    --val-ratio 0.2 ^
    --force
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np

try:
    from scipy import ndimage as ndi
except Exception as e:
    raise RuntimeError("缺少 scipy。请在 grains 环境中安装或确认 scipy 可用。") from e


ALLFAST_FALLBACK = [
    "GS_map.npy", "LGB_map.npy", "LGC_map.npy", "GB_mask.npy",
    "quat_0.npy", "quat_1.npy", "quat_2.npy", "quat_3.npy",
    "valid_mask.npy", "boundary_invalid_mask.npy", "TJ_mask.npy",
    "distance_to_GB.npy", "distance_to_TJ.npy",
    "gb_misori_mean.npy", "gb_misori_max.npy",
    "schmid_max_y.npy", "schmid_top3_mean_y.npy", "schmid_anisotropy_y.npy",
    "schmid_trace_cos2_y.npy", "schmid_trace_sin2_y.npy",
    "schmid_max_z.npy", "schmid_top3_mean_z.npy", "schmid_anisotropy_z.npy",
    "schmid_trace_cos2_z.npy", "schmid_trace_sin2_z.npy",
    "schmid_max_y_RT.npy", "schmid_top3_mean_y_RT.npy", "schmid_anisotropy_y_RT.npy",
    "schmid_trace_cos2_y_RT.npy", "schmid_trace_sin2_y_RT.npy",
    "schmid_max_z_RT.npy", "schmid_top3_mean_z_RT.npy", "schmid_anisotropy_z_RT.npy",
    "schmid_trace_cos2_z_RT.npy", "schmid_trace_sin2_z_RT.npy",
    "load_n_steps.npy", "load_total_t.npy", "load_total_N.npy",
    "load_dotF_yy_0.npy", "load_dotF_yy_1.npy", "load_dotF_absmax.npy",
]


# -----------------------
# 基础 IO
# -----------------------
def read_json(path: Path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8", errors="ignore"))


def write_json(path: Path, obj: Any):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def save_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        keys = []
        for r in rows:
            for k in r.keys():
                if k not in keys:
                    keys.append(k)
        fieldnames = keys
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def rel(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except Exception:
        return str(path)


def load_npy(path: Path, dtype=np.float32) -> np.ndarray:
    a = np.load(path)
    a = np.asarray(a)
    if dtype is not None:
        a = a.astype(dtype)
    if np.issubdtype(a.dtype, np.floating):
        a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
    return a


def save_npyz(path: Path, **kwargs):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **kwargs)


# -----------------------
# 匹配 key
# -----------------------
def rg_key(name: str) -> str | None:
    """
    从任意路径/文件夹名中提取 RGMaskXX_X_X。
    例：
      img_00007_RGMask11_1_3_preprocessed_black_for_infer
      -> RGMask11_1_3
    """
    m = re.search(r"(RGMask\d+_\d+_\d+)", str(name), flags=re.IGNORECASE)
    if not m:
        return None
    s = m.group(1)
    # 统一大小写格式：RGMask11_1_3
    m2 = re.match(r"rgmask(\d+_\d+_\d+)", s, flags=re.IGNORECASE)
    return "RGMask" + m2.group(1) if m2 else s


def sort_key_path(p: Path):
    nums = [int(x) for x in re.findall(r"\d+", p.name)]
    return (nums, len(str(p)), str(p))


def collect_case_dirs(root: Path, kind: str) -> dict[str, list[Path]]:
    """
    kind:
      ca     : case_summary.json + frames + input
      damask : proxy_targets/final_increment 或 pipeline_output
      clean  : features/step_0/useful_channels_allfast_v2.txt
      pred   : pred_log10.npy
    """
    root = Path(root)
    out: dict[str, list[Path]] = {}
    if not root.exists():
        return out

    def is_match_dir(d: Path) -> bool:
        if kind == "ca":
            return (d / "case_summary.json").exists() and (d / "frames").is_dir()
        if kind == "damask":
            return (d / "proxy_targets" / "final_increment").is_dir() or (d / "pipeline_output").is_dir()
        if kind == "clean":
            return (d / "features" / "step_0" / "useful_channels_allfast_v2.txt").exists() or (d / "features" / "step_0").is_dir()
        if kind == "pred":
            return (d / "pred_log10.npy").exists() or bool(list(d.glob("**/pred_log10.npy")))
        raise ValueError(kind)

    # root 本身可能就是一个 case
    todo = [root]
    for d, subdirs, files in os.walk(root):
        p = Path(d)

        # 避免在已经识别到的 case 内继续深挖太多
        if is_match_dir(p):
            k = rg_key(p.name) or rg_key(str(p))
            if k:
                out.setdefault(k, []).append(p)
            subdirs[:] = []
            continue

        # 对深层目录做一点剪枝
        parts = p.relative_to(root).parts if p != root else ()
        if len(parts) > 5:
            subdirs[:] = []

    for k in out:
        out[k] = sorted(set(out[k]), key=sort_key_path)
    return out


def pick_one(paths: list[Path] | None, key: str) -> tuple[Path | None, str]:
    if not paths:
        return None, "missing"
    if len(paths) == 1:
        return paths[0], "ok"
    # 优先名字里完整包含 key 的短路径
    ranked = sorted(paths, key=lambda p: (0 if key.lower() in p.name.lower() else 1, len(str(p)), str(p)))
    return ranked[0], f"duplicate:{len(paths)} pick_first"


# -----------------------
# 路径解析
# -----------------------
def find_clean_step_dir(clean_dir: Path) -> Path | None:
    for p in [
        clean_dir / "features" / "step_0",
        clean_dir / "data" / "features" / "step_0",
        clean_dir / "cnn_features" / "step_0",
    ]:
        if p.is_dir():
            return p
    hits = list(clean_dir.rglob("useful_channels_allfast_v2.txt"))
    if hits:
        return hits[0].parent
    return None


def load_channel_list(step_dir: Path) -> list[str]:
    txt = step_dir / "useful_channels_allfast_v2.txt"
    if txt.exists():
        ch = [x.strip() for x in txt.read_text(encoding="utf-8", errors="ignore").splitlines() if x.strip()]
        if ch:
            return ch
    js = step_dir / "useful_channels_allfast_v2.json"
    if js.exists():
        data = read_json(js, {})
        ch = data.get("channels", [])
        if ch:
            return list(ch)
    return list(ALLFAST_FALLBACK)


def find_labels(ca_dir: Path, damask_dir: Path | None, clean_step_dir: Path | None) -> Path | None:
    cands = []
    if clean_step_dir is not None:
        cands += [clean_step_dir / "labels.npy"]
    if damask_dir is not None:
        cands += [
            damask_dir / "pipeline_output" / "labels.npy",
            damask_dir / "damask_input" / "labels.npy",
            damask_dir / "input" / "labels.npy",
            damask_dir / "labels.npy",
        ]
    cands += [
        ca_dir / "input" / "labels.npy",
        ca_dir / "labels.npy",
    ]
    for p in cands:
        if p.exists():
            return p
    hits = list(ca_dir.rglob("labels.npy"))
    return hits[0] if hits else None


def find_estore_log10(ca_dir: Path, damask_dir: Path | None, prefer: str = "damask") -> Path | None:
    damask_cands = []
    if damask_dir is not None:
        damask_cands = [
            damask_dir / "proxy_targets" / "final_increment" / "E_store_proxy_log10.npy",
            damask_dir / "proxy_targets" / "E_store_proxy_log10.npy",
            damask_dir / "pipeline_output" / "E_store_proxy_log10.npy",
            damask_dir / "E_store_proxy_log10.npy",
        ]
    ca_cands = [
        ca_dir / "input" / "E_store_proxy_log10.npy",
        ca_dir / "E_store_proxy_log10.npy",
    ]
    cands = damask_cands + ca_cands if prefer == "damask" else ca_cands + damask_cands
    for p in cands:
        if p.exists():
            return p
    if damask_dir is not None:
        hits = list(damask_dir.rglob("E_store_proxy_log10.npy"))
        if hits:
            return sorted(hits, key=sort_key_path)[0]
    hits = list(ca_dir.rglob("E_store_proxy_log10.npy"))
    return sorted(hits, key=sort_key_path)[0] if hits else None


def find_pred_log10(pred_dir: Path | None, clean_dir: Path | None, damask_dir: Path | None, key: str) -> Path | None:
    cands = []
    for root in [pred_dir, clean_dir, damask_dir]:
        if root is None:
            continue
        root = Path(root)
        cands += [
            root / "pred_log10.npy",
            root / "srxnet" / "pred_log10.npy",
            root / "output" / "pred_log10.npy",
        ]
        hits = [p for p in root.rglob("pred_log10.npy") if rg_key(str(p)) in (None, key)]
        cands += hits
    for p in cands:
        if p.exists():
            return p
    return None


# -----------------------
# 图像/特征
# -----------------------
def ensure_shape(a: np.ndarray, shape: tuple[int, int], order: int = 1, name: str = "") -> np.ndarray:
    if a.shape == shape:
        return a
    if a.ndim != 2:
        raise ValueError(f"{name} shape mismatch: {a.shape} != {shape}")
    zy = shape[0] / a.shape[0]
    zx = shape[1] / a.shape[1]
    return ndi.zoom(a, (zy, zx), order=order).astype(a.dtype)


def norm01_percentile(a: np.ndarray, p1=1, p99=99) -> np.ndarray:
    a = np.asarray(a, np.float32)
    finite = a[np.isfinite(a)]
    if finite.size == 0:
        return np.zeros_like(a, np.float32)
    lo, hi = np.percentile(finite, [p1, p99])
    if hi <= lo + 1e-8:
        return np.zeros_like(a, np.float32)
    return np.clip((a - lo) / (hi - lo), 0, 1).astype(np.float32)


def rank01(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, np.float32)
    flat = a.reshape(-1)
    order = np.argsort(flat, kind="mergesort")
    rank = np.empty_like(order, dtype=np.float32)
    if flat.size <= 1:
        return np.zeros_like(a, dtype=np.float32)
    rank[order] = np.linspace(0.0, 1.0, flat.size, dtype=np.float32)
    return rank.reshape(a.shape)


def binary_edge(mask: np.ndarray) -> np.ndarray:
    b = mask.astype(bool)
    e = np.zeros_like(b, dtype=np.uint8)
    e[1:, :] |= b[1:, :] != b[:-1, :]
    e[:-1, :] |= b[1:, :] != b[:-1, :]
    e[:, 1:] |= b[:, 1:] != b[:, :-1]
    e[:, :-1] |= b[:, 1:] != b[:, :-1]
    return e.astype(np.float32)


def boundary_from_labels(labels: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    lab = labels.astype(np.int64)
    if valid is None:
        valid = np.ones(lab.shape, dtype=bool)
    else:
        valid = valid.astype(bool)
    gb = np.zeros(lab.shape, dtype=bool)

    d = (lab[1:, :] != lab[:-1, :]) & valid[1:, :] & valid[:-1, :]
    gb[1:, :] |= d
    gb[:-1, :] |= d

    d = (lab[:, 1:] != lab[:, :-1]) & valid[:, 1:] & valid[:, :-1]
    gb[:, 1:] |= d
    gb[:, :-1] |= d
    return gb.astype(np.float32)


def dist_to_mask(mask: np.ndarray) -> np.ndarray:
    m = mask > 0.5
    if not m.any():
        return np.ones(mask.shape, np.float32)
    d = ndi.distance_transform_edt(~m).astype(np.float32)
    hi = np.percentile(d, 99)
    if hi <= 1e-8:
        return np.zeros_like(d, np.float32)
    return np.clip(d / hi, 0, 1).astype(np.float32)


def local_area_map(mask: np.ndarray, size=21) -> np.ndarray:
    return ndi.uniform_filter(mask.astype(np.float32), size=int(size), mode="nearest").astype(np.float32)


def grain_stat_maps(labels: np.ndarray, e: np.ndarray, valid: np.ndarray | None = None) -> dict[str, np.ndarray]:
    lab = labels.astype(np.int64)
    if valid is None:
        valid = np.ones(lab.shape, dtype=bool)
    else:
        valid = valid.astype(bool)

    # 压缩 label，避免 label id 很大导致 bincount 内存浪费
    uniq = np.unique(lab[valid])
    idmap = {int(v): i for i, v in enumerate(uniq)}
    comp = np.zeros_like(lab, dtype=np.int32)
    for old, new in idmap.items():
        comp[lab == old] = new

    n = len(uniq)
    flat_id = comp[valid].reshape(-1)
    flat_e = e[valid].astype(np.float32).reshape(-1)

    count = np.bincount(flat_id, minlength=n).astype(np.float32)
    count_safe = np.maximum(count, 1.0)
    s = np.bincount(flat_id, weights=flat_e, minlength=n).astype(np.float32)
    ss = np.bincount(flat_id, weights=flat_e * flat_e, minlength=n).astype(np.float32)
    mean = s / count_safe
    std = np.sqrt(np.maximum(ss / count_safe - mean * mean, 0.0)).astype(np.float32)

    # max / p90 / p95 / hot ratio 用循环，case 数不多可接受
    emax = np.zeros(n, np.float32)
    ep90 = np.zeros(n, np.float32)
    ep95 = np.zeros(n, np.float32)
    hot90_ratio = np.zeros(n, np.float32)
    thr90 = float(np.percentile(flat_e, 90)) if flat_e.size else 0.0

    for i in range(n):
        vals = flat_e[flat_id == i]
        if vals.size == 0:
            continue
        emax[i] = float(np.max(vals))
        ep90[i] = float(np.percentile(vals, 90))
        ep95[i] = float(np.percentile(vals, 95))
        hot90_ratio[i] = float(np.mean(vals >= thr90))

    area_norm = count / max(float(np.percentile(count[count > 0], 99)) if np.any(count > 0) else 1.0, 1.0)

    maps = {
        "grain_area_norm": np.clip(area_norm[comp], 0, 1).astype(np.float32),
        "grain_E_mean": mean[comp].astype(np.float32),
        "grain_E_std": std[comp].astype(np.float32),
        "grain_E_max": emax[comp].astype(np.float32),
        "grain_E_p90": ep90[comp].astype(np.float32),
        "grain_E_p95": ep95[comp].astype(np.float32),
        "grain_E_range": (emax[comp] - mean[comp]).astype(np.float32),
        "grain_E_hot90_ratio": hot90_ratio[comp].astype(np.float32),
        "grain_E_mean_rank01": rank01(mean[comp]).astype(np.float32),
        "grain_E_p95_rank01": rank01(ep95[comp]).astype(np.float32),
    }
    for k in list(maps.keys()):
        maps[k] = np.nan_to_num(maps[k], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return maps


def neighbor_grain_ediff_map(labels: np.ndarray, grain_mean_map: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    lab = labels.astype(np.int64)
    if valid is None:
        valid = np.ones(lab.shape, dtype=bool)
    else:
        valid = valid.astype(bool)
    out = np.zeros(lab.shape, dtype=np.float32)

    d = (lab[1:, :] != lab[:-1, :]) & valid[1:, :] & valid[:-1, :]
    val = np.abs(grain_mean_map[1:, :] - grain_mean_map[:-1, :]) * d
    out[1:, :] = np.maximum(out[1:, :], val)
    out[:-1, :] = np.maximum(out[:-1, :], val)

    d = (lab[:, 1:] != lab[:, :-1]) & valid[:, 1:] & valid[:, :-1]
    val = np.abs(grain_mean_map[:, 1:] - grain_mean_map[:, :-1]) * d
    out[:, 1:] = np.maximum(out[:, 1:], val)
    out[:, :-1] = np.maximum(out[:, :-1], val)

    out = ndi.maximum_filter(out, size=5)
    return norm01_percentile(out)


def build_x_case(
    key: str,
    ca_dir: Path,
    damask_dir: Path | None,
    clean_dir: Path,
    pred_dir: Path | None,
    out_case_dir: Path,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    clean_step = find_clean_step_dir(clean_dir)
    if clean_step is None:
        raise FileNotFoundError(f"clean features/step_0 not found: {clean_dir}")

    labels_path = find_labels(ca_dir, damask_dir, clean_step)
    if labels_path is None:
        raise FileNotFoundError(f"labels.npy not found for {key}")

    labels = load_npy(labels_path, dtype=np.int64)
    shape = labels.shape

    channel_names: list[str] = []
    arrays: list[np.ndarray] = []

    base_channels = load_channel_list(clean_step)
    missing_base = []
    for ch in base_channels:
        p = clean_step / ch
        if not p.exists():
            missing_base.append(ch)
            if args.allow_missing_base:
                arr = np.zeros(shape, np.float32)
            else:
                continue
        else:
            arr = ensure_shape(load_npy(p), shape, order=1, name=ch)
        channel_names.append("base__" + ch.replace(".npy", ""))
        arrays.append(arr.astype(np.float32))

    if missing_base and not args.allow_missing_base:
        raise FileNotFoundError(f"{key} missing base channels: {missing_base[:10]} ... total={len(missing_base)}")

    valid = None
    try:
        idx = channel_names.index("base__valid_mask")
        valid = arrays[idx] > 0.5
    except ValueError:
        valid = labels >= 0

    gb = None
    try:
        idx = channel_names.index("base__GB_mask")
        gb = arrays[idx].astype(np.float32)
    except ValueError:
        gb = boundary_from_labels(labels, valid)

    tj = None
    try:
        idx = channel_names.index("base__TJ_mask")
        tj = arrays[idx].astype(np.float32)
    except ValueError:
        tj = np.zeros(shape, np.float32)

    # 要输出的 E 来源：damask 一定尝试；pred 可选
    e_sources: list[tuple[str, Path, float]] = []
    e_damask = find_estore_log10(ca_dir, damask_dir, prefer="damask")
    if e_damask is None:
        raise FileNotFoundError(f"E_store_proxy_log10.npy not found for {key}")
    e_sources.append(("damask", e_damask, 0.0))

    if args.pred_root:
        pred_index_dir = pred_dir
    else:
        pred_index_dir = None
    e_pred = find_pred_log10(pred_index_dir, clean_dir, damask_dir, key)
    if e_pred is not None and args.include_pred:
        e_sources.append(("pred", e_pred, 1.0))

    outputs = []

    for source_name, e_path, source_type_value in e_sources:
        e = ensure_shape(load_npy(e_path), shape, order=1, name=str(e_path))
        e_norm = norm01_percentile(e)
        e_rank = rank01(e)
        e_mean = float(np.mean(e[valid])) if valid is not None and np.any(valid) else float(np.mean(e))
        e_std = float(np.std(e[valid])) if valid is not None and np.any(valid) else float(np.std(e))
        e_z = ((e - e_mean) / max(e_std, 1e-6)).astype(np.float32)

        yy, xx = np.gradient(e_norm.astype(np.float32))
        grad_mag = np.sqrt(xx * xx + yy * yy).astype(np.float32)
        lap = ndi.laplace(e_norm).astype(np.float32)

        e_channels = {
            "E_log10": e.astype(np.float32),
            "E_norm01": e_norm,
            "E_z_local": e_z,
            "E_rank01": e_rank,
            "E_high80": (e_rank >= 0.80).astype(np.float32),
            "E_high90": (e_rank >= 0.90).astype(np.float32),
            "E_high95": (e_rank >= 0.95).astype(np.float32),
            "E_low20": (e_rank <= 0.20).astype(np.float32),
            "E_grad_x": xx.astype(np.float32),
            "E_grad_y": yy.astype(np.float32),
            "E_grad_mag": norm01_percentile(grad_mag),
            "E_laplacian": norm01_percentile(np.abs(lap)),
            "E_smooth_sigma1": ndi.gaussian_filter(e_norm, 1).astype(np.float32),
            "E_smooth_sigma3": ndi.gaussian_filter(e_norm, 3).astype(np.float32),
            "E_smooth_sigma5": ndi.gaussian_filter(e_norm, 5).astype(np.float32),
        }

        for thr_name in ["E_high80", "E_high90", "E_high95"]:
            e_channels[f"dist_to_{thr_name}"] = dist_to_mask(e_channels[thr_name])
            e_channels[f"{thr_name}_local_area"] = local_area_map(e_channels[thr_name], size=21)

        e_channels["E_times_GB"] = (e_norm * gb).astype(np.float32)
        e_channels["E_times_TJ"] = (e_norm * tj).astype(np.float32)
        e_channels["E_high90_near_GB"] = (e_channels["E_high90"] * ndi.maximum_filter(gb, size=7)).astype(np.float32)
        e_channels["E_high95_near_GB"] = (e_channels["E_high95"] * ndi.maximum_filter(gb, size=7)).astype(np.float32)
        e_channels["E_high90_near_TJ"] = (e_channels["E_high90"] * ndi.maximum_filter(tj, size=15)).astype(np.float32)
        e_channels["E_weighted_near_GB"] = (e_norm * (1.0 - dist_to_mask(gb))).astype(np.float32)

        gmaps = grain_stat_maps(labels, e, valid)
        e_channels.update(gmaps)
        e_channels["neighbor_grain_E_diff"] = neighbor_grain_ediff_map(labels, gmaps["grain_E_mean"], valid)

        # source type 让模型区分 DAMASK E 和 surrogate pred E
        e_channels["source_type"] = np.full(shape, float(source_type_value), np.float32)

        x_names = list(channel_names)
        x_arrays = list(arrays)
        for name, arr in e_channels.items():
            x_names.append("ca__" + name)
            x_arrays.append(np.asarray(arr, np.float32))

        x = np.stack(x_arrays, axis=0).astype(np.float32)
        x_path = out_case_dir / f"x_{source_name}.npz"
        save_npyz(x_path, x=x)
        (out_case_dir / f"x_{source_name}_channels.txt").write_text("\n".join(x_names) + "\n", encoding="utf-8")
        write_json(out_case_dir / f"x_{source_name}_meta.json", {
            "key": key,
            "source_name": source_name,
            "source_type_value": source_type_value,
            "e_path": str(e_path),
            "labels_path": str(labels_path),
            "clean_step": str(clean_step),
            "n_channels": len(x_names),
            "shape": list(shape),
            "base_channels": base_channels,
            "missing_base": missing_base,
        })
        outputs.append({
            "source_name": source_name,
            "x_path": x_path,
            "x_channels_path": out_case_dir / f"x_{source_name}_channels.txt",
            "n_channels": len(x_names),
            "e_path": e_path,
        })

    return outputs


# -----------------------
# Target 构建
# -----------------------
def frame_actual_fraction(frame_dir: Path) -> float | None:
    meta = read_json(frame_dir / "frame_meta.json", {})
    if "actual_fraction" in meta:
        try:
            return float(meta["actual_fraction"])
        except Exception:
            pass
    m = re.search(r"actual([0-9.]+)", frame_dir.name)
    if m:
        try:
            return float(m.group(1))
        except Exception:
            return None
    return None


def load_frame_rows(ca_dir: Path) -> list[dict[str, Any]]:
    frames_root = ca_dir / "frames"
    rows = []
    if not frames_root.is_dir():
        return rows
    for fd in sorted([p for p in frames_root.iterdir() if p.is_dir()], key=sort_key_path):
        fs = fd / "frame_state.npz"
        if not fs.exists():
            continue
        actual = frame_actual_fraction(fd)
        if actual is None:
            continue
        rows.append({"frame_dir": fd, "frame_state": fs, "actual_fraction": float(actual)})
    return rows


def select_frames(rows: list[dict[str, Any]], targets: list[float], max_err: float, use_all: bool) -> list[dict[str, Any]]:
    if use_all:
        out = []
        for r in rows:
            rr = dict(r)
            rr["target_fraction"] = float(r["actual_fraction"])
            rr["abs_error"] = 0.0
            out.append(rr)
        return out

    selected = []
    used = set()
    for t in targets:
        if not rows:
            continue
        best_i, best = min(enumerate(rows), key=lambda ir: abs(ir[1]["actual_fraction"] - t))
        err = abs(float(best["actual_fraction"]) - float(t))
        if err <= max_err and best_i not in used:
            rr = dict(best)
            rr["target_fraction"] = float(t)
            rr["abs_error"] = float(err)
            selected.append(rr)
            used.add(best_i)
    return selected


def build_y_for_frame(key: str, frame_row: dict[str, Any], labels_shape: tuple[int, int], out_dir: Path) -> dict[str, Any]:
    fs = Path(frame_row["frame_state"])
    data = np.load(fs)

    # compact 里通常包含：N_SRX_FRACTION, srx_mask, original_gb_mask, N_SRX, N_GRAIN, N_PT_GB,
    # srx_interface_mask, recrystallized_gb_mask
    if "srx_mask" in data:
        srx = data["srx_mask"].astype(np.uint8)
    elif "N_SRX_FRACTION" in data:
        srx = (data["N_SRX_FRACTION"].astype(np.float32) > 0.5).astype(np.uint8)
    elif "N_SRX" in data:
        srx = (data["N_SRX"] > 0).astype(np.uint8)
    else:
        raise FileNotFoundError(f"{fs} has no srx target")

    srx = ensure_shape(srx, labels_shape, order=0, name="srx").astype(np.uint8)

    if "original_gb_mask" in data:
        orig_gb = ensure_shape(data["original_gb_mask"].astype(np.float32), labels_shape, order=0, name="orig_gb")
    else:
        orig_gb = np.zeros(labels_shape, np.float32)

    if "recrystallized_gb_mask" in data:
        recr_gb = ensure_shape(data["recrystallized_gb_mask"].astype(np.float32), labels_shape, order=0, name="recr_gb")
    elif "N_GRAIN" in data:
        ngrain = ensure_shape(data["N_GRAIN"], labels_shape, order=0, name="N_GRAIN")
        recr_gb = boundary_from_labels(ngrain, srx > 0)
    else:
        recr_gb = np.zeros(labels_shape, np.float32)

    if "srx_interface_mask" in data:
        srx_interface = ensure_shape(data["srx_interface_mask"].astype(np.float32), labels_shape, order=0, name="srx_interface")
    else:
        srx_interface = binary_edge(srx)

    # 最终边界：未再结晶区域保留原始晶界 + SRX 内部新晶界 + SRX/未SRX界面
    final_gb = (((orig_gb > 0.5) & (srx == 0)) | (recr_gb > 0.5) | (srx_interface > 0.5)).astype(np.uint8)
    new_gb = ((final_gb > 0) & ~(orig_gb > 0.5)).astype(np.uint8)
    erase_gb = ((orig_gb > 0.5) & ~(final_gb > 0)).astype(np.uint8)

    target_name = f"fraction_{frame_row['target_fraction']:.3f}"
    target_dir = out_dir / "targets" / target_name
    target_dir.mkdir(parents=True, exist_ok=True)

    y_path = target_dir / "y.npz"
    save_npyz(
        y_path,
        y_srx=srx.astype(np.uint8),
        y_final_gb=final_gb.astype(np.uint8),
        y_new_gb=new_gb.astype(np.uint8),
        y_erase_gb=erase_gb.astype(np.uint8),
        y_recrystallized_gb=(recr_gb > 0.5).astype(np.uint8),
        y_srx_interface=(srx_interface > 0.5).astype(np.uint8),
        original_gb=(orig_gb > 0.5).astype(np.uint8),
    )
    meta = {
        "key": key,
        "target_fraction": float(frame_row["target_fraction"]),
        "actual_fraction": float(frame_row["actual_fraction"]),
        "abs_error": float(frame_row.get("abs_error", 0.0)),
        "source_frame_dir": str(frame_row["frame_dir"]),
        "source_frame_state": str(fs),
        "y_path": str(y_path),
        "contains": ["y_srx", "y_final_gb", "y_new_gb", "y_erase_gb", "y_recrystallized_gb", "y_srx_interface", "original_gb"],
    }
    write_json(target_dir / "meta.json", meta)
    return {"target_dir": target_dir, "y_path": y_path, **meta}


# -----------------------
# 主流程
# -----------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ca-root", required=True, type=Path, help="例如 D:\\ca_compact\\proxy_raw_ca_f0025_parallel")
    p.add_argument("--damask-root", required=True, type=Path, help="例如 D:\\damask_output")
    p.add_argument("--clean-root", required=True, type=Path, help="例如 D:\\code\\CA\\data_clean")
    p.add_argument("--pred-root", default=None, type=Path, help="可选：第二部分 surrogate 输出根目录，内部有 pred_log10.npy")
    p.add_argument("--out-root", required=True, type=Path)

    p.add_argument("--target-fractions", nargs="*", type=float, default=[0.05, 0.10, 0.20, 0.40, 0.60, 0.80, 0.99])
    p.add_argument("--use-all-frames", action="store_true")
    p.add_argument("--max-fraction-error", type=float, default=0.035)

    p.add_argument("--include-pred", action="store_true", help="如果找到 pred_log10.npy，则额外生成 x_pred.npz")
    p.add_argument("--allow-missing-base", action="store_true", help="缺失 allfast 通道时用 0 填充；默认直接跳过该 case")
    p.add_argument("--val-ratio", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    out_root = args.out_root
    out_root.mkdir(parents=True, exist_ok=True)

    ca_index = collect_case_dirs(args.ca_root, "ca")
    damask_index = collect_case_dirs(args.damask_root, "damask")
    clean_index = collect_case_dirs(args.clean_root, "clean")
    pred_index = collect_case_dirs(args.pred_root, "pred") if args.pred_root else {}

    keys = sorted(ca_index.keys(), key=lambda s: [int(x) for x in re.findall(r"\d+", s)] or [0])

    match_rows = []
    jobs = []
    for k in keys:
        ca_dir, ca_status = pick_one(ca_index.get(k), k)
        damask_dir, damask_status = pick_one(damask_index.get(k), k)
        clean_dir, clean_status = pick_one(clean_index.get(k), k)
        pred_dir, pred_status = pick_one(pred_index.get(k), k) if args.pred_root else (None, "not_requested")

        ok = ca_dir is not None and damask_dir is not None and clean_dir is not None
        row = {
            "key": k,
            "ok": int(ok),
            "ca_status": ca_status,
            "damask_status": damask_status,
            "clean_status": clean_status,
            "pred_status": pred_status,
            "ca_dir": str(ca_dir) if ca_dir else "",
            "damask_dir": str(damask_dir) if damask_dir else "",
            "clean_dir": str(clean_dir) if clean_dir else "",
            "pred_dir": str(pred_dir) if pred_dir else "",
        }
        match_rows.append(row)
        if ok:
            jobs.append((k, ca_dir, damask_dir, clean_dir, pred_dir))

    save_csv(out_root / "match_report.csv", match_rows)

    print("[INDEX]")
    print(f"  CA cases     : {len(ca_index)}")
    print(f"  DAMASK cases : {len(damask_index)}")
    print(f"  clean cases  : {len(clean_index)}")
    print(f"  matched jobs : {len(jobs)}")
    print(f"  match_report : {out_root / 'match_report.csv'}")

    if args.dry_run:
        print("[DRY-RUN] 只生成 match_report.csv，不构建训练数据。")
        return

    if args.limit is not None:
        jobs = jobs[: int(args.limit)]

    if args.force and (out_root / "cases").exists():
        # 不直接删除 out_root，避免误删 match_report
        shutil.rmtree(out_root / "cases")

    # case-level split
    rng = np.random.default_rng(int(args.seed))
    job_keys = [j[0] for j in jobs]
    perm = list(job_keys)
    rng.shuffle(perm)
    n_val = max(1, int(round(len(perm) * float(args.val_ratio)))) if len(perm) >= 2 else 0
    val_keys = set(perm[:n_val])
    train_keys = set(perm[n_val:])

    (out_root / "split_train.txt").write_text("\n".join(sorted(train_keys)) + "\n", encoding="utf-8")
    (out_root / "split_val.txt").write_text("\n".join(sorted(val_keys)) + "\n", encoding="utf-8")

    manifest_rows = []
    failed = []

    for i, (key, ca_dir, damask_dir, clean_dir, pred_dir) in enumerate(jobs, 1):
        print(f"\n[CASE {i}/{len(jobs)}] {key}")
        out_case = out_root / "cases" / key
        out_case.mkdir(parents=True, exist_ok=True)

        try:
            clean_step = find_clean_step_dir(clean_dir)
            labels_path = find_labels(ca_dir, damask_dir, clean_step)
            labels = load_npy(labels_path, dtype=np.int64)
            shape = labels.shape

            x_infos = build_x_case(key, ca_dir, damask_dir, clean_dir, pred_dir, out_case, args)

            frame_rows = load_frame_rows(ca_dir)
            selected = select_frames(frame_rows, args.target_fractions, args.max_fraction_error, args.use_all_frames)
            if not selected:
                raise RuntimeError(f"no selected frames. n_frames={len(frame_rows)}")

            y_infos = []
            for fr in selected:
                y_infos.append(build_y_for_frame(key, fr, shape, out_case))

            write_json(out_case / "case_info.json", {
                "key": key,
                "split": "val" if key in val_keys else "train",
                "ca_dir": str(ca_dir),
                "damask_dir": str(damask_dir),
                "clean_dir": str(clean_dir),
                "pred_dir": str(pred_dir) if pred_dir else None,
                "labels_path": str(labels_path),
                "shape": list(shape),
                "n_x_versions": len(x_infos),
                "n_selected_frames": len(y_infos),
            })

            for xi in x_infos:
                for yi in y_infos:
                    manifest_rows.append({
                        "key": key,
                        "split": "val" if key in val_keys else "train",
                        "source_name": xi["source_name"],
                        "target_fraction": yi["target_fraction"],
                        "actual_fraction": yi["actual_fraction"],
                        "abs_error": yi["abs_error"],
                        "x_path": rel(xi["x_path"], out_root),
                        "x_channels_path": rel(xi["x_channels_path"], out_root),
                        "y_path": rel(yi["y_path"], out_root),
                        "target_dir": rel(yi["target_dir"], out_root),
                        "ca_dir": str(ca_dir),
                        "damask_dir": str(damask_dir),
                        "clean_dir": str(clean_dir),
                        "e_path": str(xi["e_path"]),
                        "n_channels": xi["n_channels"],
                    })

            print(f"  [OK] x_versions={len(x_infos)} frames={len(y_infos)} rows+={len(x_infos)*len(y_infos)}")

        except Exception as e:
            print(f"  [FAIL] {type(e).__name__}: {e}")
            failed.append({
                "key": key,
                "error_type": type(e).__name__,
                "error": str(e),
                "ca_dir": str(ca_dir),
                "damask_dir": str(damask_dir),
                "clean_dir": str(clean_dir),
            })

    save_csv(out_root / "manifest.csv", manifest_rows)
    save_csv(out_root / "failed_cases.csv", failed)

    # channel manifest：取第一条 x channel 作为参考
    ch_ref = None
    if manifest_rows:
        ch_path = out_root / manifest_rows[0]["x_channels_path"]
        if ch_path.exists():
            ch_ref = [x.strip() for x in ch_path.read_text(encoding="utf-8").splitlines() if x.strip()]

    write_json(out_root / "channel_manifest.json", {
        "n_channels": len(ch_ref) if ch_ref else None,
        "channels": ch_ref,
        "note": "x npz contains array x with shape (C,H,W). Channel names are stored in x_*_channels.txt.",
    })

    report = {
        "ca_root": str(args.ca_root),
        "damask_root": str(args.damask_root),
        "clean_root": str(args.clean_root),
        "pred_root": str(args.pred_root) if args.pred_root else None,
        "out_root": str(out_root),
        "n_ca_keys": len(ca_index),
        "n_matched_jobs": len(jobs),
        "n_manifest_rows": len(manifest_rows),
        "n_failed": len(failed),
        "target_fractions": args.target_fractions,
        "use_all_frames": bool(args.use_all_frames),
        "max_fraction_error": float(args.max_fraction_error),
        "include_pred": bool(args.include_pred),
        "val_ratio": float(args.val_ratio),
        "seed": int(args.seed),
    }
    write_json(out_root / "build_report.json", report)

    print("\n[DONE]")
    print(f"manifest:     {out_root / 'manifest.csv'}")
    print(f"match_report: {out_root / 'match_report.csv'}")
    print(f"failed_cases: {out_root / 'failed_cases.csv'}")
    print(f"rows: {len(manifest_rows)}, failed: {len(failed)}")


if __name__ == "__main__":
    main()
