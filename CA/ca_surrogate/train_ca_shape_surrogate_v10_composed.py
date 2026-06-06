#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
train_ca_shape_surrogate_v10_composed.py

V10：组合式残差 CA shape surrogate

目标：
    不再让模型直接自由预测 final boundary，而是按物理逻辑组合：
        final_prob = pre_GB * (1 - erase_prob) + new_prob 的概率并集形式

模型输出：
    new_logit   : 新生成晶界概率
    erase_logit : 原始晶界被擦除概率
    srx_logit   : SRX 区域概率

组合：
    keep_prob  = pre_gb_soft * (1 - erase_prob)
    final_prob = 1 - (1 - keep_prob) * (1 - new_prob)

输入：
    base 多通道特征 + 4 个 runtime 通道：
        fraction, temperature_norm, pre_gb, 1 - pre_gb

本脚本尽量兼容 v9 数据集：
    --manifest D:\ca_dataset\ca_shape_v9_multichannel\manifest.csv
    --data-root D:\ca_dataset\ca_shape_v9_multichannel

但由于你本地 manifest 字段可能命名不统一，本脚本做了较多自动解析。
如果解析失败，先运行：
    python train_ca_shape_surrogate_v10_composed.py --manifest ... --data-root ... --inspect-only

推荐训练命令见 README_v10.md。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# ----------------------------
# utils
# ----------------------------

IMG_EXT = {".npy", ".npz"}


def set_seed(seed: int = 2026) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def as_float(x: Any, default: float = 0.0) -> float:
    try:
        if pd.isna(x):
            return default
        return float(x)
    except Exception:
        return default


def is_blank(x: Any) -> bool:
    if x is None:
        return True
    try:
        if pd.isna(x):
            return True
    except Exception:
        pass
    return str(x).strip() == ""


def norm_path(p: Any, data_root: Path, case_dir: Optional[Path] = None) -> Optional[Path]:
    if is_blank(p):
        return None
    s = str(p).strip().strip('"').strip("'")
    pp = Path(s)
    if pp.is_absolute():
        return pp
    if case_dir is not None and (case_dir / pp).exists():
        return case_dir / pp
    return data_root / pp


def first_existing(paths: Iterable[Optional[Path]]) -> Optional[Path]:
    for p in paths:
        if p is not None and p.exists():
            return p
    return None


def col_value(row: pd.Series, names: Sequence[str]) -> Any:
    lower = {str(c).lower(): c for c in row.index}
    for n in names:
        c = lower.get(n.lower())
        if c is not None:
            v = row[c]
            if not is_blank(v):
                return v
    return None


def safe_key_from_name(name: str) -> str:
    # 匹配 RGMaskXX_X_X，便于跨文件夹配对
    import re
    m = re.search(r"(RGMask\d+_\d+_\d+)", name)
    if m:
        return m.group(1)
    return Path(name).stem


def ensure_3d_chw(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.ndim == 2:
        arr = arr[None, ...]
    elif arr.ndim == 3:
        # 如果是 HWC，转 CHW
        if arr.shape[0] > 16 and arr.shape[-1] <= 256 and arr.shape[-1] < arr.shape[0]:
            arr = np.transpose(arr, (2, 0, 1))
    else:
        raise ValueError(f"feature array must be 2D/3D, got shape={arr.shape}")
    return arr.astype(np.float32, copy=False)


def parse_channel_names_file(path: Optional[Path]) -> Optional[List[str]]:
    if path is None or not Path(path).exists():
        return None
    p = Path(path)
    try:
        if p.suffix.lower() == ".json":
            obj = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(obj, dict):
                for k in ["channel_names", "channels", "names"]:
                    if k in obj and isinstance(obj[k], list):
                        return [str(v) for v in obj[k]]
            if isinstance(obj, list):
                return [str(v) for v in obj]
        txt = p.read_text(encoding="utf-8", errors="ignore").strip()
        if not txt:
            return None
        if "\n" in txt:
            vals = []
            for line in txt.splitlines():
                line = line.strip()
                if not line:
                    continue
                parts = [v.strip() for v in re.split(r"[,\t ]+", line) if v.strip()]
                vals.append(parts[-1] if parts else line)
            return vals
        return [v.strip() for v in txt.split(",") if v.strip()]
    except Exception:
        return None


def load_feature_file(path: Path, channel_names_path: Optional[Path] = None) -> Tuple[np.ndarray, List[str]]:
    """读取 .npy / .npz / 文件夹中的多通道特征。

    v9 manifest 常见格式：
        x_path = cases/<key>/x_damask.npz
        x_channels_path = cases/<key>/x_channels.json/txt
    因此这里会额外读取 x_channels_path，保证能从 x 中找到 GB_mask。
    """
    path = Path(path)
    external_names = parse_channel_names_file(channel_names_path)

    if path.is_dir():
        names = []
        arrs = []
        bad_tokens = [
            "target", "final", "gt_", "pred_final", "closed", "prob",
            "n_srx", "n_grain", "ca_", "frame", "debug", "vis",
            "mask_srx", "srx_target", "new_target", "erase_target",
        ]
        files = sorted([p for p in path.rglob("*.npy") if p.is_file()])
        for p in files:
            low = p.name.lower()
            if any(t in low for t in bad_tokens):
                continue
            try:
                a = np.load(p)
                if a.ndim == 2:
                    arrs.append(a.astype(np.float32, copy=False))
                    names.append(p.stem)
            except Exception:
                continue
        if not arrs:
            raise FileNotFoundError(f"no usable 2D .npy feature channels under: {path}")
        if external_names and len(external_names) == len(arrs):
            names = external_names
        return np.stack(arrs, axis=0), names

    if path.suffix.lower() == ".npy":
        arr = ensure_3d_chw(np.load(path))
        names = [f"ch_{i:03d}" for i in range(arr.shape[0])]
        if external_names and len(external_names) == arr.shape[0]:
            names = external_names
        return arr, names

    if path.suffix.lower() == ".npz":
        z = np.load(path, allow_pickle=True)
        keys = list(z.keys())
        for k in ["x", "X", "base", "features", "arr_0", "input"]:
            if k in z:
                arr = ensure_3d_chw(z[k])
                names = [f"ch_{i:03d}" for i in range(arr.shape[0])]
                if "channel_names" in z:
                    try:
                        raw = z["channel_names"].tolist()
                        names = [str(v) for v in raw]
                    except Exception:
                        pass
                if external_names and len(external_names) == arr.shape[0]:
                    names = external_names
                return arr, names

        arrs, names = [], []
        for k in sorted(keys):
            a = z[k]
            if isinstance(a, np.ndarray) and a.ndim == 2:
                arrs.append(a.astype(np.float32, copy=False))
                names.append(k)
        if not arrs:
            raise ValueError(f"npz has no x/features/arr_0 or 2D arrays: {path}")
        if external_names and len(external_names) == len(arrs):
            names = external_names
        return np.stack(arrs, axis=0), names

    raise ValueError(f"unsupported feature path: {path}")


def boundary_from_labels(labels: np.ndarray) -> np.ndarray:
    lab = np.asarray(labels)
    if lab.ndim != 2:
        raise ValueError(f"labels must be 2D, got {lab.shape}")
    b = np.zeros(lab.shape, dtype=bool)
    b[:-1, :] |= lab[:-1, :] != lab[1:, :]
    b[1:, :] |= lab[:-1, :] != lab[1:, :]
    b[:, :-1] |= lab[:, :-1] != lab[:, 1:]
    b[:, 1:] |= lab[:, :-1] != lab[:, 1:]
    # 0 通常是无效区；但 web labels 中也可能没有无效区
    return b.astype(np.float32)


def binary_from_array(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr)
    if a.ndim == 3:
        a = np.squeeze(a)
    if a.ndim != 2:
        raise ValueError(f"target must be 2D, got {a.shape}")

    # 如果不是二值，默认认为是 label 图，转 boundary
    finite = a[np.isfinite(a)]
    if finite.size == 0:
        return np.zeros(a.shape, dtype=np.float32)
    uniq = np.unique(finite[: min(finite.size, 200000)])
    if len(uniq) > 8 or finite.max() > 1.5 or finite.min() < -0.1:
        return boundary_from_labels(a)

    return (a > 0.5).astype(np.float32)


def resize_chw_and_masks(x: np.ndarray, masks: List[np.ndarray], size: Optional[int]) -> Tuple[np.ndarray, List[np.ndarray]]:
    if size is None or size <= 0:
        return x, masks
    h, w = x.shape[-2:]
    if h == size and w == size:
        return x, masks
    try:
        import cv2
    except Exception as e:
        raise RuntimeError("Need opencv-python for resizing. Install: pip install opencv-python") from e

    xr = np.stack(
        [cv2.resize(x[c], (size, size), interpolation=cv2.INTER_LINEAR) for c in range(x.shape[0])],
        axis=0,
    ).astype(np.float32)
    mr = [
        cv2.resize(m.astype(np.float32), (size, size), interpolation=cv2.INTER_NEAREST).astype(np.float32)
        for m in masks
    ]
    return xr, mr


def pad_to_size_2d(a: np.ndarray, size: int, value: float = 0.0) -> np.ndarray:
    h, w = a.shape[-2:]
    ph = max(0, size - h)
    pw = max(0, size - w)
    if ph == 0 and pw == 0:
        return a
    if a.ndim == 2:
        return np.pad(a, ((0, ph), (0, pw)), constant_values=value)
    if a.ndim == 3:
        return np.pad(a, ((0, 0), (0, ph), (0, pw)), constant_values=value)
    raise ValueError(a.shape)


def crop_arrays(x: np.ndarray, masks: List[np.ndarray], crop: int, train: bool) -> Tuple[np.ndarray, List[np.ndarray]]:
    if crop <= 0:
        return x, masks
    x = pad_to_size_2d(x, crop, 0.0)
    masks = [pad_to_size_2d(m, crop, 0.0) for m in masks]
    h, w = x.shape[-2:]
    if h == crop and w == crop:
        return x, masks

    if train:
        y0 = random.randint(0, h - crop)
        x0 = random.randint(0, w - crop)
    else:
        y0 = (h - crop) // 2
        x0 = (w - crop) // 2

    x = x[:, y0:y0 + crop, x0:x0 + crop]
    masks = [m[y0:y0 + crop, x0:x0 + crop] for m in masks]
    return x, masks


# ----------------------------
# row resolver
# ----------------------------

FEATURE_COLS = [
    "x_path", "x_base", "base_path", "feature_path", "features_path", "allfast_path",
    "channels_path", "input_path", "npz_path", "cache_path",
]
PRE_GB_COLS = [
    "pre_gb", "pre_gb_path", "gb_path", "gb_mask", "gb_mask_path", "GB_mask", "GB_mask_path",
    "initial_gb", "initial_gb_path",
]
LABEL_COLS = ["labels", "labels_path", "label_path", "labels_npy"]
FINAL_COLS = [
    "final_gb", "final_gb_path", "target", "target_path", "target_final", "target_final_path",
    "gt_final", "gt_final_path", "final_boundary", "final_boundary_path", "y_final", "y_final_path", "y_path",
    "ca_final_gb", "ca_final_gb_path",
]
SRX_COLS = [
    "srx", "srx_path", "target_srx", "target_srx_path", "srx_mask", "srx_mask_path",
    "y_srx", "y_srx_path", "y_path", "n_srx", "n_srx_path", "N_SRX", "N_SRX_path",
]
CASE_COLS = ["case", "case_id", "case_key", "name", "sample", "sample_id", "folder", "case_name"]
CASE_DIR_COLS = ["case_dir", "case_path", "sample_dir", "root", "dir", "cache_dir", "frame_dir"]
CHANNEL_COLS = ["x_channels_path", "channel_names_path", "channels_path", "x_channel_names"]
TARGET_PACK_COLS = ["y_path", "target_path", "y_npz", "target_npz"]
FRAC_COLS = ["fraction", "frac", "f", "target_fraction", "ca_fraction", "srx_fraction"]
TEMP_COLS = ["temperature", "temp", "T", "temperature_C"]


def resolve_case_name(row: pd.Series) -> str:
    v = col_value(row, CASE_COLS)
    if v is not None:
        return str(v)
    for c in row.index:
        v = row[c]
        if not is_blank(v) and "RGMask" in str(v):
            return safe_key_from_name(str(v))
    return f"row_{int(getattr(row, 'name', 0)):06d}"


def resolve_case_dir(row: pd.Series, data_root: Path) -> Optional[Path]:
    v = col_value(row, CASE_DIR_COLS)
    if v is not None:
        p = norm_path(v, data_root)
        if p and p.exists():
            return p

    case = resolve_case_name(row)
    candidates = [
        data_root / case,
        data_root / safe_key_from_name(case),
        data_root / "cases" / case,
        data_root / "cache" / case,
        data_root / "fastcache" / case,
        data_root / "samples" / case,
    ]
    return first_existing(candidates)


def resolve_path_from_cols(row: pd.Series, data_root: Path, case_dir: Optional[Path], cols: Sequence[str]) -> Optional[Path]:
    v = col_value(row, cols)
    if v is not None:
        p = norm_path(v, data_root, case_dir)
        if p and p.exists():
            return p
        # manifest 有时记录相对 source folder 的路径，但文件被移动到了 data_root
        p2 = data_root / Path(str(v)).name
        if p2.exists():
            return p2
    return None


def resolve_channel_names_path(row: pd.Series, data_root: Path, case_dir: Optional[Path]) -> Optional[Path]:
    return resolve_path_from_cols(row, data_root, case_dir, CHANNEL_COLS)


def resolve_target_pack_path(row: pd.Series, data_root: Path, case_dir: Optional[Path]) -> Optional[Path]:
    return resolve_path_from_cols(row, data_root, case_dir, TARGET_PACK_COLS)


def _array_to_2d(a: np.ndarray, fallback_index: int = 0) -> Optional[np.ndarray]:
    a = np.asarray(a)
    if a.ndim == 2:
        return a
    if a.ndim == 3:
        if a.shape[0] <= 16:  # CHW
            idx = min(max(0, fallback_index), a.shape[0] - 1)
            return a[idx]
        if a.shape[-1] <= 16:  # HWC
            idx = min(max(0, fallback_index), a.shape[-1] - 1)
            return a[..., idx]
        if 1 in a.shape:
            return np.squeeze(a)
    return None


def load_target_array(path: Path, kind: str) -> np.ndarray:
    """从 y_path / target npy / target npz 中读取 final 或 srx。"""
    path = Path(path)
    kind = kind.lower()
    if kind == "final":
        key_words = ["final", "final_gb", "target_final", "y_final", "gt_final",
                     "boundary_final", "final_boundary", "gb_final", "closed", "boundary"]
        fallback_index = 0
    elif kind == "srx":
        key_words = ["srx", "srx_mask", "target_srx", "y_srx", "n_srx", "N_SRX", "rx"]
        fallback_index = 1
    else:
        raise ValueError(kind)

    if path.suffix.lower() == ".npz":
        z = np.load(path, allow_pickle=True)
        keys = list(z.keys())
        lowmap = {k.lower(): k for k in keys}
        for kw in key_words:
            if kw.lower() in lowmap:
                a = _array_to_2d(z[lowmap[kw.lower()]], fallback_index=0)
                if a is not None:
                    return a
        for k in keys:
            lk = k.lower()
            if any(kw.lower() in lk for kw in key_words):
                a = _array_to_2d(z[k], fallback_index=0)
                if a is not None:
                    return a
        for k in ["y", "Y", "target", "targets", "arr_0"]:
            if k in z:
                a = _array_to_2d(z[k], fallback_index=fallback_index)
                if a is not None:
                    return a
        arrs = []
        for k in keys:
            a = _array_to_2d(z[k], fallback_index=0)
            if a is not None and np.asarray(a).ndim == 2:
                arrs.append((k, a))
        if arrs:
            idx = min(fallback_index, len(arrs) - 1)
            return arrs[idx][1]
        raise KeyError(f"cannot find {kind} target in {path}; keys={keys}")

    if path.suffix.lower() == ".npy":
        a = np.load(path)
        b = _array_to_2d(a, fallback_index=fallback_index)
        if b is None:
            raise ValueError(f"cannot convert {kind} target to 2D from {path}, shape={getattr(a, 'shape', None)}")
        return b

    raise ValueError(f"unsupported target path: {path}")


def is_binary_like(a: np.ndarray) -> bool:
    a = np.asarray(a)
    finite = a[np.isfinite(a)]
    if finite.size == 0:
        return False
    mn, mx = float(np.nanmin(finite)), float(np.nanmax(finite))
    if mn < -0.1 or mx > 1.1:
        return False
    vals = np.unique(finite[: min(finite.size, 100000)])
    return len(vals) <= 8


def derive_pre_gb_from_features(x_base: np.ndarray, names: Sequence[str]) -> Optional[np.ndarray]:
    lowers = [str(n).lower() for n in names]
    exact_names = {"gb_mask", "gb", "pre_gb", "initial_gb", "boundary", "boundary_mask"}
    for i, n in enumerate(lowers):
        if n in exact_names or n.endswith("/gb_mask") or n.endswith("\\gb_mask"):
            a = x_base[i]
            return (a > 0.5).astype(np.float32) if is_binary_like(a) else (a > np.nanmean(a)).astype(np.float32)
    for i, n in enumerate(lowers):
        if "gb_mask" in n or "pre_gb" in n or "boundary_mask" in n:
            a = x_base[i]
            return (a > 0.5).astype(np.float32) if is_binary_like(a) else (a > np.nanmean(a)).astype(np.float32)
    # 你前面定义的 41 通道中，第 4 个通常是 GB_mask
    if x_base.shape[0] > 3 and is_binary_like(x_base[3]):
        return (x_base[3] > 0.5).astype(np.float32)
    return None


def search_case_file(case_dir: Optional[Path], names: Sequence[str]) -> Optional[Path]:
    if case_dir is None or not case_dir.exists():
        return None
    exact = []
    for n in names:
        exact.extend([
            case_dir / n,
            case_dir / "features" / n,
            case_dir / "targets" / n,
            case_dir / "proxy_targets" / "final_increment" / n,
            case_dir / "damask_input" / n,
            case_dir / "pipeline_output" / n,
        ])
    p = first_existing(exact)
    if p:
        return p

    lows = [n.lower() for n in names]
    for q in case_dir.rglob("*"):
        if q.is_file() and q.suffix.lower() in IMG_EXT:
            low = q.name.lower()
            if any(n.lower() == low for n in lows):
                return q
    return None


def resolve_feature_path(row: pd.Series, data_root: Path, case_dir: Optional[Path]) -> Optional[Path]:
    p = resolve_path_from_cols(row, data_root, case_dir, FEATURE_COLS)
    if p:
        return p
    return search_case_file(case_dir, [
        "x_base.npy", "x.npy", "features.npy", "allfast.npy", "input.npy",
        "x_base.npz", "features.npz", "allfast.npz", "useful_fast_channels.npz",
    ])


def resolve_pre_gb_path(row: pd.Series, data_root: Path, case_dir: Optional[Path]) -> Optional[Path]:
    p = resolve_path_from_cols(row, data_root, case_dir, PRE_GB_COLS)
    if p:
        return p
    return search_case_file(case_dir, ["pre_gb.npy", "GB_mask.npy", "gb_mask.npy", "initial_gb.npy"])


def resolve_labels_path(row: pd.Series, data_root: Path, case_dir: Optional[Path]) -> Optional[Path]:
    p = resolve_path_from_cols(row, data_root, case_dir, LABEL_COLS)
    if p:
        return p
    return search_case_file(case_dir, ["labels.npy"])


def resolve_final_path(row: pd.Series, data_root: Path, case_dir: Optional[Path]) -> Optional[Path]:
    p = resolve_path_from_cols(row, data_root, case_dir, FINAL_COLS)
    if p:
        return p
    return search_case_file(case_dir, [
        "final_gb.npy", "gt_final.npy", "target_final.npy", "final_boundary.npy",
        "y_final.npy", "boundary_final.npy", "ca_final_gb.npy", "N_GRAIN.npy",
    ])


def resolve_srx_path(row: pd.Series, data_root: Path, case_dir: Optional[Path]) -> Optional[Path]:
    p = resolve_path_from_cols(row, data_root, case_dir, SRX_COLS)
    if p:
        return p
    return search_case_file(case_dir, ["srx.npy", "target_srx.npy", "srx_mask.npy", "y_srx.npy", "N_SRX.npy"])


def resolve_fraction(row: pd.Series) -> float:
    v = col_value(row, FRAC_COLS)
    if v is not None:
        return as_float(v, 0.0)

    # 从路径或名称中匹配 f0.25 / fraction_0.25
    import re
    text = " ".join(str(row[c]) for c in row.index if not is_blank(row[c]))
    for pat in [r"fraction[_\-]?([01](?:\.\d+)?)", r"\bf[_\-]?([01](?:\.\d+)?)\b"]:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            return float(m.group(1))
    return 0.0


def resolve_temperature(row: pd.Series, default_temp: float) -> float:
    v = col_value(row, TEMP_COLS)
    return as_float(v, default_temp)


# ----------------------------
# dataset
# ----------------------------

class CAShapeV10Dataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        data_root: Path,
        split: str,
        mean: Optional[np.ndarray] = None,
        std: Optional[np.ndarray] = None,
        crop_size: int = 256,
        target_size: int = 0,
        default_temp: float = 1300.0,
        max_base_channels: int = 0,
        strict: bool = False,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.data_root = Path(data_root)
        self.split = split
        self.train = split == "train"
        self.mean = mean
        self.std = std
        self.crop_size = int(crop_size)
        self.target_size = int(target_size)
        self.default_temp = float(default_temp)
        self.max_base_channels = int(max_base_channels)
        self.strict = strict

        self._feature_names: Optional[List[str]] = None
        self._checked: List[Dict[str, Any]] = []

    @property
    def feature_names(self) -> List[str]:
        return self._feature_names or []

    def __len__(self) -> int:
        return len(self.df)

    def _load_one(self, idx: int) -> Dict[str, Any]:
        row = self.df.iloc[idx]
        case = resolve_case_name(row)
        case_dir = resolve_case_dir(row, self.data_root)

        feature_path = resolve_feature_path(row, self.data_root, case_dir)
        if feature_path is None:
            raise FileNotFoundError(f"[{case}] feature path not found. Use --inspect-only to check manifest columns.")

        x_base, names = load_feature_file(feature_path, resolve_channel_names_path(row, self.data_root, case_dir))
        if self.max_base_channels > 0:
            x_base = x_base[: self.max_base_channels]
            names = names[: self.max_base_channels]
        if self._feature_names is None:
            self._feature_names = list(names)

        target_pack_path = resolve_target_pack_path(row, self.data_root, case_dir)

        final_path = resolve_final_path(row, self.data_root, case_dir)
        if final_path is not None:
            try:
                final_gt = binary_from_array(load_target_array(final_path, "final"))
            except Exception:
                final_gt = binary_from_array(np.load(final_path))
        elif target_pack_path is not None:
            final_gt = binary_from_array(load_target_array(target_pack_path, "final"))
        else:
            raise FileNotFoundError(f"[{case}] final target not found. Need y_path or final target file.")

        srx_path = resolve_srx_path(row, self.data_root, case_dir)
        if srx_path is not None:
            try:
                srx_raw = load_target_array(srx_path, "srx")
            except Exception:
                srx_raw = np.load(srx_path)
        elif target_pack_path is not None:
            try:
                srx_raw = load_target_array(target_pack_path, "srx")
            except Exception:
                srx_raw = np.zeros_like(final_gt, dtype=np.float32)
        else:
            srx_raw = np.zeros_like(final_gt, dtype=np.float32)

        srx_gt = np.asarray(srx_raw)
        if srx_gt.ndim == 3:
            srx_gt = np.squeeze(srx_gt)
        if np.nanmax(srx_gt) > 1.5 or np.nanmin(srx_gt) < -0.1:
            srx_gt = (srx_gt > 0).astype(np.float32)
        else:
            srx_gt = (srx_gt > 0.5).astype(np.float32)

        pre_path = resolve_pre_gb_path(row, self.data_root, case_dir)
        labels_path = resolve_labels_path(row, self.data_root, case_dir)
        if pre_path is not None:
            pre_gb = binary_from_array(np.load(pre_path))
        elif labels_path is not None:
            pre_gb = boundary_from_labels(np.load(labels_path))
        else:
            # 兜底：如果特征里有名字叫 GB_mask 的通道
            pre_gb = None
            for i, n in enumerate(names):
                if n.lower() in ["gb_mask", "gb", "pre_gb", "initial_gb"]:
                    pre_gb = (x_base[i] > 0.5).astype(np.float32)
                    break
            if pre_gb is None:
                pre_gb = derive_pre_gb_from_features(x_base, names)
            if pre_gb is None:
                raise FileNotFoundError(f"[{case}] pre_gb/labels not found and cannot derive GB_mask from x_path channels.")

        # 对齐尺寸
        size = self.target_size if self.target_size > 0 else None
        x_base, [pre_gb, final_gt, srx_gt] = resize_chw_and_masks(x_base, [pre_gb, final_gt, srx_gt], size)

        # 归一化 base
        if self.mean is not None and self.std is not None:
            c = min(x_base.shape[0], len(self.mean))
            x_base[:c] = (x_base[:c] - self.mean[:c, None, None]) / (self.std[:c, None, None] + 1e-6)
            if x_base.shape[0] > c:
                # 多出来的通道做局部稳健归一化
                rest = x_base[c:]
                med = np.nanmedian(rest, axis=(1, 2), keepdims=True)
                mad = np.nanmedian(np.abs(rest - med), axis=(1, 2), keepdims=True)
                x_base[c:] = (rest - med) / (1.4826 * mad + 1e-6)

        fraction = float(np.clip(resolve_fraction(row), 0.0, 1.0))
        temp = resolve_temperature(row, self.default_temp)
        temp_norm = (temp - 1300.0) / 300.0

        h, w = pre_gb.shape
        runtime = np.stack([
            np.full((h, w), fraction, dtype=np.float32),
            np.full((h, w), temp_norm, dtype=np.float32),
            pre_gb.astype(np.float32),
            (1.0 - pre_gb).astype(np.float32),
        ], axis=0)

        x = np.concatenate([x_base.astype(np.float32), runtime], axis=0)

        x, [pre_gb, final_gt, srx_gt] = crop_arrays(
            x, [pre_gb, final_gt, srx_gt], self.crop_size, self.train
        )

        return {
            "x": torch.from_numpy(x.astype(np.float32)),
            "pre": torch.from_numpy(pre_gb[None].astype(np.float32)),
            "final": torch.from_numpy(final_gt[None].astype(np.float32)),
            "srx": torch.from_numpy(srx_gt[None].astype(np.float32)),
            "fraction": torch.tensor([fraction], dtype=torch.float32),
            "name": case,
        }

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        try:
            return self._load_one(idx)
        except Exception:
            if self.strict:
                raise
            # 非 strict 模式：随机换一个样本，避免个别坏文件中断整轮训练
            j = random.randint(0, len(self.df) - 1)
            return self._load_one(j)


def compute_channel_stats(
    df: pd.DataFrame,
    data_root: Path,
    max_rows: int = 80,
    max_base_channels: int = 0,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    rows = df.sample(min(len(df), max_rows), random_state=2026) if len(df) > max_rows else df
    sums = None
    sqs = None
    count = 0
    feature_names: List[str] = []
    for _, row in tqdm(rows.iterrows(), total=len(rows), desc="[stats]"):
        try:
            case_dir = resolve_case_dir(row, data_root)
            fp = resolve_feature_path(row, data_root, case_dir)
            if fp is None:
                continue
            x, names = load_feature_file(fp, resolve_channel_names_path(row, data_root, case_dir))
            if max_base_channels > 0:
                x = x[:max_base_channels]
                names = names[:max_base_channels]
            if not feature_names:
                feature_names = list(names)
            c = x.shape[0]
            if sums is None:
                sums = np.zeros(c, dtype=np.float64)
                sqs = np.zeros(c, dtype=np.float64)
            if c != len(sums):
                c2 = min(c, len(sums))
                x = x[:c2]
            finite = np.isfinite(x)
            x = np.where(finite, x, 0.0)
            sums[: x.shape[0]] += x.reshape(x.shape[0], -1).sum(axis=1)
            sqs[: x.shape[0]] += (x.reshape(x.shape[0], -1) ** 2).sum(axis=1)
            count += x.shape[1] * x.shape[2]
        except Exception:
            continue
    if sums is None or count == 0:
        raise RuntimeError("failed to compute stats: no feature file can be loaded.")
    mean = sums / count
    var = np.maximum(sqs / count - mean ** 2, 1e-8)
    std = np.sqrt(var)
    std = np.where(std < 1e-6, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32), feature_names


def split_manifest(df: pd.DataFrame, val_ratio: float, seed: int, source_name: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if source_name and source_name.lower() != "any":
        lower_cols = {str(c).lower(): c for c in df.columns}
        for c_name in ["source", "source_name", "estore_source"]:
            if c_name in lower_cols:
                c = lower_cols[c_name]
                df = df[df[c].astype(str).str.lower() == source_name.lower()].copy()
                break

    lower_cols = {str(c).lower(): c for c in df.columns}
    if "split" in lower_cols:
        c = lower_cols["split"]
        train = df[df[c].astype(str).str.lower().str.contains("train")].copy()
        val = df[df[c].astype(str).str.lower().str.contains("val|test")].copy()
        if len(train) > 0 and len(val) > 0:
            return train, val

    # 按 case 级别划分，避免同一个 case 的不同 fraction 泄漏到 val
    cases = df.apply(resolve_case_name, axis=1).tolist()
    keys = sorted(set(cases))
    rng = random.Random(seed)
    rng.shuffle(keys)
    n_val = max(1, int(round(len(keys) * val_ratio)))
    val_keys = set(keys[:n_val])
    is_val = [c in val_keys for c in cases]
    val = df[is_val].copy()
    train = df[[not v for v in is_val]].copy()
    return train, val


# ----------------------------
# model
# ----------------------------

class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        g1 = min(8, cout)
        g2 = min(8, cout)
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.GroupNorm(g1, cout),
            nn.SiLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.GroupNorm(g2, cout),
        )
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.net(x) + self.skip(x))


class Down(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.block = ResBlock(cin, cout)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        y = self.block(x)
        return y, self.pool(y)


class Up(nn.Module):
    def __init__(self, cin, skip_ch, cout):
        super().__init__()
        self.up = nn.ConvTranspose2d(cin, cout, 2, stride=2)
        self.block = ResBlock(cout + skip_ch, cout)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(torch.cat([x, skip], dim=1))


class V10ComposedUNet(nn.Module):
    def __init__(self, in_ch: int, base_ch: int = 32):
        super().__init__()
        b = base_ch
        self.d1 = Down(in_ch, b)
        self.d2 = Down(b, b * 2)
        self.d3 = Down(b * 2, b * 4)
        self.d4 = Down(b * 4, b * 8)
        self.mid = ResBlock(b * 8, b * 8)
        self.u3 = Up(b * 8, b * 8, b * 4)
        self.u2 = Up(b * 4, b * 4, b * 2)
        self.u1 = Up(b * 2, b * 2, b)
        self.u0 = Up(b, b, b)
        self.head = nn.Sequential(
            nn.Conv2d(b, b, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(b, 3, 1),
        )

    def forward(self, x, pre_gb):
        s1, x = self.d1(x)
        s2, x = self.d2(x)
        s3, x = self.d3(x)
        s4, x = self.d4(x)
        x = self.mid(x)
        x = self.u3(x, s4)
        x = self.u2(x, s3)
        x = self.u1(x, s2)
        x = self.u0(x, s1)
        logits = self.head(x)
        new_logit = logits[:, 0:1]
        erase_logit = logits[:, 1:2]
        srx_logit = logits[:, 2:3]

        new_prob = torch.sigmoid(new_logit)
        erase_prob = torch.sigmoid(erase_logit)
        srx_prob = torch.sigmoid(srx_logit)

        pre = pre_gb.clamp(0, 1)
        keep_prob = pre * (1.0 - erase_prob)
        # 概率并集：keep OR new
        final_prob = 1.0 - (1.0 - keep_prob) * (1.0 - new_prob)
        final_prob = final_prob.clamp(1e-5, 1.0 - 1e-5)

        return {
            "logits": logits,
            "new": new_prob,
            "erase": erase_prob,
            "srx": srx_prob,
            "keep": keep_prob,
            "final": final_prob,
        }


# ----------------------------
# loss / metrics
# ----------------------------

def dilate(x: torch.Tensor, k: int = 3) -> torch.Tensor:
    if k <= 1:
        return x
    return F.max_pool2d(x, kernel_size=k, stride=1, padding=k // 2)


def soft_boundary(x: torch.Tensor, k: int = 3, soft: float = 0.35) -> torch.Tensor:
    if k <= 1:
        return x
    return torch.clamp(x + soft * (dilate(x, k) - x), 0, 1)


def dice_loss_prob(p: torch.Tensor, y: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    p = p.clamp(1e-5, 1 - 1e-5)
    y = y.clamp(0, 1)
    dims = tuple(range(1, p.ndim))
    inter = (p * y).sum(dim=dims)
    den = p.sum(dim=dims) + y.sum(dim=dims)
    dice = (2 * inter + eps) / (den + eps)
    return 1.0 - dice.mean()


def balanced_bce_prob(p: torch.Tensor, y: torch.Tensor, pos_weight: float = 6.0, neg_weight: float = 1.0) -> torch.Tensor:
    p = p.clamp(1e-5, 1 - 1e-5)
    y = y.clamp(0, 1)
    loss = -pos_weight * y * torch.log(p) - neg_weight * (1 - y) * torch.log(1 - p)
    return loss.mean()


def focal_prob(p: torch.Tensor, y: torch.Tensor, alpha: float = 0.75, gamma: float = 2.0) -> torch.Tensor:
    p = p.clamp(1e-5, 1 - 1e-5)
    y = y.clamp(0, 1)
    pt = torch.where(y > 0.5, p, 1 - p)
    w = torch.where(y > 0.5, torch.tensor(alpha, device=p.device), torch.tensor(1 - alpha, device=p.device))
    return (-w * (1 - pt) ** gamma * torch.log(pt)).mean()


def compute_targets(pre: torch.Tensor, final_gt: torch.Tensor, srx_gt: torch.Tensor) -> Dict[str, torch.Tensor]:
    pre_d = dilate(pre, 5)
    final_d = dilate(final_gt, 5)

    # new：final 中不属于原始晶界邻域的部分
    new_gt = (final_gt * (1.0 - pre_d)).clamp(0, 1)

    # erase：pre 中最终消失的部分
    erase_gt = (pre * (1.0 - final_d)).clamp(0, 1)

    return {
        "final_soft": soft_boundary(final_gt, 3, 0.35),
        "new_soft": soft_boundary(new_gt, 5, 0.45),
        "erase_soft": soft_boundary(erase_gt, 5, 0.45),
        "srx_soft": srx_gt.clamp(0, 1),
        "new_hard": new_gt,
        "erase_hard": erase_gt,
    }


def loss_v10(out: Dict[str, torch.Tensor], pre: torch.Tensor, final_gt: torch.Tensor, srx_gt: torch.Tensor, args) -> Tuple[torch.Tensor, Dict[str, float]]:
    tgt = compute_targets(pre, final_gt, srx_gt)

    final_soft = tgt["final_soft"]
    new_soft = tgt["new_soft"]
    erase_soft = tgt["erase_soft"]
    srx_soft = tgt["srx_soft"]

    l_final = dice_loss_prob(out["final"], final_soft) + 0.45 * balanced_bce_prob(out["final"], final_soft, args.final_pos_weight)
    l_new = dice_loss_prob(out["new"], new_soft) + 0.60 * focal_prob(out["new"], new_soft, args.new_alpha, args.focal_gamma)
    l_erase = dice_loss_prob(out["erase"], erase_soft) + 0.35 * balanced_bce_prob(out["erase"], erase_soft, args.erase_pos_weight)
    l_srx = dice_loss_prob(out["srx"], srx_soft) + 0.25 * balanced_bce_prob(out["srx"], srx_soft, 2.0)

    # final/new 不应在 GT 附近之外大面积乱长
    allowed = dilate(final_gt, args.thin_allow_k)
    thin = (out["final"] * (1.0 - allowed)).mean() + 0.5 * (out["new"] * (1.0 - allowed)).mean()

    # erase 应主要作用在 pre_gb 上。虽然组合时 erase 只乘 pre，这里仍约束其图像解释性。
    erase_outside = (out["erase"] * (1.0 - dilate(pre, 3))).mean()

    loss = (
        args.lambda_final * l_final
        + args.lambda_new * l_new
        + args.lambda_erase * l_erase
        + args.lambda_srx * l_srx
        + args.lambda_thin * thin
        + args.lambda_erase_outside * erase_outside
    )

    logs = {
        "loss": float(loss.detach().cpu()),
        "final": float(l_final.detach().cpu()),
        "new": float(l_new.detach().cpu()),
        "erase": float(l_erase.detach().cpu()),
        "srx": float(l_srx.detach().cpu()),
        "thin": float(thin.detach().cpu()),
    }
    return loss, logs


@torch.no_grad()
def f1_score(pred: torch.Tensor, gt: torch.Tensor, eps: float = 1e-6) -> float:
    pred = (pred > 0.5).float()
    gt = (gt > 0.5).float()
    tp = (pred * gt).sum().item()
    fp = (pred * (1 - gt)).sum().item()
    fn = ((1 - pred) * gt).sum().item()
    return float((2 * tp + eps) / (2 * tp + fp + fn + eps))


@torch.no_grad()
def best_sweep_f1(prob: torch.Tensor, gt: torch.Tensor, thresholds: Sequence[float]) -> float:
    best = 0.0
    for t in thresholds:
        best = max(best, f1_score((prob > t).float(), gt))
    return best


@torch.no_grad()
def evaluate(model, loader, device, args) -> Dict[str, float]:
    model.eval()
    vals = {"loss": [], "final_fixed": [], "final_sweep": [], "new": [], "erase": [], "srx": []}
    sweep_ts = np.linspace(args.sweep_min, args.sweep_max, args.sweep_steps).tolist()
    for batch in tqdm(loader, desc="val", leave=False):
        x = batch["x"].to(device, non_blocking=True)
        pre = batch["pre"].to(device, non_blocking=True)
        final_gt = batch["final"].to(device, non_blocking=True)
        srx_gt = batch["srx"].to(device, non_blocking=True)

        out = model(x, pre)
        loss, _ = loss_v10(out, pre, final_gt, srx_gt, args)
        tgt = compute_targets(pre, final_gt, srx_gt)

        vals["loss"].append(float(loss.detach().cpu()))
        vals["final_fixed"].append(f1_score((out["final"] > args.final_threshold).float(), final_gt))
        vals["final_sweep"].append(best_sweep_f1(out["final"], final_gt, sweep_ts))
        vals["new"].append(f1_score((out["new"] > args.new_threshold).float(), tgt["new_hard"]))
        vals["erase"].append(f1_score((out["erase"] > args.erase_threshold).float(), tgt["erase_hard"]))
        vals["srx"].append(f1_score((out["srx"] > args.srx_threshold).float(), srx_gt))

    ret = {k: float(np.mean(v)) if v else 0.0 for k, v in vals.items()}
    ret["score"] = (
        0.55 * ret["final_sweep"]
        + 0.25 * ret["final_fixed"]
        + 0.10 * ret["new"]
        + 0.05 * ret["erase"]
        + 0.05 * ret["srx"]
    )
    return ret


# ----------------------------
# visualization
# ----------------------------

def to_np(x: torch.Tensor) -> np.ndarray:
    return x.detach().float().cpu().numpy()


def rgb_compare(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    p = pred > 0.5
    g = gt > 0.5
    rgb = np.zeros((*p.shape, 3), dtype=np.float32)
    rgb[..., 0] = p & ~g       # red extra
    rgb[..., 1] = p & g        # green hit
    rgb[..., 2] = (~p) & g     # blue miss
    return rgb


@torch.no_grad()
def save_vis(model, loader, device, out_path: Path, args, max_cases: int = 4) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model.eval()
    batch = next(iter(loader))
    x = batch["x"].to(device)
    pre = batch["pre"].to(device)
    final_gt = batch["final"].to(device)
    srx_gt = batch["srx"].to(device)
    out = model(x, pre)

    n = min(max_cases, x.shape[0])
    cols = 8
    fig, axes = plt.subplots(n, cols, figsize=(cols * 2.7, n * 2.6))
    if n == 1:
        axes = axes[None, :]

    for i in range(n):
        gt = to_np(final_gt[i, 0])
        pred_prob = to_np(out["final"][i, 0])
        pred = (pred_prob > args.final_threshold).astype(np.float32)
        pre_np = to_np(pre[i, 0])
        srx = to_np(out["srx"][i, 0])
        newp = to_np(out["new"][i, 0])
        erasep = to_np(out["erase"][i, 0])

        # 选择一个输入通道显示。通常第 0 或 E 通道有用。
        inp = to_np(x[i, 0])

        panels = [
            ("GT final", gt, "gray"),
            (f"Pred final\nthr={args.final_threshold:.2f}", pred, "gray"),
            ("R extra G hit B miss", rgb_compare(pred, gt), None),
            ("final prob", pred_prob, "viridis"),
            ("pre GB", pre_np, "gray"),
            ("new prob", newp, "viridis"),
            ("erase prob", erasep, "magma"),
            ("SRX prob", srx, "viridis"),
        ]
        for j, (title, img, cmap) in enumerate(panels):
            ax = axes[i, j]
            ax.set_title(title, fontsize=9)
            if cmap is None:
                ax.imshow(img)
            else:
                ax.imshow(img, cmap=cmap)
            ax.axis("off")

    fig.suptitle(out_path.stem, fontsize=14)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ----------------------------
# train main
# ----------------------------

def build_loaders(args):
    df = pd.read_csv(args.manifest)
    train_df, val_df = split_manifest(df, args.val_ratio, args.seed, args.source_name)

    if args.limit_rows > 0:
        train_df = train_df.head(args.limit_rows).copy()
        val_df = val_df.head(max(1, args.limit_rows // 4)).copy()

    mean, std, feature_names = compute_channel_stats(
        train_df,
        Path(args.data_root),
        max_rows=args.stats_rows,
        max_base_channels=args.max_base_channels,
    )

    train_ds = CAShapeV10Dataset(
        train_df, Path(args.data_root), "train", mean, std,
        crop_size=args.crop_size, target_size=args.target_size,
        default_temp=args.temperature, max_base_channels=args.max_base_channels,
        strict=args.strict,
    )
    val_ds = CAShapeV10Dataset(
        val_df, Path(args.data_root), "val", mean, std,
        crop_size=args.crop_size, target_size=args.target_size,
        default_temp=args.temperature, max_base_channels=args.max_base_channels,
        strict=args.strict,
    )

    # 读一个样本确定通道数
    sample = train_ds[0]
    in_ch = int(sample["x"].shape[0])
    base_c = in_ch - 4

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=bool(args.num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
        persistent_workers=bool(args.num_workers > 0),
    )

    meta = {
        "version": "v10_composed",
        "manifest": str(args.manifest),
        "data_root": str(args.data_root),
        "source_name": args.source_name,
        "input_ch": in_ch,
        "base_ch_input": base_c,
        "runtime_channels": ["fraction", "temperature_norm", "pre_gb", "one_minus_pre_gb"],
        "feature_names": feature_names,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "crop_size": args.crop_size,
        "target_size": args.target_size,
        "created_time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    return train_loader, val_loader, meta


def inspect_manifest(args) -> None:
    df = pd.read_csv(args.manifest)
    print("[MANIFEST]")
    print("rows:", len(df))
    print("columns:")
    for c in df.columns:
        print("  -", c)

    print("\n[CHECK first 10 rows]")
    ok = 0
    for i in range(min(10, len(df))):
        row = df.iloc[i]
        case = resolve_case_name(row)
        case_dir = resolve_case_dir(row, Path(args.data_root))
        fp = resolve_feature_path(row, Path(args.data_root), case_dir)
        chp = resolve_channel_names_path(row, Path(args.data_root), case_dir)
        pre = resolve_pre_gb_path(row, Path(args.data_root), case_dir)
        lab = resolve_labels_path(row, Path(args.data_root), case_dir)
        final = resolve_final_path(row, Path(args.data_root), case_dir)
        srx = resolve_srx_path(row, Path(args.data_root), case_dir)
        ypack = resolve_target_pack_path(row, Path(args.data_root), case_dir)
        frac = resolve_fraction(row)

        derived_pre = False
        x_shape = None
        ch_preview = []
        if fp is not None:
            try:
                x, names = load_feature_file(fp, chp)
                x_shape = x.shape
                ch_preview = names[:8]
                derived_pre = derive_pre_gb_from_features(x, names) is not None
            except Exception as e:
                ch_preview = [f"feature load error: {repr(e)}"]

        final_ok = final is not None
        srx_ok = srx is not None
        y_keys = None
        if ypack is not None:
            try:
                if Path(ypack).suffix.lower() == ".npz":
                    z = np.load(ypack, allow_pickle=True)
                    y_keys = list(z.keys())
                _ = load_target_array(ypack, "final")
                final_ok = True
                try:
                    _ = load_target_array(ypack, "srx")
                    srx_ok = True
                except Exception:
                    pass
            except Exception as e:
                y_keys = [f"target load error: {repr(e)}"]

        pre_ok = (pre is not None) or (lab is not None) or derived_pre

        print(f"\n#{i} case={case} f={frac}")
        print("  case_dir:", case_dir)
        print("  feature :", fp)
        print("  x_shape :", x_shape)
        print("  x_channels_path:", chp)
        print("  ch_preview:", ch_preview)
        print("  pre_gb  :", pre, "| labels:", lab, "| derived_from_x:", derived_pre)
        print("  y_path  :", ypack, "| keys:", y_keys)
        print("  final   :", final, "| final_ok:", final_ok)
        print("  srx     :", srx, "| srx_ok:", srx_ok)
        if fp and final_ok and pre_ok:
            ok += 1
    print(f"\nusable among first 10: {ok}/{min(10, len(df))}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--source-name", default="damask", help="damask / surrogate / any. If manifest has source column, filter by it.")
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--crop-size", type=int, default=256)
    parser.add_argument("--target-size", type=int, default=0, help="0 means keep original size before crop.")
    parser.add_argument("--base-ch", type=int, default=32)
    parser.add_argument("--max-base-channels", type=int, default=0, help="0 means use all channels found.")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--vis-every", type=int, default=5)
    parser.add_argument("--vis-cases", type=int, default=4)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--temperature", type=float, default=1300.0)
    parser.add_argument("--stats-rows", type=int, default=80)
    parser.add_argument("--limit-rows", type=int, default=0)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--inspect-only", action="store_true")

    # thresholds / loss weights
    parser.add_argument("--final-threshold", type=float, default=0.40)
    parser.add_argument("--new-threshold", type=float, default=0.45)
    parser.add_argument("--erase-threshold", type=float, default=0.50)
    parser.add_argument("--srx-threshold", type=float, default=0.50)
    parser.add_argument("--sweep-min", type=float, default=0.20)
    parser.add_argument("--sweep-max", type=float, default=0.80)
    parser.add_argument("--sweep-steps", type=int, default=13)

    parser.add_argument("--lambda-final", type=float, default=3.0)
    parser.add_argument("--lambda-new", type=float, default=2.5)
    parser.add_argument("--lambda-erase", type=float, default=0.65)
    parser.add_argument("--lambda-srx", type=float, default=0.25)
    parser.add_argument("--lambda-thin", type=float, default=0.35)
    parser.add_argument("--lambda-erase-outside", type=float, default=0.10)
    parser.add_argument("--final-pos-weight", type=float, default=8.0)
    parser.add_argument("--erase-pos-weight", type=float, default=4.0)
    parser.add_argument("--new-alpha", type=float, default=0.80)
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--thin-allow-k", type=int, default=7)

    args = parser.parse_args()
    set_seed(args.seed)

    if args.inspect_only:
        inspect_manifest(args)
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, meta = build_loaders(args)
    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    model = V10ComposedUNet(meta["input_ch"], args.base_ch).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=args.lr * 0.05)
    scaler = torch.cuda.amp.GradScaler(enabled=bool(args.amp and device.type == "cuda"))

    print("[DATA]")
    print("  manifest :", args.manifest)
    print("  data_root:", args.data_root)
    print("  input C  :", meta["input_ch"], f"= base {meta['base_ch_input']} + runtime 4")
    print("  train batches:", len(train_loader))
    print("  val batches  :", len(val_loader))
    print("  out dir:", out_dir)

    history_path = out_dir / "history.csv"
    best_score = -1e9

    for epoch in range(1, args.epochs + 1):
        model.train()
        meter = {"loss": [], "final": [], "new": [], "erase": [], "srx": [], "thin": []}
        pbar = tqdm(train_loader, desc=f"train {epoch:04d}/{args.epochs:04d}")
        for batch in pbar:
            x = batch["x"].to(device, non_blocking=True)
            pre = batch["pre"].to(device, non_blocking=True)
            final_gt = batch["final"].to(device, non_blocking=True)
            srx_gt = batch["srx"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=bool(args.amp and device.type == "cuda")):
                out = model(x, pre)
                loss, logs = loss_v10(out, pre, final_gt, srx_gt, args)

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()

            for k in meter:
                meter[k].append(logs.get(k, 0.0))
            pbar.set_postfix(loss=f"{np.mean(meter['loss']):.3f}", final=f"{np.mean(meter['final']):.3f}")

        sched.step()

        row = {
            "epoch": epoch,
            "train": float(np.mean(meter["loss"])),
            "train_final": float(np.mean(meter["final"])),
            "train_new": float(np.mean(meter["new"])),
            "train_erase": float(np.mean(meter["erase"])),
            "train_srx": float(np.mean(meter["srx"])),
            "lr": float(opt.param_groups[0]["lr"]),
        }

        if epoch % args.eval_every == 0 or epoch == 1:
            val = evaluate(model, val_loader, device, args)
            row.update({f"val_{k}": v for k, v in val.items()})
            print(
                f"[EPOCH {epoch:04d}] train={row['train']:.4f} val={val['loss']:.4f} "
                f"fixed={val['final_fixed']:.4f} sweep={val['final_sweep']:.4f} "
                f"new={val['new']:.4f} erase={val['erase']:.4f} srx={val['srx']:.4f} "
                f"score={val['score']:.4f} best={best_score:.4f}"
            )

            ckpt = {
                "model": model.state_dict(),
                "meta": meta,
                "args": vars(args),
                "epoch": epoch,
                "score": val["score"],
            }
            torch.save(ckpt, out_dir / "last_model.pth")
            if val["score"] > best_score:
                best_score = val["score"]
                torch.save(ckpt, out_dir / "best_model.pth")
                print(f"[SAVE BEST] {out_dir / 'best_model.pth'}")
        else:
            print(f"[EPOCH {epoch:04d}] train={row['train']:.4f}")

        # history
        new_file = not history_path.exists()
        with open(history_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if new_file:
                writer.writeheader()
            writer.writerow(row)

        if args.vis_every > 0 and (epoch % args.vis_every == 0 or epoch == 1):
            try:
                save_vis(model, val_loader, device, out_dir / "vis" / f"epoch_{epoch:04d}.png", args, args.vis_cases)
            except Exception as e:
                print("[WARN] vis failed:", repr(e))


if __name__ == "__main__":
    main()
