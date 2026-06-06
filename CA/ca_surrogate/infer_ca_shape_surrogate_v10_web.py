#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
infer_ca_shape_surrogate_web.py

V10 composed CA-shape surrogate Web inference script.

This script is designed to replace the older CA shape Web inference script:
    D:\code\grain_web\CA\ca_surrogate\infer_ca_shape_surrogate_web.py

It is compatible with the latest V10 composed training code:
    train_ca_shape_surrogate_v10_composed.py

Key points:
  - default ckpt: D:\code\grain_web\CA\ca_surrogate\checkpoint\best_model.pth
  - supports both pred_log10.npy and E_store_proxy_log10.npy for display / fallback
  - formal V10 inference requires a multichannel feature pack, e.g. x_damask.npz / x_surrogate.npz / x_base.npz
  - accepts old Web args such as --gb-threshold as alias of --final-threshold
  - writes ca_shape_surrogate_web_result.json for the existing Web backend

Expected source-dir structure for formal Web inference:
  source_dir/
    damask_input/labels.npy           or labels.npy
    pred_log10.npy                    surrogate E log10, optional
    E_store_proxy_log10.npy           DAMASK E log10, optional
    x_damask.npz / x_surrogate.npz    strongly recommended / required

The x_*.npz should contain key x/features/arr_0 or separate 2D arrays. If channel names are stored in
channel_names, x_channels.json, x_channels.txt, they will be used for reporting only.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


DEFAULT_PROJECT_ROOT = Path(os.environ.get("GRAIN_WEB_ROOT", r"D:\code\grain_web"))
DEFAULT_SRX_OUTPUT_ROOT = DEFAULT_PROJECT_ROOT / "inference" / "data" / "srx_output"
DEFAULT_CKPT = DEFAULT_PROJECT_ROOT / "CA" / "ca_surrogate" / "checkpoint" / "best_model.pth"
DEFAULT_FEATURE_ROOTS = [
    DEFAULT_PROJECT_ROOT / "inference" / "data" / "srx_output",
    Path(r"D:\ca_dataset\ca_shape_v9_multichannel\cases"),
    Path(r"D:\ca_dataset\ca_shape_v10_multichannel\cases"),
]


# -----------------------------
# basic io / resolving
# -----------------------------

def _is_blank(x: Any) -> bool:
    return x is None or str(x).strip() == ""


def _as_path(x: Optional[str]) -> Optional[Path]:
    if _is_blank(x):
        return None
    return Path(str(x)).expanduser()


def first_existing(paths: Iterable[Optional[Path]], file_only: bool = False) -> Optional[Path]:
    for p in paths:
        if p is None:
            continue
        try:
            p = Path(p)
            if p.exists() and (not file_only or p.is_file()):
                return p.resolve()
        except Exception:
            pass
    return None


def find_source_root(source_dir: Optional[str], project_root: Path) -> Path:
    if _is_blank(source_dir):
        return Path.cwd().resolve()
    p = Path(str(source_dir))
    candidates = []
    if p.is_absolute():
        candidates.append(p)
    else:
        candidates += [
            Path.cwd() / p,
            project_root / p,
            project_root / "inference" / "data" / "srx_output" / p,
            DEFAULT_SRX_OUTPUT_ROOT / p,
        ]
    hit = first_existing(candidates)
    if hit:
        return hit
    # Return the most likely absolute path for error reporting.
    return (project_root / "inference" / "data" / "srx_output" / p).resolve() if not p.is_absolute() else p.resolve()


def resolve_labels(source: Path, labels_arg: Optional[str]) -> Path:
    explicit = _as_path(labels_arg)
    if explicit and explicit.exists():
        return explicit.resolve()
    candidates = [
        source / "damask_input" / "labels.npy",
        source / "input" / "labels.npy",
        source / "pipeline_output" / "labels.npy",
        source / "labels.npy",
    ]
    hit = first_existing(candidates, file_only=True)
    if hit:
        return hit
    hits = sorted(source.rglob("labels.npy")) if source.exists() else []
    if hits:
        return hits[0].resolve()
    raise FileNotFoundError(f"labels.npy not found under source_dir: {source}")


def resolve_estore(source: Path, mode: str, estore_arg: Optional[str]) -> Optional[Path]:
    explicit = _as_path(estore_arg)
    if explicit and explicit.exists():
        return explicit.resolve()
    surrogate = [
        source / "pred_log10.npy",
        source / "pred_log10_raw.npy",
        source / "E_store_pred_log10.npy",
        source / "estore_pred_log10.npy",
        source / "pred.npy",
    ]
    damask = [
        source / "E_store_proxy_log10.npy",
        source / "proxy_targets" / "final_increment" / "E_store_proxy_log10.npy",
        source / "pipeline_output" / "proxy_targets" / "final_increment" / "E_store_proxy_log10.npy",
        source / "pipeline_output" / "E_store_proxy_log10.npy",
    ]
    if mode == "surrogate":
        hit = first_existing(surrogate, file_only=True)
    elif mode == "damask":
        hit = first_existing(damask, file_only=True)
    else:
        hit = first_existing(surrogate + damask, file_only=True)
    if hit:
        return hit
    # recursive fallback
    names = ["pred_log10.npy", "E_store_proxy_log10.npy"] if mode == "auto" else (["pred_log10.npy"] if mode == "surrogate" else ["E_store_proxy_log10.npy"])
    for name in names:
        try:
            hits = sorted(source.rglob(name))
            if hits:
                return hits[0].resolve()
        except Exception:
            pass
    return None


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
        vals = []
        for line in txt.replace(",", "\n").splitlines():
            line = line.strip()
            if not line:
                continue
            parts = [v.strip() for v in re.split(r"[,\t ]+", line) if v.strip()]
            vals.append(parts[-1] if parts else line)
        return vals or None
    except Exception:
        return None


def ensure_3d_chw(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.ndim == 2:
        arr = arr[None, ...]
    elif arr.ndim == 3:
        # HWC -> CHW if channel dimension is last and small.
        if arr.shape[-1] <= 256 and arr.shape[-1] < arr.shape[0] and arr.shape[-1] < arr.shape[1]:
            arr = np.transpose(arr, (2, 0, 1))
    else:
        raise ValueError(f"feature array must be 2D/3D, got shape={arr.shape}")
    return arr.astype(np.float32, copy=False)


def load_feature_file(path: Path, channel_names_path: Optional[Path] = None) -> Tuple[np.ndarray, List[str]]:
    path = Path(path)
    external_names = parse_channel_names_file(channel_names_path)
    if path.is_dir():
        bad_tokens = [
            "target", "final", "gt_", "pred_final", "closed", "prob", "n_srx", "n_grain",
            "ca_", "frame", "debug", "vis", "mask_srx", "srx_target", "new_target", "erase_target",
        ]
        arrs, names = [], []
        for p in sorted(path.rglob("*.npy")):
            low = p.name.lower()
            if any(t in low for t in bad_tokens):
                continue
            try:
                a = np.load(p)
                if a.ndim == 2:
                    arrs.append(a.astype(np.float32, copy=False))
                    names.append(p.stem)
            except Exception:
                pass
        if not arrs:
            raise FileNotFoundError(f"no usable 2D .npy feature channels under: {path}")
        if external_names and len(external_names) == len(arrs):
            names = external_names
        return np.stack(arrs, axis=0), names

    if path.suffix.lower() == ".npy":
        x = ensure_3d_chw(np.load(path))
        names = [f"ch_{i:03d}" for i in range(x.shape[0])]
        if external_names and len(external_names) == x.shape[0]:
            names = external_names
        return x, names

    if path.suffix.lower() == ".npz":
        z = np.load(path, allow_pickle=True)
        for k in ["x", "X", "base", "features", "arr_0", "input"]:
            if k in z:
                x = ensure_3d_chw(z[k])
                names = [f"ch_{i:03d}" for i in range(x.shape[0])]
                if "channel_names" in z:
                    try:
                        raw = z["channel_names"].tolist()
                        names = [str(v) for v in raw]
                    except Exception:
                        pass
                if external_names and len(external_names) == x.shape[0]:
                    names = external_names
                return x, names
        arrs, names = [], []
        for k in sorted(z.keys()):
            a = z[k]
            if isinstance(a, np.ndarray) and a.ndim == 2:
                arrs.append(a.astype(np.float32, copy=False))
                names.append(k)
        if not arrs:
            raise ValueError(f"npz has no x/features/arr_0 or 2D arrays: {path}; keys={list(z.keys())}")
        if external_names and len(external_names) == len(arrs):
            names = external_names
        return np.stack(arrs, axis=0), names

    raise ValueError(f"unsupported feature path: {path}")


def find_channel_names_path(feature_path: Path) -> Optional[Path]:
    p = Path(feature_path)
    cands: List[Path] = []
    if p.is_file():
        cands += [
            p.with_name(p.stem + "_channels.json"),
            p.with_name(p.stem + "_channels.txt"),
            p.with_name("x_channels.json"),
            p.with_name("x_channels.txt"),
            p.with_name("channel_names.json"),
            p.with_name("channel_names.txt"),
        ]
    else:
        cands += [
            p / "x_channels.json",
            p / "x_channels.txt",
            p / "channel_names.json",
            p / "channel_names.txt",
        ]
    return first_existing(cands, file_only=True)


def extract_case_key(*texts: Any) -> Optional[str]:
    # Match RGMask12_2_1 etc.
    for t in texts:
        if not t:
            continue
        s = str(t)
        m = re.search(r"RGMask\d+_\d+_\d+", s, flags=re.I)
        if m:
            return m.group(0)
    return None


def resolve_feature(source: Path, x_base: Optional[str], feature_dir: Optional[str], feature_root: Optional[str], preferred_source: str) -> Tuple[Optional[Path], Optional[Path], List[str]]:
    warnings: List[str] = []
    explicit = _as_path(x_base) or _as_path(feature_dir)
    if explicit and explicit.exists():
        return explicit.resolve(), find_channel_names_path(explicit), warnings

    local_names = []
    if preferred_source.lower() == "surrogate":
        local_names += ["x_surrogate.npz", "x_srxnet.npz", "x_base_surrogate.npz"]
    elif preferred_source.lower() == "damask":
        local_names += ["x_damask.npz", "x_base_damask.npz"]
    local_names += [
        "x_damask.npz", "x_surrogate.npz", "x_srxnet.npz", "x_base.npz", "x.npz", "features.npz", "allfast.npz",
        "useful_fast_channels.npz", "x_base.npy", "features.npy", "allfast.npy",
    ]
    local_cands: List[Path] = []
    for n in local_names:
        local_cands += [source / n, source / "damask_input" / n, source / "features" / n, source / "allfast" / n]
    local_cands += [source / "features", source / "allfast", source / "useful_fast_channels"]
    hit = first_existing(local_cands)
    if hit:
        return hit, find_channel_names_path(hit), warnings

    # Try feature-root / case-key lookup. This is useful for testing historical RGMask cases.
    roots: List[Path] = []
    if feature_root:
        roots.append(Path(feature_root))
    env_root = os.environ.get("CA_SHAPE_FEATURE_ROOT", "").strip()
    if env_root:
        roots.append(Path(env_root))
    roots += DEFAULT_FEATURE_ROOTS

    key = extract_case_key(source)
    # Try reading JSON summaries to find original path containing RGMask.
    for js in [source / "summary.json", source / "infer_estore_summary.json", source / "damask_input_sync.json"]:
        if key:
            break
        try:
            if js.exists():
                key = extract_case_key(js.read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            pass
    if key:
        for root in roots:
            if not root.exists():
                continue
            for sub in [root / key, *sorted(root.glob(f"*{key}*"))[:20]]:
                for n in local_names:
                    for p in [sub / n, sub / "features" / n, sub / "allfast" / n]:
                        if p.exists():
                            return p.resolve(), find_channel_names_path(p), warnings
                for p in [sub / "features", sub / "allfast", sub / "useful_fast_channels"]:
                    if p.exists():
                        return p.resolve(), find_channel_names_path(p), warnings

    warnings.append("No multichannel feature pack found automatically.")
    return None, None, warnings


# -----------------------------
# feature / mask utilities
# -----------------------------

def boundary_from_labels(labels: np.ndarray) -> np.ndarray:
    lab = np.asarray(labels)
    if lab.ndim == 3:
        lab = np.squeeze(lab)
    b = np.zeros(lab.shape, dtype=bool)
    b[:-1, :] |= lab[:-1, :] != lab[1:, :]
    b[1:, :] |= lab[:-1, :] != lab[1:, :]
    b[:, :-1] |= lab[:, :-1] != lab[:, 1:]
    b[:, 1:] |= lab[:, :-1] != lab[:, 1:]
    return b.astype(np.float32)


def is_binary_like(a: np.ndarray) -> bool:
    a = np.asarray(a)
    finite = a[np.isfinite(a)]
    if finite.size == 0:
        return False
    mn, mx = float(np.nanmin(finite)), float(np.nanmax(finite))
    if mn < -0.1 or mx > 1.1:
        return False
    vals = np.unique(finite[: min(finite.size, 100000)])
    return len(vals) <= 16


def derive_pre_gb_from_features(x: np.ndarray, names: Sequence[str]) -> Optional[np.ndarray]:
    lowers = [str(n).lower() for n in names]
    exact_names = {"gb_mask", "gb", "pre_gb", "initial_gb", "boundary", "boundary_mask"}
    for i, n in enumerate(lowers):
        if n in exact_names or n.endswith("/gb_mask") or n.endswith("\\gb_mask"):
            a = x[i]
            return (a > 0.5).astype(np.float32) if is_binary_like(a) else (a > np.nanmean(a)).astype(np.float32)
    for i, n in enumerate(lowers):
        if "gb_mask" in n or "pre_gb" in n or "boundary_mask" in n:
            a = x[i]
            return (a > 0.5).astype(np.float32) if is_binary_like(a) else (a > np.nanmean(a)).astype(np.float32)
    if x.shape[0] > 3 and is_binary_like(x[3]):
        return (x[3] > 0.5).astype(np.float32)
    return None


def resize_chw_and_masks(x: np.ndarray, masks: List[np.ndarray], size: int) -> Tuple[np.ndarray, List[np.ndarray]]:
    if size <= 0:
        return x, masks
    h, w = x.shape[-2:]
    if h == size and w == size and all(m.shape == (size, size) for m in masks):
        return x, masks
    try:
        import cv2
    except Exception as e:
        raise RuntimeError("target-size resizing requires opencv-python / cv2") from e
    xr = np.stack([cv2.resize(x[c], (size, size), interpolation=cv2.INTER_LINEAR) for c in range(x.shape[0])], axis=0).astype(np.float32)
    mr = [cv2.resize(m.astype(np.float32), (size, size), interpolation=cv2.INTER_NEAREST).astype(np.float32) for m in masks]
    return xr, mr


def remove_small_components(binary: np.ndarray, min_area: int = 0, hole_area: int = 0) -> np.ndarray:
    b = (binary > 0).astype(np.uint8)
    if min_area <= 1 and hole_area <= 1:
        return b
    try:
        import cv2
        if min_area > 1:
            n, lab, stats, _ = cv2.connectedComponentsWithStats(b, 8)
            keep = np.zeros_like(b)
            for i in range(1, n):
                if stats[i, cv2.CC_STAT_AREA] >= min_area:
                    keep[lab == i] = 1
            b = keep
        if hole_area > 1:
            inv = (1 - b).astype(np.uint8)
            n, lab, stats, _ = cv2.connectedComponentsWithStats(inv, 8)
            fill = b.copy()
            h, w = b.shape
            for i in range(1, n):
                area = stats[i, cv2.CC_STAT_AREA]
                x, y, ww, hh = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP], stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
                touches = x == 0 or y == 0 or (x + ww) >= w or (y + hh) >= h
                if (not touches) and area <= hole_area:
                    fill[lab == i] = 1
            b = fill
    except Exception:
        pass
    return b.astype(np.uint8)


def build_minimal_fallback_features(labels: np.ndarray, estore: Optional[np.ndarray], base_need: int) -> Tuple[np.ndarray, List[str], List[str]]:
    """Debug-only fallback. This is not a substitute for the 41/80-channel feature pack."""
    warnings = [
        "Using minimal fallback features from labels/E only. This is NOT formal V10 inference and quality may be poor.",
    ]
    labels = np.asarray(labels)
    if labels.ndim == 3:
        labels = np.squeeze(labels)
    pre = boundary_from_labels(labels)
    h, w = pre.shape
    chans: List[np.ndarray] = []
    names: List[str] = []
    if estore is None:
        e = np.zeros((h, w), np.float32)
    else:
        e = np.asarray(estore, dtype=np.float32)
        if e.shape != (h, w):
            try:
                import cv2
                e = cv2.resize(e, (w, h), interpolation=cv2.INTER_LINEAR)
            except Exception:
                e = np.zeros((h, w), np.float32)
    # robust normalized E and simple geometry channels
    finite = e[np.isfinite(e)]
    if finite.size:
        lo, hi = np.percentile(finite, [1, 99])
        er = np.clip((e - lo) / (hi - lo + 1e-6), 0, 1).astype(np.float32)
    else:
        er = np.zeros((h, w), np.float32)
    try:
        import cv2
        dist_gb = cv2.distanceTransform((1 - pre).astype(np.uint8), cv2.DIST_L2, 3).astype(np.float32)
        dist_gb = dist_gb / (float(dist_gb.max()) + 1e-6)
    except Exception:
        dist_gb = np.zeros((h, w), np.float32)
    chans += [er, pre, 1.0 - pre, dist_gb]
    names += ["fallback_E_rank", "fallback_GB_mask", "fallback_interior", "fallback_distance_to_GB"]
    while len(chans) < base_need:
        chans.append(np.zeros((h, w), np.float32))
        names.append(f"fallback_zero_{len(chans)-1:03d}")
    return np.stack(chans[:base_need], axis=0).astype(np.float32), names[:base_need], warnings


def _state_dict_from_ckpt(ckpt: Any) -> Dict[str, torch.Tensor]:
    if isinstance(ckpt, dict):
        for k in ["model", "state_dict", "model_state_dict"]:
            if k in ckpt and isinstance(ckpt[k], dict):
                sd = ckpt[k]
                break
        else:
            # maybe raw state dict
            sd = ckpt
    else:
        raise ValueError("unsupported checkpoint format")
    out = {}
    for k, v in sd.items():
        kk = str(k)
        if kk.startswith("module."):
            kk = kk[len("module."):]
        out[kk] = v
    return out


def infer_arch_from_ckpt(ckpt: Any) -> Tuple[int, int, Dict[str, Any]]:
    meta = ckpt.get("meta", {}) if isinstance(ckpt, dict) else {}
    args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
    input_ch = meta.get("input_ch")
    base_ch = args.get("base_ch", None)
    sd = _state_dict_from_ckpt(ckpt)
    # V10 first conv key: d1.block.net.0.weight, shape [base_ch, input_ch, 3, 3]
    if input_ch is None:
        for k in ["d1.block.net.0.weight", "module.d1.block.net.0.weight"]:
            if k in sd:
                input_ch = int(sd[k].shape[1])
                break
    if base_ch is None:
        for k in ["d1.block.net.0.weight", "module.d1.block.net.0.weight"]:
            if k in sd:
                base_ch = int(sd[k].shape[0])
                break
    if input_ch is None:
        raise KeyError("cannot infer input_ch from checkpoint; missing meta.input_ch and d1.block.net.0.weight")
    if base_ch is None:
        base_ch = 32
    return int(input_ch), int(base_ch), meta


def align_and_normalize_channels(x: np.ndarray, meta: Dict[str, Any], input_ch: int) -> Tuple[np.ndarray, List[str]]:
    warnings: List[str] = []
    base_need = max(1, int(input_ch) - 4)
    c = int(x.shape[0])
    if c > base_need:
        warnings.append(f"feature channels {c} > required base {base_need}; truncated to first {base_need}.")
        x = x[:base_need]
    elif c < base_need:
        warnings.append(f"feature channels {c} < required base {base_need}; padded {base_need-c} zero channels.")
        pad = np.zeros((base_need - c, x.shape[1], x.shape[2]), dtype=np.float32)
        x = np.concatenate([x, pad], axis=0)

    mean = np.asarray(meta.get("mean", [0.0] * base_need), dtype=np.float32)
    std = np.asarray(meta.get("std", [1.0] * base_need), dtype=np.float32)
    if mean.size < base_need:
        mean = np.pad(mean, (0, base_need - mean.size), constant_values=0.0)
    if std.size < base_need:
        std = np.pad(std, (0, base_need - std.size), constant_values=1.0)
    std = np.where(np.abs(std) < 1e-6, 1.0, std)
    x = (x - mean[:base_need, None, None]) / (std[:base_need, None, None] + 1e-6)
    x = np.nan_to_num(x, nan=0.0, posinf=8.0, neginf=-8.0).astype(np.float32)
    return x, warnings


# -----------------------------
# model copied from V10 train script
# -----------------------------

class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, cout), cout),
            nn.SiLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, cout), cout),
        )
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.net(x) + self.skip(x))


class Down(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.block = ResBlock(cin, cout)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        y = self.block(x)
        return y, self.pool(y)


class Up(nn.Module):
    def __init__(self, cin: int, skip_ch: int, cout: int):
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
        b = int(base_ch)
        self.d1 = Down(in_ch, b)
        self.d2 = Down(b, b * 2)
        self.d3 = Down(b * 2, b * 4)
        self.d4 = Down(b * 4, b * 8)
        self.mid = ResBlock(b * 8, b * 8)
        self.u3 = Up(b * 8, b * 8, b * 4)
        self.u2 = Up(b * 4, b * 4, b * 2)
        self.u1 = Up(b * 2, b * 2, b)
        self.u0 = Up(b, b, b)
        self.head = nn.Sequential(nn.Conv2d(b, b, 3, padding=1), nn.SiLU(inplace=True), nn.Conv2d(b, 3, 1))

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
        new_prob = torch.sigmoid(logits[:, 0:1])
        erase_prob = torch.sigmoid(logits[:, 1:2])
        srx_prob = torch.sigmoid(logits[:, 2:3])
        pre = pre_gb.clamp(0, 1)
        keep_prob = pre * (1.0 - erase_prob)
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


# -----------------------------
# visualization / web result
# -----------------------------

def save_png(path: Path, arr: np.ndarray, cmap: str = "viridis", vmin=None, vmax=None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(4, 4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.axis("off")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_debug(path: Path, panels: List[Tuple[str, np.ndarray, str]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = len(panels)
    fig, axes = plt.subplots(1, cols, figsize=(cols * 3.0, 3.0))
    if cols == 1:
        axes = [axes]
    for ax, (title, img, cmap) in zip(axes, panels):
        ax.set_title(title, fontsize=10)
        ax.imshow(img, cmap=cmap)
        ax.axis("off")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_overlay(path: Path, pre_gb: np.ndarray, final_bin: np.ndarray, srx_prob: np.ndarray) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pre = pre_gb > 0.5
    final = final_bin > 0
    srx = srx_prob
    h, w = pre.shape
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    rgb[..., 0] = np.clip(srx, 0, 1) * 0.60
    rgb[..., 1] = np.clip(srx, 0, 1) * 0.90
    rgb[..., 2] = np.clip(srx, 0, 1) * 1.00
    # initial GB: green; predicted final: red/white
    rgb[pre] = np.maximum(rgb[pre], np.array([0.05, 0.85, 0.05], dtype=np.float32))
    rgb[final] = np.maximum(rgb[final], np.array([1.0, 0.15, 0.10], dtype=np.float32))
    both = pre & final
    rgb[both] = np.array([1.0, 1.0, 0.15], dtype=np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(4, 4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(rgb)
    ax.axis("off")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def maybe_resize_2d(a: Optional[np.ndarray], shape: Tuple[int, int]) -> Optional[np.ndarray]:
    if a is None:
        return None
    a = np.asarray(a)
    if a.ndim == 3:
        a = np.squeeze(a)
    if a.shape == shape:
        return a.astype(np.float32)
    try:
        import cv2
        return cv2.resize(a.astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    except Exception:
        return None


# -----------------------------
# main
# -----------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", default=str(DEFAULT_PROJECT_ROOT))
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--source-dir", required=True)
    ap.add_argument("--labels", default=None)
    ap.add_argument("--estore-log10", default=None)
    ap.add_argument("--log10-mode", choices=["auto", "surrogate", "damask"], default="auto")
    ap.add_argument("--x-base", default=None, help="x_damask.npz / x_surrogate.npz / x_base.npz / feature folder")
    ap.add_argument("--feature-dir", default=None, help="alias of --x-base for folder features")
    ap.add_argument("--feature-root", default=None, help="optional root for case-key lookup, e.g. D:\\ca_dataset\\ca_shape_v9_multichannel\\cases")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--target-fractions", nargs="*", type=float, default=[0.05, 0.10, 0.20, 0.40, 0.60, 0.80, 0.99])
    ap.add_argument("--temperature", type=float, default=1300.0)
    ap.add_argument("--target-size", type=int, default=256)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--final-threshold", type=float, default=None)
    ap.add_argument("--gb-threshold", type=float, default=None, help="old Web alias of --final-threshold")
    ap.add_argument("--threshold-mode", choices=["fixed", "quantile"], default="fixed")
    ap.add_argument("--decode-quantile", type=float, default=0.96)
    ap.add_argument("--min-area", type=int, default=8)
    ap.add_argument("--hole-area", type=int, default=0)
    ap.add_argument("--source-name", choices=["auto", "damask", "surrogate"], default="auto")
    ap.add_argument("--allow-fallback-minimal", action="store_true", help="debug only: run with labels/E fallback if x_base is missing")
    args = ap.parse_args()

    project_root = Path(args.project_root).resolve()
    source = find_source_root(args.source_dir, project_root)
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        # Old server already passes absolute out-dir. This branch is for manual use.
        out_dir = source / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "infer_web_subprocess.log"

    def log(msg: str) -> None:
        print(msg)
        try:
            with open(log_path, "a", encoding="utf-8", errors="replace") as f:
                f.write(str(msg) + "\n")
        except Exception:
            pass

    try:
        labels_path = resolve_labels(source, args.labels)
        labels = np.load(labels_path)
        pre_gb_from_labels = boundary_from_labels(labels)
        estore_path = resolve_estore(source, args.log10_mode, args.estore_log10)
        estore = None
        if estore_path and estore_path.exists():
            try:
                estore = np.load(estore_path).astype(np.float32)
            except Exception:
                estore = None

        ckpt_path = Path(args.ckpt).resolve()
        if not ckpt_path.exists():
            raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location="cpu")
        state_dict = _state_dict_from_ckpt(ckpt)
        input_ch, base_ch, meta = infer_arch_from_ckpt(ckpt)
        base_need = input_ch - 4

        preferred_source = args.source_name
        if preferred_source == "auto":
            if estore_path and "pred_log10" in str(estore_path).lower():
                preferred_source = "surrogate"
            elif estore_path and "e_store_proxy_log10" in str(estore_path).lower():
                preferred_source = "damask"
            else:
                preferred_source = "damask"

        feature_path, channel_names_path, feature_warnings = resolve_feature(
            source=source,
            x_base=args.x_base,
            feature_dir=args.feature_dir,
            feature_root=args.feature_root,
            preferred_source=preferred_source,
        )

        warnings: List[str] = list(feature_warnings)
        if feature_path is None:
            if not args.allow_fallback_minimal:
                raise FileNotFoundError(
                    "V10 composed model requires a multichannel feature pack, but none was found.\n"
                    "Put x_damask.npz / x_surrogate.npz / x_base.npz under source_dir, or pass --x-base.\n"
                    f"source_dir={source}\n"
                    "For old Web output folders that only have labels.npy + pred_log10.npy, please modify the RVE/DAMASK stage to copy x_*.npz into the output folder."
                )
            x_base, feature_names, fw = build_minimal_fallback_features(labels, estore, base_need)
            warnings += fw
            feature_path_str = None
        else:
            x_base, feature_names = load_feature_file(feature_path, channel_names_path)
            feature_path_str = str(feature_path)

        pre_from_x = derive_pre_gb_from_features(x_base, feature_names)
        pre_gb = pre_from_x if pre_from_x is not None else pre_gb_from_labels

        x_base, [pre_gb] = resize_chw_and_masks(x_base, [pre_gb], int(args.target_size))
        estore_vis = maybe_resize_2d(estore, pre_gb.shape)
        x_base, norm_warnings = align_and_normalize_channels(x_base, meta, input_ch)
        warnings += norm_warnings

        h, w = pre_gb.shape
        final_thr = args.final_threshold
        if final_thr is None:
            final_thr = args.gb_threshold
        if final_thr is None:
            final_thr = 0.40
        final_thr = float(final_thr)

        device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
        model = V10ComposedUNet(input_ch, base_ch).to(device)
        model.load_state_dict(state_dict, strict=True)
        model.eval()

        log("RESOLVED INPUT:")
        log(json.dumps({
            "source_dir": str(source),
            "out_dir": str(out_dir),
            "ckpt": str(ckpt_path),
            "labels": str(labels_path),
            "estore_log10": str(estore_path) if estore_path else None,
            "feature_path": feature_path_str,
            "channel_names_path": str(channel_names_path) if channel_names_path else None,
            "input_ch": input_ch,
            "base_need": base_need,
            "base_ch": base_ch,
            "pre_source": "x_feature" if pre_from_x is not None else "labels",
            "target_size": args.target_size,
            "threshold_mode": args.threshold_mode,
            "final_threshold": final_thr,
            "warnings": warnings,
        }, ensure_ascii=False, indent=2))

        frames = []
        fraction_curve = []
        for step, f in enumerate(args.target_fractions):
            frac = float(np.clip(float(f), 0.0, 1.0))
            temp_norm = (float(args.temperature) - 1300.0) / 300.0
            runtime = np.stack([
                np.full((h, w), frac, dtype=np.float32),
                np.full((h, w), temp_norm, dtype=np.float32),
                pre_gb.astype(np.float32),
                (1.0 - pre_gb).astype(np.float32),
            ], axis=0)
            x = np.concatenate([x_base, runtime], axis=0)[None]
            xt = torch.from_numpy(x.astype(np.float32)).to(device)
            pret = torch.from_numpy(pre_gb[None, None].astype(np.float32)).to(device)
            with torch.no_grad():
                out = model(xt, pret)

            final_prob = out["final"][0, 0].detach().float().cpu().numpy()
            new_prob = out["new"][0, 0].detach().float().cpu().numpy()
            erase_prob = out["erase"][0, 0].detach().float().cpu().numpy()
            srx_prob = out["srx"][0, 0].detach().float().cpu().numpy()

            if args.threshold_mode == "quantile":
                thr = float(np.quantile(final_prob, float(args.decode_quantile)))
            else:
                thr = final_thr
            final_bin = remove_small_components((final_prob > thr).astype(np.uint8), args.min_area, args.hole_area)

            fd = out_dir / f"fraction_{frac:.3f}"
            fd.mkdir(parents=True, exist_ok=True)
            np.save(fd / "pred_post_gb_prob.npy", final_prob.astype(np.float32))
            np.save(fd / "pred_N_GRAIN.npy", final_bin.astype(np.uint8))
            np.save(fd / "pred_srx_prob.npy", srx_prob.astype(np.float32))
            np.save(fd / "new_prob.npy", new_prob.astype(np.float32))
            np.save(fd / "erase_prob.npy", erase_prob.astype(np.float32))
            np.save(fd / "pre_gb.npy", pre_gb.astype(np.float32))

            save_png(fd / "pred_post_gb_prob.png", final_prob, "viridis")
            save_png(fd / "pred_N_GRAIN.png", final_bin, "gray")
            save_png(fd / "pred_srx_prob.png", srx_prob, "viridis")
            save_png(fd / "new_prob.png", new_prob, "viridis")
            save_png(fd / "erase_prob.png", erase_prob, "magma")
            save_overlay(fd / "overlay.png", pre_gb, final_bin, srx_prob)

            panels: List[Tuple[str, np.ndarray, str]] = []
            if estore_vis is not None:
                panels.append(("input E", estore_vis, "viridis"))
            else:
                panels.append(("input ch0", x_base[0], "viridis"))
            panels += [
                ("pre GB", pre_gb, "gray"),
                ("SRX prob", srx_prob, "viridis"),
                ("new prob", new_prob, "viridis"),
                ("erase prob", erase_prob, "magma"),
                ("final prob", final_prob, "viridis"),
                (f"final thr={thr:.3f}", final_bin, "gray"),
            ]
            save_debug(fd / "debug.png", panels)

            frame = {
                "step": int(step),
                "fraction": float(frac),
                "current_fraction": float(frac),
                "threshold": float(thr),
                "gb_ratio": float(final_bin.mean()),
                "dir": str(fd),
                "overlay_path": str(fd / "overlay.png"),
                "debug_path": str(fd / "debug.png"),
                "pred_N_GRAIN_path": str(fd / "pred_N_GRAIN.png"),
                "pred_N_GRAIN_npy": str(fd / "pred_N_GRAIN.npy"),
                "pred_post_gb_prob_path": str(fd / "pred_post_gb_prob.png"),
                "pred_post_gb_prob_npy": str(fd / "pred_post_gb_prob.npy"),
                "pred_srx_prob_path": str(fd / "pred_srx_prob.png"),
                "pred_srx_prob_npy": str(fd / "pred_srx_prob.npy"),
            }
            (fd / "summary.json").write_text(json.dumps(frame, ensure_ascii=False, indent=2), encoding="utf-8")
            frames.append(frame)
            fraction_curve.append({"step": int(step), "fraction": float(frac), "gb_ratio": float(final_bin.mean())})
            log(f"[DONE] f={frac:.3f} thr={thr:.3f} gb_ratio={final_bin.mean():.4f} -> {fd}")

        result = {
            "version": "v10_composed_web",
            "source_dir": str(source),
            "out_dir": str(out_dir),
            "ckpt": str(ckpt_path),
            "labels": str(labels_path),
            "estore_log10": str(estore_path) if estore_path else None,
            "feature_path": feature_path_str,
            "channel_names_path": str(channel_names_path) if channel_names_path else None,
            "warnings": warnings,
            "frames": frames,
            "selected_frames": frames,
            "fraction_curve": fraction_curve,
            "preview_path": frames[0]["overlay_path"] if frames else None,
        }
        (out_dir / "index.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        (out_dir / "ca_shape_surrogate_web_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        log("[OK] result saved: " + str(out_dir / "ca_shape_surrogate_web_result.json"))
    except Exception:
        tb = traceback.format_exc()
        try:
            (out_dir / "error.txt").write_text(tb, encoding="utf-8")
        except Exception:
            pass
        print(tb, file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
