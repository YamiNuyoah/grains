#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
infer_ca_shape_surrogate_v10_composed.py

V10 组合式残差模型正式推理脚本。

支持：
  1. --source-dir 指向 Web 第二部分输出目录；
  2. --log10-mode auto/surrogate/damask；
  3. --x-base / --feature-dir 指向多通道特征；
  4. 如果特征通道数量与训练 checkpoint 不一致，会按 checkpoint 需求截断/补零，并在 summary 中记录 warning。

注意：
  V10 是多通道模型，正式推理时最好提供 make_useful_fast_channels 或 v9/v10 数据集生成的 x_base/features/allfast。
  只有 labels.npy + pred_log10.npy 时，信息量不足，不建议作为正式结果。
"""

from __future__ import annotations

import argparse
import json
import os
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def is_blank(x) -> bool:
    if x is None:
        return True
    return str(x).strip() == ""


def ensure_3d_chw(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.ndim == 2:
        arr = arr[None, ...]
    elif arr.ndim == 3:
        if arr.shape[0] > 16 and arr.shape[-1] <= 256 and arr.shape[-1] < arr.shape[0]:
            arr = np.transpose(arr, (2, 0, 1))
    else:
        raise ValueError(f"feature array must be 2D/3D, got shape={arr.shape}")
    return arr.astype(np.float32, copy=False)


def load_feature_file(path: Path) -> Tuple[np.ndarray, List[str]]:
    path = Path(path)
    if path.is_dir():
        bad_tokens = [
            "target", "final", "gt_", "pred_final", "closed", "prob",
            "n_srx", "n_grain", "ca_", "frame", "debug", "vis",
        ]
        arrs, names = [], []
        for p in sorted(path.rglob("*.npy")):
            low = p.name.lower()
            if any(t in low for t in bad_tokens):
                continue
            try:
                a = np.load(p)
                if a.ndim == 2:
                    arrs.append(a.astype(np.float32))
                    names.append(p.stem)
            except Exception:
                pass
        if not arrs:
            raise FileNotFoundError(f"no usable 2D .npy feature channels under: {path}")
        return np.stack(arrs, axis=0), names

    if path.suffix.lower() == ".npy":
        x = ensure_3d_chw(np.load(path))
        return x, [f"ch_{i:03d}" for i in range(x.shape[0])]

    if path.suffix.lower() == ".npz":
        z = np.load(path, allow_pickle=True)
        for k in ["x", "X", "base", "features", "arr_0", "input"]:
            if k in z:
                x = ensure_3d_chw(z[k])
                names = [f"ch_{i:03d}" for i in range(x.shape[0])]
                if "channel_names" in z:
                    try:
                        names = [str(v) for v in z["channel_names"].tolist()]
                    except Exception:
                        pass
                return x, names
        arrs, names = [], []
        for k in sorted(z.keys()):
            a = z[k]
            if isinstance(a, np.ndarray) and a.ndim == 2:
                arrs.append(a.astype(np.float32))
                names.append(k)
        if not arrs:
            raise ValueError(f"npz has no feature arrays: {path}")
        return np.stack(arrs, axis=0), names

    raise ValueError(f"unsupported feature path: {path}")


def boundary_from_labels(labels: np.ndarray) -> np.ndarray:
    lab = np.asarray(labels)
    b = np.zeros(lab.shape, dtype=bool)
    b[:-1, :] |= lab[:-1, :] != lab[1:, :]
    b[1:, :] |= lab[:-1, :] != lab[1:, :]
    b[:, :-1] |= lab[:, :-1] != lab[:, 1:]
    b[:, 1:] |= lab[:, :-1] != lab[:, 1:]
    return b.astype(np.float32)


def binary_from_array(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr)
    if a.ndim == 3:
        a = np.squeeze(a)
    finite = a[np.isfinite(a)]
    if finite.size == 0:
        return np.zeros(a.shape, dtype=np.float32)
    if finite.max() > 1.5 or finite.min() < -0.1 or len(np.unique(finite[: min(finite.size, 100000)])) > 8:
        return boundary_from_labels(a)
    return (a > 0.5).astype(np.float32)


def first_existing(paths: Iterable[Path]) -> Optional[Path]:
    for p in paths:
        if p.exists():
            return p
    return None


def find_source_root(source_dir: Path) -> Path:
    p = Path(source_dir)
    if p.exists():
        return p
    # 兼容你之前在 D:\code\grain_web\CA 下只写 uuid_xxx 的情况
    candidates = [
        Path.cwd() / p,
        Path.cwd().parent / "inference" / "data" / "srx_output" / p,
        Path("D:/code/grain_web/inference/data/srx_output") / p,
    ]
    hit = first_existing(candidates)
    if hit:
        return hit
    return p


def resolve_labels(source: Path, labels_arg: Optional[str]) -> Path:
    if labels_arg:
        p = Path(labels_arg)
        if p.exists():
            return p
    candidates = [
        source / "damask_input" / "labels.npy",
        source / "labels.npy",
        source / "pipeline_output" / "labels.npy",
    ]
    p = first_existing(candidates)
    if not p:
        raise FileNotFoundError(f"labels.npy not found under source_dir: {source}")
    return p


def resolve_estore(source: Path, mode: str, estore_arg: Optional[str]) -> Optional[Path]:
    if estore_arg:
        p = Path(estore_arg)
        if p.exists():
            return p

    surrogate = [
        source / "pred_log10.npy",
        source / "E_store_pred_log10.npy",
        source / "estore_pred_log10.npy",
    ]
    damask = [
        source / "E_store_proxy_log10.npy",
        source / "proxy_targets" / "final_increment" / "E_store_proxy_log10.npy",
        source / "pipeline_output" / "proxy_targets" / "final_increment" / "E_store_proxy_log10.npy",
    ]
    if mode == "surrogate":
        return first_existing(surrogate)
    if mode == "damask":
        return first_existing(damask)
    return first_existing(surrogate + damask)


def resolve_feature(source: Path, x_base: Optional[str], feature_dir: Optional[str]) -> Optional[Path]:
    if x_base:
        p = Path(x_base)
        if p.exists():
            return p
    if feature_dir:
        p = Path(feature_dir)
        if p.exists():
            return p
    candidates = [
        source / "x_base.npy",
        source / "x.npy",
        source / "features.npy",
        source / "allfast.npy",
        source / "x_base.npz",
        source / "features.npz",
        source / "allfast.npz",
        source / "useful_fast_channels.npz",
        source / "features",
        source / "allfast",
        source / "useful_fast_channels",
        source / "damask_input" / "features.npz",
        source / "damask_input" / "allfast.npz",
    ]
    return first_existing(candidates)


def resize_chw_and_mask(x: np.ndarray, masks: List[np.ndarray], size: int) -> Tuple[np.ndarray, List[np.ndarray]]:
    if size <= 0:
        return x, masks
    h, w = x.shape[-2:]
    if h == size and w == size:
        return x, masks
    import cv2
    xr = np.stack([cv2.resize(x[c], (size, size), interpolation=cv2.INTER_LINEAR) for c in range(x.shape[0])], axis=0)
    mr = [cv2.resize(m.astype(np.float32), (size, size), interpolation=cv2.INTER_NEAREST).astype(np.float32) for m in masks]
    return xr.astype(np.float32), mr


def align_channels(x: np.ndarray, meta: Dict[str, Any]) -> Tuple[np.ndarray, List[str]]:
    warnings = []
    input_ch = int(meta["input_ch"])
    base_need = input_ch - 4
    c = x.shape[0]

    if c > base_need:
        warnings.append(f"feature channels {c} > required base {base_need}; truncated.")
        x = x[:base_need]
    elif c < base_need:
        warnings.append(f"feature channels {c} < required base {base_need}; padded zeros.")
        pad = np.zeros((base_need - c, x.shape[1], x.shape[2]), dtype=np.float32)
        x = np.concatenate([x, pad], axis=0)

    mean = np.asarray(meta.get("mean", [0.0] * base_need), dtype=np.float32)
    std = np.asarray(meta.get("std", [1.0] * base_need), dtype=np.float32)
    if len(mean) < base_need:
        mean = np.pad(mean, (0, base_need - len(mean)), constant_values=0.0)
    if len(std) < base_need:
        std = np.pad(std, (0, base_need - len(std)), constant_values=1.0)
    x = (x - mean[:base_need, None, None]) / (std[:base_need, None, None] + 1e-6)
    x = np.nan_to_num(x, nan=0.0, posinf=8.0, neginf=-8.0).astype(np.float32)
    return x, warnings


# model copied from training script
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
        new = torch.sigmoid(logits[:, 0:1])
        erase = torch.sigmoid(logits[:, 1:2])
        srx = torch.sigmoid(logits[:, 2:3])
        keep = pre_gb.clamp(0, 1) * (1 - erase)
        final = 1 - (1 - keep) * (1 - new)
        return {"logits": logits, "new": new, "erase": erase, "srx": srx, "keep": keep, "final": final.clamp(1e-5, 1 - 1e-5)}


def save_png(path: Path, arr: np.ndarray, cmap: str = "viridis") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(4, 4))
    plt.imshow(arr, cmap=cmap)
    plt.axis("off")
    plt.tight_layout(pad=0)
    plt.savefig(path, dpi=150)
    plt.close()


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--source-dir", default=None)
    ap.add_argument("--labels", default=None)
    ap.add_argument("--estore-log10", default=None)
    ap.add_argument("--x-base", default=None, help="x_base.npy/.npz or feature directory. Strongly recommended.")
    ap.add_argument("--feature-dir", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--log10-mode", choices=["auto", "surrogate", "damask"], default="auto")
    ap.add_argument("--target-fractions", nargs="*", type=float, default=[0.05, 0.10, 0.20, 0.40, 0.60, 0.80, 0.99])
    ap.add_argument("--temperature", type=float, default=1300.0)
    ap.add_argument("--target-size", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--final-threshold", type=float, default=0.40)
    ap.add_argument("--threshold-mode", choices=["fixed", "quantile"], default="fixed")
    ap.add_argument("--decode-quantile", type=float, default=0.96)
    ap.add_argument("--min-area", type=int, default=8)
    args = ap.parse_args()

    source = find_source_root(Path(args.source_dir)) if args.source_dir else Path.cwd()
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute() and args.source_dir:
        out_dir = source / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    labels_path = resolve_labels(source, args.labels)
    estore_path = resolve_estore(source, args.log10_mode, args.estore_log10)
    feature_path = resolve_feature(source, args.x_base, args.feature_dir)

    ckpt = torch.load(args.ckpt, map_location="cpu")
    meta = ckpt.get("meta", {})
    train_args = ckpt.get("args", {})
    input_ch = int(meta.get("input_ch"))
    base_ch = int(train_args.get("base_ch", 32))

    labels = np.load(labels_path)
    pre_gb = boundary_from_labels(labels)

    if feature_path is None:
        raise FileNotFoundError(
            "No multichannel feature file found. V10 needs x_base/features/allfast.\n"
            "Please pass --x-base or --feature-dir. Only labels.npy + pred_log10.npy is not enough for V10."
        )

    x_base, feature_names = load_feature_file(feature_path)

    # 如果有 estore，优先只用于 debug 显示，不强行拼通道，避免破坏训练通道顺序。
    estore = None
    if estore_path is not None and estore_path.exists():
        try:
            estore = np.load(estore_path).astype(np.float32)
        except Exception:
            estore = None

    x_base, [pre_gb] = resize_chw_and_mask(x_base, [pre_gb], int(args.target_size))
    x_base, warnings = align_channels(x_base, meta)

    h, w = pre_gb.shape
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    model = V10ComposedUNet(input_ch, base_ch).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    index = {
        "version": "v10_composed",
        "source_dir": str(source),
        "labels": str(labels_path),
        "estore": str(estore_path) if estore_path else None,
        "feature_path": str(feature_path),
        "warnings": warnings,
        "fractions": [],
    }

    for f in args.target_fractions:
        temp_norm = (float(args.temperature) - 1300.0) / 300.0
        runtime = np.stack([
            np.full((h, w), float(np.clip(f, 0, 1)), dtype=np.float32),
            np.full((h, w), temp_norm, dtype=np.float32),
            pre_gb.astype(np.float32),
            (1.0 - pre_gb).astype(np.float32),
        ], axis=0)
        x = np.concatenate([x_base, runtime], axis=0)[None]
        xt = torch.from_numpy(x.astype(np.float32)).to(device)
        pret = torch.from_numpy(pre_gb[None, None].astype(np.float32)).to(device)

        with torch.no_grad():
            out = model(xt, pret)

        final_prob = out["final"][0, 0].detach().cpu().numpy()
        new_prob = out["new"][0, 0].detach().cpu().numpy()
        erase_prob = out["erase"][0, 0].detach().cpu().numpy()
        srx_prob = out["srx"][0, 0].detach().cpu().numpy()

        if args.threshold_mode == "quantile":
            thr = float(np.quantile(final_prob, args.decode_quantile))
        else:
            thr = float(args.final_threshold)
        final_bin = (final_prob > thr).astype(np.uint8)

        fd = out_dir / f"fraction_{f:.3f}"
        fd.mkdir(parents=True, exist_ok=True)
        np.save(fd / "final_prob.npy", final_prob.astype(np.float32))
        np.save(fd / "final_boundary.npy", final_bin.astype(np.uint8))
        np.save(fd / "new_prob.npy", new_prob.astype(np.float32))
        np.save(fd / "erase_prob.npy", erase_prob.astype(np.float32))
        np.save(fd / "srx_prob.npy", srx_prob.astype(np.float32))
        np.save(fd / "pre_gb.npy", pre_gb.astype(np.float32))

        save_png(fd / "final_boundary.png", final_bin, "gray")
        save_png(fd / "final_prob.png", final_prob, "viridis")
        save_png(fd / "new_prob.png", new_prob, "viridis")
        save_png(fd / "erase_prob.png", erase_prob, "magma")
        save_png(fd / "srx_prob.png", srx_prob, "viridis")

        debug_panels = []
        if estore is not None:
            e = estore
            if e.shape != pre_gb.shape:
                try:
                    import cv2
                    e = cv2.resize(e, (pre_gb.shape[1], pre_gb.shape[0]), interpolation=cv2.INTER_LINEAR)
                except Exception:
                    e = x_base[0]
            debug_panels.append(("input E/log10", e, "viridis"))
        else:
            debug_panels.append(("input ch0", x_base[0], "viridis"))
        debug_panels += [
            ("pre GB", pre_gb, "gray"),
            ("SRX prob", srx_prob, "viridis"),
            ("new prob", new_prob, "viridis"),
            ("erase prob", erase_prob, "magma"),
            ("final prob", final_prob, "viridis"),
            (f"final thr={thr:.3f}", final_bin, "gray"),
        ]
        save_debug(fd / "debug.png", debug_panels)

        item = {
            "fraction": float(f),
            "threshold": thr,
            "dir": str(fd),
            "final_boundary": str(fd / "final_boundary.npy"),
            "final_prob": str(fd / "final_prob.npy"),
            "debug": str(fd / "debug.png"),
            "gb_ratio": float(final_bin.mean()),
        }
        with open(fd / "summary.json", "w", encoding="utf-8") as fp:
            json.dump(item, fp, ensure_ascii=False, indent=2)
        index["fractions"].append(item)
        print(f"[DONE] f={f:.3f} thr={thr:.3f} gb_ratio={final_bin.mean():.4f} -> {fd}")

    with open(out_dir / "index.json", "w", encoding="utf-8") as fp:
        json.dump(index, fp, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
