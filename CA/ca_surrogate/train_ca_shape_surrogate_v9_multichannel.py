#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
train_ca_shape_surrogate_v9_multichannel.py

V9 目标：
  不再只使用 labels.npy + pred_log10.npy。
  直接读取 build_ca_shape_v9_multichannel_dataset.py 生成的多通道数据集：
    - allfast 41 通道
    - DAMASK / surrogate E_store 派生通道
    - 晶粒级 E_store 统计通道
    - 晶界/三重点/高能区耦合通道
    - 运行时追加 target_fraction 条件通道

输入：
  manifest.csv，里面每一行是：
    x_path: x_damask.npz / x_pred.npz
    y_path: y.npz
    target_fraction / actual_fraction
    split

输出：
  out-dir\
    best_model.pth
    last_model.pth
    train_config.json
    channel_stats.npz
    train_log.csv
    vis\epoch_xxxx.png

推荐命令：
  conda activate grains
  cd D:\code\grain_web\CA

  python .\ca_surrogate\train_ca_shape_surrogate_v9_multichannel.py `
    --manifest "D:\ca_dataset\ca_shape_v9_multichannel\manifest.csv" `
    --data-root "D:\ca_dataset\ca_shape_v9_multichannel" `
    --out-dir ".\runs\ca_surrogate\ca_shape_v9_multichannel_b32_e160" `
    --source-name damask `
    --epochs 160 `
    --batch-size 2 `
    --crop-size 256 `
    --base-ch 32 `
    --lr 1e-4 `
    --device cuda `
    --amp `
    --num-workers 0 `
    --vis-every 5 `
    --eval-every 1

说明：
  如果显存足够，可以 --batch-size 4。
  如果想让模型同时适配 DAMASK E 和 surrogate pred E，构建数据集时要 --include-pred，
  然后训练时把 --source-name 改成 all。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import time
from collections import defaultdict, OrderedDict
from pathlib import Path
from typing import Any

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:
    plt = None

try:
    from tqdm import tqdm
except Exception:
    tqdm = None

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler


# -------------------------
# small utils
# -------------------------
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


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def as_path(p: str | Path, data_root: Path | None = None) -> Path:
    p = Path(str(p))
    if p.is_absolute():
        return p
    if data_root is None:
        return p
    return data_root / p


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def progress(iterable, desc: str = ""):
    if tqdm is None:
        return iterable
    return tqdm(iterable, desc=desc)


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def safe_float(x, default=0.0) -> float:
    try:
        return float(x)
    except Exception:
        return float(default)


# -------------------------
# manifest filtering
# -------------------------
def filter_rows(
    rows: list[dict[str, str]],
    split: str,
    source_name: str,
    target_fractions: list[float] | None,
) -> list[dict[str, str]]:
    out = []
    tf_set = None
    if target_fractions:
        tf_set = {round(float(x), 3) for x in target_fractions}

    for r in rows:
        if str(r.get("split", "")).lower() != split.lower():
            continue

        sn = str(r.get("source_name", "damask")).lower()
        if source_name != "all" and sn != source_name.lower():
            continue

        if tf_set is not None:
            f = round(safe_float(r.get("target_fraction", 0)), 3)
            if f not in tf_set:
                continue

        out.append(r)
    return out


def infer_channel_count_from_manifest(rows: list[dict[str, str]], data_root: Path) -> int:
    if not rows:
        raise RuntimeError("empty manifest rows")
    p = as_path(rows[0]["x_path"], data_root)
    arr = np.load(p)["x"]
    return int(arr.shape[0])


# -------------------------
# channel stats
# -------------------------
def compute_channel_stats(
    rows: list[dict[str, str]],
    data_root: Path,
    out_path: Path,
    sample_pixels_per_x: int = 20000,
    seed: int = 2026,
    force: bool = False,
) -> dict[str, np.ndarray]:
    """
    为 x 文件计算每通道 mean/std。
    注意：同一个 x_path 会对应多个 fraction，所以这里只对 unique x_path 计算。
    为了速度，每个 x 随机抽 sample_pixels_per_x 个像素。
    """
    if out_path.exists() and not force:
        d = np.load(out_path)
        return {"mean": d["mean"].astype(np.float32), "std": d["std"].astype(np.float32)}

    rng = np.random.default_rng(seed)
    x_paths = []
    seen = set()
    for r in rows:
        p = as_path(r["x_path"], data_root)
        s = str(p)
        if s not in seen:
            seen.add(s)
            x_paths.append(p)

    if not x_paths:
        raise RuntimeError("no x paths for stats")

    sum_c = None
    sum2_c = None
    count = 0

    for p in progress(x_paths, desc="[stats]"):
        x = np.load(p)["x"].astype(np.float32)  # C,H,W
        c, h, w = x.shape
        n = h * w
        m = min(int(sample_pixels_per_x), n)
        idx = rng.choice(n, size=m, replace=False) if m < n else np.arange(n)
        xs = x.reshape(c, n)[:, idx]
        xs = np.nan_to_num(xs, nan=0.0, posinf=0.0, neginf=0.0)

        if sum_c is None:
            sum_c = np.zeros(c, dtype=np.float64)
            sum2_c = np.zeros(c, dtype=np.float64)

        sum_c += xs.sum(axis=1, dtype=np.float64)
        sum2_c += (xs.astype(np.float64) ** 2).sum(axis=1)
        count += xs.shape[1]

    mean = (sum_c / max(count, 1)).astype(np.float32)
    var = (sum2_c / max(count, 1)) - mean.astype(np.float64) ** 2
    std = np.sqrt(np.maximum(var, 1e-8)).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, mean=mean, std=std, unique_x_paths=np.array([str(p) for p in x_paths]))
    return {"mean": mean, "std": std}


# -------------------------
# dataset
# -------------------------
class SmallLRU:
    def __init__(self, max_items: int = 0):
        self.max_items = int(max_items)
        self.cache = OrderedDict()

    def get(self, key: str):
        if self.max_items <= 0:
            return None
        if key in self.cache:
            v = self.cache.pop(key)
            self.cache[key] = v
            return v
        return None

    def put(self, key: str, value):
        if self.max_items <= 0:
            return
        if key in self.cache:
            self.cache.pop(key)
        self.cache[key] = value
        while len(self.cache) > self.max_items:
            self.cache.popitem(last=False)


class CAShapeV9Dataset(Dataset):
    """
    返回：
      x: FloatTensor, shape=(C+runtime_C,H,W)
      y: FloatTensor, shape=(4,H,W)
         channel 0: final_gb
         channel 1: srx
         channel 2: new_gb
         channel 3: erase_gb
    """
    def __init__(
        self,
        rows: list[dict[str, str]],
        data_root: Path,
        stats: dict[str, np.ndarray],
        crop_size: int = 256,
        train: bool = True,
        augment: bool = True,
        cache_x_items: int = 0,
        normalize_clip: float = 6.0,
        temperature: float = 1300.0,
    ):
        self.rows = rows
        self.data_root = data_root
        self.mean = stats["mean"].astype(np.float32)
        self.std = stats["std"].astype(np.float32)
        self.crop_size = int(crop_size)
        self.train = bool(train)
        self.augment = bool(augment and train)
        self.cache = SmallLRU(cache_x_items)
        self.normalize_clip = float(normalize_clip)
        self.temperature = float(temperature)

    def __len__(self):
        return len(self.rows)

    def _load_x_raw(self, p: Path) -> np.ndarray:
        key = str(p)
        x = self.cache.get(key)
        if x is not None:
            return x.copy()
        x = np.load(p)["x"].astype(np.float32)
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        self.cache.put(key, x)
        return x.copy()

    def _runtime_channels(self, h: int, w: int, frac: float) -> np.ndarray:
        f = float(np.clip(frac, 0.0, 1.0))
        temp_norm = (self.temperature - 1300.0) / 300.0
        chans = [
            np.full((h, w), f, np.float32),
            np.full((h, w), math.sqrt(max(f, 0.0)), np.float32),
            np.full((h, w), 1.0 - f, np.float32),
            np.full((h, w), temp_norm, np.float32),
        ]
        return np.stack(chans, axis=0).astype(np.float32)

    def _prepare_x(self, x: np.ndarray, frac: float) -> np.ndarray:
        if x.shape[0] != self.mean.shape[0]:
            raise RuntimeError(f"x channels={x.shape[0]} but stats channels={self.mean.shape[0]}")
        x = (x - self.mean[:, None, None]) / self.std[:, None, None]
        if self.normalize_clip > 0:
            x = np.clip(x, -self.normalize_clip, self.normalize_clip)
        _, h, w = x.shape
        rt = self._runtime_channels(h, w, frac)
        x = np.concatenate([x, rt], axis=0)
        return x.astype(np.float32)

    def _load_y(self, p: Path) -> np.ndarray:
        d = np.load(p)
        # 兼容不同版本 y npz
        final_gb = d["y_final_gb"] if "y_final_gb" in d else d["final_gb"]
        srx = d["y_srx"] if "y_srx" in d else d["srx"]
        new_gb = d["y_new_gb"] if "y_new_gb" in d else np.zeros_like(final_gb)
        erase_gb = d["y_erase_gb"] if "y_erase_gb" in d else np.zeros_like(final_gb)

        y = np.stack([
            final_gb.astype(np.float32),
            srx.astype(np.float32),
            new_gb.astype(np.float32),
            erase_gb.astype(np.float32),
        ], axis=0)
        y = (y > 0.5).astype(np.float32)
        return y

    def _crop(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        c, h, w = x.shape
        cs = int(self.crop_size)
        if cs <= 0 or (h <= cs and w <= cs):
            return x, y

        if h < cs or w < cs:
            pad_h = max(0, cs - h)
            pad_w = max(0, cs - w)
            x = np.pad(x, ((0, 0), (0, pad_h), (0, pad_w)), mode="edge")
            y = np.pad(y, ((0, 0), (0, pad_h), (0, pad_w)), mode="edge")
            h, w = x.shape[1:]

        if self.train:
            top = random.randint(0, h - cs)
            left = random.randint(0, w - cs)
        else:
            top = (h - cs) // 2
            left = (w - cs) // 2

        return x[:, top:top+cs, left:left+cs], y[:, top:top+cs, left:left+cs]

    def _augment(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if not self.augment:
            return x, y

        if random.random() < 0.5:
            x = x[:, :, ::-1]
            y = y[:, :, ::-1]
        if random.random() < 0.5:
            x = x[:, ::-1, :]
            y = y[:, ::-1, :]

        k = random.randint(0, 3)
        if k:
            x = np.rot90(x, k=k, axes=(1, 2))
            y = np.rot90(y, k=k, axes=(1, 2))

        return x.copy(), y.copy()

    def __getitem__(self, idx: int):
        r = self.rows[idx]
        x_path = as_path(r["x_path"], self.data_root)
        y_path = as_path(r["y_path"], self.data_root)
        frac = safe_float(r.get("target_fraction", r.get("actual_fraction", 0.0)), 0.0)

        x = self._load_x_raw(x_path)
        x = self._prepare_x(x, frac)
        y = self._load_y(y_path)

        if x.shape[-2:] != y.shape[-2:]:
            raise RuntimeError(f"shape mismatch x={x.shape} y={y.shape}, row={r}")

        x, y = self._crop(x, y)
        x, y = self._augment(x, y)

        return {
            "x": torch.from_numpy(np.ascontiguousarray(x)),
            "y": torch.from_numpy(np.ascontiguousarray(y)),
            "fraction": torch.tensor(frac, dtype=torch.float32),
            "key": r.get("key", ""),
            "source_name": r.get("source_name", ""),
        }


# -------------------------
# model
# -------------------------
def gn_groups(ch: int) -> int:
    for g in [8, 4, 2, 1]:
        if ch % g == 0:
            return g
    return 1


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(gn_groups(out_ch), out_ch),
            nn.SiLU(inplace=True),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(gn_groups(out_ch), out_ch),
        )
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.net(x) + self.skip(x))


class Down(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        self.block = ResBlock(in_ch, out_ch, dropout=dropout)
        self.down = nn.Conv2d(out_ch, out_ch, 3, stride=2, padding=1)

    def forward(self, x):
        y = self.block(x)
        return y, self.down(y)


class Up(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        self.block = ResBlock(in_ch + skip_ch, out_ch, dropout=dropout)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.block(x)


class UNetV9(nn.Module):
    def __init__(self, in_ch: int, base_ch: int = 32, out_ch: int = 4, dropout: float = 0.05):
        super().__init__()
        b = int(base_ch)
        self.d1 = Down(in_ch, b, dropout=dropout)
        self.d2 = Down(b, b * 2, dropout=dropout)
        self.d3 = Down(b * 2, b * 4, dropout=dropout)
        self.d4 = Down(b * 4, b * 8, dropout=dropout)

        self.mid = nn.Sequential(
            ResBlock(b * 8, b * 8, dropout=dropout),
            ResBlock(b * 8, b * 8, dropout=dropout),
        )

        self.u3 = Up(b * 8, b * 8, b * 4, dropout=dropout)
        self.u2 = Up(b * 4, b * 4, b * 2, dropout=dropout)
        self.u1 = Up(b * 2, b * 2, b, dropout=dropout)
        self.u0 = Up(b, b, b, dropout=dropout)

        self.head = nn.Sequential(
            nn.Conv2d(b, b, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(b, out_ch, 1),
        )

    def forward(self, x):
        s1, x = self.d1(x)
        s2, x = self.d2(x)
        s3, x = self.d3(x)
        s4, x = self.d4(x)
        x = self.mid(x)
        x = self.u3(x, s4)
        x = self.u2(x, s3)
        x = self.u1(x, s2)
        x = self.u0(x, s1)
        return self.head(x)


# -------------------------
# loss / metrics
# -------------------------
def dice_loss_from_logits(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    prob = torch.sigmoid(logits)
    dims = tuple(range(1, prob.ndim))
    inter = (prob * target).sum(dims)
    den = prob.sum(dims) + target.sum(dims)
    dice = (2 * inter + eps) / (den + eps)
    return 1.0 - dice.mean()


def balanced_bce_with_logits(
    logits: torch.Tensor,
    target: torch.Tensor,
    pos_clip: float = 30.0,
    min_pos_weight: float = 1.0,
) -> torch.Tensor:
    with torch.no_grad():
        pos = target.sum()
        total = torch.tensor(float(target.numel()), device=target.device)
        neg = total - pos
        pw = neg / (pos + 1e-6)
        pw = torch.clamp(pw, min=float(min_pos_weight), max=float(pos_clip))
    return F.binary_cross_entropy_with_logits(logits, target, pos_weight=pw)


def channel_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    weight: float,
    pos_clip: float,
    bce_ratio: float = 0.55,
) -> torch.Tensor:
    bce = balanced_bce_with_logits(logits, target, pos_clip=pos_clip)
    dl = dice_loss_from_logits(logits, target)
    return float(weight) * (bce_ratio * bce + (1.0 - bce_ratio) * dl)


def compute_loss(logits: torch.Tensor, y: torch.Tensor, args) -> tuple[torch.Tensor, dict[str, float]]:
    # channel 0 final, 1 srx, 2 new, 3 erase
    lf = channel_loss(logits[:, 0], y[:, 0], args.lambda_final, args.pos_clip_final, args.bce_ratio)
    ls = channel_loss(logits[:, 1], y[:, 1], args.lambda_srx, args.pos_clip_srx, args.bce_ratio)
    ln = channel_loss(logits[:, 2], y[:, 2], args.lambda_new, args.pos_clip_new, args.bce_ratio)
    le = channel_loss(logits[:, 3], y[:, 3], args.lambda_erase, args.pos_clip_erase, args.bce_ratio)

    # 一致性约束：
    # final 应该能覆盖 new，但 erase 不应出现在 final。
    prob = torch.sigmoid(logits)
    consistency_new = F.relu(prob[:, 2] - prob[:, 0]).mean()
    consistency_erase = (prob[:, 3] * prob[:, 0]).mean()

    loss = lf + ls + ln + le + args.lambda_consistency * (consistency_new + consistency_erase)

    parts = {
        "loss_final": float(lf.detach().cpu()),
        "loss_srx": float(ls.detach().cpu()),
        "loss_new": float(ln.detach().cpu()),
        "loss_erase": float(le.detach().cpu()),
        "loss_consistency": float((consistency_new + consistency_erase).detach().cpu()),
        "loss": float(loss.detach().cpu()),
    }
    return loss, parts


def f1_score_np(prob: np.ndarray, gt: np.ndarray, thr: float) -> float:
    pred = prob >= thr
    gt = gt > 0.5
    tp = np.logical_and(pred, gt).sum()
    fp = np.logical_and(pred, ~gt).sum()
    fn = np.logical_and(~pred, gt).sum()
    return float((2 * tp) / max(2 * tp + fp + fn, 1))


def dice_np(prob: np.ndarray, gt: np.ndarray, thr: float = 0.5) -> float:
    return f1_score_np(prob, gt, thr)


def best_f1_sweep(prob: np.ndarray, gt: np.ndarray, thrs: np.ndarray) -> tuple[float, float]:
    best = -1.0
    best_thr = float(thrs[0])
    for t in thrs:
        v = f1_score_np(prob, gt, float(t))
        if v > best:
            best = v
            best_thr = float(t)
    return float(best), float(best_thr)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, args) -> dict[str, float]:
    model.eval()
    thrs = np.linspace(args.sweep_min, args.sweep_max, args.sweep_steps)

    accum = defaultdict(list)
    val_loss = []

    for batch in progress(loader, desc="val"):
        x = batch["x"].to(device, non_blocking=True)
        y = batch["y"].to(device, non_blocking=True)

        logits = model(x)
        loss, _ = compute_loss(logits, y, args)
        val_loss.append(float(loss.detach().cpu()))

        prob = torch.sigmoid(logits).detach().cpu().numpy()
        yy = y.detach().cpu().numpy()

        for b in range(prob.shape[0]):
            # fixed
            accum["final_fixed"].append(f1_score_np(prob[b, 0], yy[b, 0], args.eval_threshold))
            accum["srx_fixed"].append(dice_np(prob[b, 1], yy[b, 1], args.srx_threshold))
            accum["new_fixed"].append(f1_score_np(prob[b, 2], yy[b, 2], args.eval_threshold))
            accum["erase_fixed"].append(f1_score_np(prob[b, 3], yy[b, 3], args.eval_threshold))

            # sweep
            bf, bt = best_f1_sweep(prob[b, 0], yy[b, 0], thrs)
            bn, bnt = best_f1_sweep(prob[b, 2], yy[b, 2], thrs)
            be, bet = best_f1_sweep(prob[b, 3], yy[b, 3], thrs)
            accum["final_sweep"].append(bf)
            accum["final_best_thr"].append(bt)
            accum["new_sweep"].append(bn)
            accum["new_best_thr"].append(bnt)
            accum["erase_sweep"].append(be)
            accum["erase_best_thr"].append(bet)

    out = {k: float(np.mean(v)) if v else 0.0 for k, v in accum.items()}
    out["val_loss"] = float(np.mean(val_loss)) if val_loss else 0.0

    # 主评分：仍以最终边界为核心，同时约束 new/erase/srx
    out["score"] = (
        0.52 * out.get("final_sweep", 0.0)
        + 0.22 * out.get("new_sweep", 0.0)
        + 0.14 * out.get("erase_sweep", 0.0)
        + 0.12 * out.get("srx_fixed", 0.0)
    )
    return out


# -------------------------
# visualization
# -------------------------
def load_channel_names(row: dict[str, str], data_root: Path) -> list[str]:
    p = as_path(row.get("x_channels_path", ""), data_root)
    if p.exists():
        return [x.strip() for x in p.read_text(encoding="utf-8", errors="ignore").splitlines() if x.strip()]
    # fallback
    x = np.load(as_path(row["x_path"], data_root))["x"]
    return [f"ch_{i}" for i in range(x.shape[0])]


def find_channel(names: list[str], candidates: list[str]) -> int | None:
    lower = [n.lower() for n in names]
    for c in candidates:
        c = c.lower()
        for i, n in enumerate(lower):
            if n == c or n.endswith(c):
                return i
    for c in candidates:
        c = c.lower()
        for i, n in enumerate(lower):
            if c in n:
                return i
    return None


def prepare_full_x_for_row(row, data_root, stats, temperature, normalize_clip=6.0):
    x = np.load(as_path(row["x_path"], data_root))["x"].astype(np.float32)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    mean = stats["mean"].astype(np.float32)
    std = stats["std"].astype(np.float32)
    x_norm = (x - mean[:, None, None]) / std[:, None, None]
    if normalize_clip > 0:
        x_norm = np.clip(x_norm, -normalize_clip, normalize_clip)
    f = safe_float(row.get("target_fraction", 0), 0)
    h, w = x.shape[-2:]
    temp_norm = (float(temperature) - 1300.0) / 300.0
    rt = np.stack([
        np.full((h, w), f, np.float32),
        np.full((h, w), math.sqrt(max(f, 0.0)), np.float32),
        np.full((h, w), 1.0 - f, np.float32),
        np.full((h, w), temp_norm, np.float32),
    ], axis=0)
    return x, np.concatenate([x_norm, rt], axis=0).astype(np.float32)


@torch.no_grad()
def save_visualization(model, rows, data_root, stats, out_path: Path, device, args, max_rows=6):
    if plt is None or not rows:
        return
    model.eval()

    chosen = []
    # 尽量取不同 fraction
    used_f = set()
    for r in rows:
        f = round(safe_float(r.get("target_fraction", 0)), 2)
        if f not in used_f:
            chosen.append(r)
            used_f.add(f)
        if len(chosen) >= max_rows:
            break
    if len(chosen) < max_rows:
        chosen = rows[:max_rows]

    n = len(chosen)
    cols = 8
    fig, axes = plt.subplots(n, cols, figsize=(cols * 2.25, n * 2.25))
    if n == 1:
        axes = axes[None, :]

    for i, r in enumerate(chosen):
        raw_x, x_in = prepare_full_x_for_row(r, data_root, stats, args.temperature, args.normalize_clip)
        names = load_channel_names(r, data_root)
        y = np.load(as_path(r["y_path"], data_root))
        gt_final = (y["y_final_gb"] if "y_final_gb" in y else y["final_gb"]).astype(np.float32)
        gt_srx = (y["y_srx"] if "y_srx" in y else y["srx"]).astype(np.float32)

        xt = torch.from_numpy(x_in[None]).to(device)
        logits = model(xt)
        prob = torch.sigmoid(logits)[0].detach().cpu().numpy()

        idx_e = find_channel(names, ["ca__E_norm01", "e_norm01", "ca__E_log10", "e_log10"])
        idx_gb = find_channel(names, ["base__GB_mask", "gb_mask"])
        e_img = raw_x[idx_e] if idx_e is not None else raw_x[0]
        gb_img = raw_x[idx_gb] if idx_gb is not None else gt_final

        pred_final = prob[0] >= args.eval_threshold
        pred_new = prob[2] >= args.eval_threshold
        pred_erase = prob[3] >= args.eval_threshold
        diff = np.zeros((*gt_final.shape, 3), dtype=np.float32)
        hit = pred_final & (gt_final > 0.5)
        miss = (~pred_final) & (gt_final > 0.5)
        extra = pred_final & ~(gt_final > 0.5)
        diff[..., 1] = hit.astype(np.float32)
        diff[..., 0] = extra.astype(np.float32)
        diff[..., 2] = miss.astype(np.float32)

        imgs = [
            (gt_final, f"GT final f={safe_float(r.get('target_fraction')):.2f}", "gray"),
            (pred_final.astype(np.float32), f"Pred final thr={args.eval_threshold:.2f}", "gray"),
            (diff, "diff R extra G hit B miss", None),
            (e_img, "E/input channel", "viridis"),
            (gb_img, "input GB", "gray"),
            (prob[0], "final prob", "viridis"),
            (prob[1], "SRX prob", "viridis"),
            ((pred_new.astype(np.float32) - pred_erase.astype(np.float32)), "new - erase", "coolwarm"),
        ]
        for j, (img, title, cmap) in enumerate(imgs):
            ax = axes[i, j]
            ax.imshow(img, cmap=cmap) if cmap is not None else ax.imshow(img)
            ax.set_title(title, fontsize=8)
            ax.axis("off")

    fig.suptitle(f"Epoch {args._current_epoch:04d} | red=extra green=hit blue=miss", fontsize=12)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


# -------------------------
# checkpoint
# -------------------------
def save_checkpoint(path: Path, model, optimizer, scaler, epoch: int, best_score: float, args, stats, extra: dict[str, Any] | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    obj = {
        "epoch": int(epoch),
        "best_score": float(best_score),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "args": vars(args).copy(),
        "stats_mean": stats["mean"].astype(np.float32),
        "stats_std": stats["std"].astype(np.float32),
        "runtime_channels": [
            "cond__target_fraction",
            "cond__sqrt_fraction",
            "cond__one_minus_fraction",
            "cond__temperature_norm",
        ],
        "head_channels": ["final_gb", "srx", "new_gb", "erase_gb"],
        "extra": extra or {},
    }
    # argparse 里的 Path 不能直接序列化，但 torch.save 可以；为了保险转字符串
    for k, v in list(obj["args"].items()):
        if isinstance(v, Path):
            obj["args"][k] = str(v)
    torch.save(obj, path)


# -------------------------
# train
# -------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--data-root", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)

    p.add_argument("--source-name", default="damask", choices=["damask", "pred", "all"])
    p.add_argument("--target-fractions", nargs="*", type=float, default=None)

    p.add_argument("--epochs", type=int, default=160)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--crop-size", type=int, default=256)
    p.add_argument("--base-ch", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--device", default="cuda")
    p.add_argument("--amp", action="store_true")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--temperature", type=float, default=1300.0)

    p.add_argument("--stats-sample-pixels", type=int, default=20000)
    p.add_argument("--recompute-stats", action="store_true")
    p.add_argument("--normalize-clip", type=float, default=6.0)
    p.add_argument("--cache-x-items", type=int, default=0)

    p.add_argument("--balance-fractions", action="store_true")
    p.add_argument("--eval-every", type=int, default=1)
    p.add_argument("--vis-every", type=int, default=5)
    p.add_argument("--vis-cases", type=int, default=6)
    p.add_argument("--save-every", type=int, default=0)

    # losses
    p.add_argument("--lambda-final", type=float, default=2.2)
    p.add_argument("--lambda-srx", type=float, default=0.55)
    p.add_argument("--lambda-new", type=float, default=1.15)
    p.add_argument("--lambda-erase", type=float, default=0.85)
    p.add_argument("--lambda-consistency", type=float, default=0.12)
    p.add_argument("--bce-ratio", type=float, default=0.55)

    p.add_argument("--pos-clip-final", type=float, default=25.0)
    p.add_argument("--pos-clip-srx", type=float, default=8.0)
    p.add_argument("--pos-clip-new", type=float, default=35.0)
    p.add_argument("--pos-clip-erase", type=float, default=35.0)

    # eval thresholds
    p.add_argument("--eval-threshold", type=float, default=0.50)
    p.add_argument("--srx-threshold", type=float, default=0.50)
    p.add_argument("--sweep-min", type=float, default=0.20)
    p.add_argument("--sweep-max", type=float, default=0.80)
    p.add_argument("--sweep-steps", type=int, default=13)

    p.add_argument("--resume", type=Path, default=None)
    return p.parse_args()


def make_weighted_sampler(rows: list[dict[str, str]]):
    cnt = defaultdict(int)
    keys = []
    for r in rows:
        f = round(safe_float(r.get("target_fraction", 0)), 2)
        keys.append(f)
        cnt[f] += 1
    weights = np.array([1.0 / max(cnt[k], 1) for k in keys], dtype=np.float64)
    weights = weights / weights.mean()
    return WeightedRandomSampler(weights=torch.DoubleTensor(weights), num_samples=len(rows), replacement=True)


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "vis").mkdir(parents=True, exist_ok=True)

    seed_everything(args.seed)
    torch.backends.cudnn.benchmark = True

    all_rows = load_csv(args.manifest)
    train_rows = filter_rows(all_rows, "train", args.source_name, args.target_fractions)
    val_rows = filter_rows(all_rows, "val", args.source_name, args.target_fractions)

    if not train_rows:
        raise RuntimeError("No train rows. Check manifest/split/source-name/target-fractions.")
    if not val_rows:
        raise RuntimeError("No val rows. Check manifest/split/source-name/target-fractions.")

    stats_path = args.out_dir / "channel_stats.npz"
    stats = compute_channel_stats(
        train_rows,
        args.data_root,
        stats_path,
        sample_pixels_per_x=args.stats_sample_pixels,
        seed=args.seed,
        force=args.recompute_stats,
    )

    base_in_ch = infer_channel_count_from_manifest(train_rows, args.data_root)
    in_ch = base_in_ch + 4  # runtime condition channels

    write_json(args.out_dir / "train_config.json", {
        **{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "n_all_rows": len(all_rows),
        "n_train_rows": len(train_rows),
        "n_val_rows": len(val_rows),
        "base_input_channels": base_in_ch,
        "runtime_channels": 4,
        "model_input_channels": in_ch,
        "head_channels": ["final_gb", "srx", "new_gb", "erase_gb"],
    })

    print("[DATA]")
    print(f"  manifest: {args.manifest}")
    print(f"  train rows: {len(train_rows)}")
    print(f"  val rows  : {len(val_rows)}")
    print(f"  source    : {args.source_name}")
    print(f"  base C    : {base_in_ch}")
    print(f"  input C   : {in_ch} = base {base_in_ch} + runtime 4")
    print(f"  out dir   : {args.out_dir}")

    train_ds = CAShapeV9Dataset(
        train_rows,
        args.data_root,
        stats,
        crop_size=args.crop_size,
        train=True,
        augment=True,
        cache_x_items=args.cache_x_items,
        normalize_clip=args.normalize_clip,
        temperature=args.temperature,
    )
    val_ds = CAShapeV9Dataset(
        val_rows,
        args.data_root,
        stats,
        crop_size=args.crop_size,
        train=False,
        augment=False,
        cache_x_items=args.cache_x_items,
        normalize_clip=args.normalize_clip,
        temperature=args.temperature,
    )

    sampler = make_weighted_sampler(train_rows) if args.balance_fractions else None
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=max(1, min(args.batch_size, 4)),
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    model = UNetV9(in_ch=in_ch, base_ch=args.base_ch, out_ch=4, dropout=args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=bool(args.amp and device.type == "cuda"))

    start_epoch = 1
    best_score = -1e9
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"], strict=True)
        if ckpt.get("optimizer"):
            optimizer.load_state_dict(ckpt["optimizer"])
        if ckpt.get("scaler"):
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_score = float(ckpt.get("best_score", -1e9))
        print(f"[RESUME] {args.resume}, start_epoch={start_epoch}, best={best_score:.4f}")

    log_rows = []
    log_path = args.out_dir / "train_log.csv"

    for epoch in range(start_epoch, args.epochs + 1):
        args._current_epoch = epoch
        model.train()

        t0 = time.time()
        loss_meter = defaultdict(list)

        it = progress(train_loader, desc=f"train {epoch:04d}/{args.epochs:04d}")
        for batch in it:
            x = batch["x"].to(device, non_blocking=True)
            y = batch["y"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=bool(args.amp and device.type == "cuda")):
                logits = model(x)
                loss, parts = compute_loss(logits, y, args)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()

            for k, v in parts.items():
                loss_meter[k].append(float(v))

            if tqdm is not None:
                it.set_postfix({
                    "loss": f"{np.mean(loss_meter['loss']):.3f}",
                    "final": f"{np.mean(loss_meter['loss_final']):.3f}",
                    "srx": f"{np.mean(loss_meter['loss_srx']):.3f}",
                })

        train_loss = float(np.mean(loss_meter["loss"])) if loss_meter["loss"] else 0.0

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            metrics = evaluate(model, val_loader, device, args)
        else:
            metrics = {"score": best_score, "val_loss": 0.0}

        dt = time.time() - t0
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "time_sec": dt,
            **{k: float(v) for k, v in metrics.items()},
        }
        log_rows.append(row)
        save_csv(log_path, log_rows)

        score = float(metrics.get("score", -1e9))
        msg = (
            f"[EPOCH {epoch:04d}] "
            f"train={train_loss:.4f} val={metrics.get('val_loss', 0):.4f} "
            f"final_fixed={metrics.get('final_fixed', 0):.4f} "
            f"final_sweep={metrics.get('final_sweep', 0):.4f} "
            f"new={metrics.get('new_sweep', 0):.4f} "
            f"erase={metrics.get('erase_sweep', 0):.4f} "
            f"srx={metrics.get('srx_fixed', 0):.4f} "
            f"score={score:.4f} best={best_score:.4f}"
        )
        print(msg)

        save_checkpoint(args.out_dir / "last_model.pth", model, optimizer, scaler, epoch, best_score, args, stats, extra=metrics)

        if score > best_score:
            best_score = score
            save_checkpoint(args.out_dir / "best_model.pth", model, optimizer, scaler, epoch, best_score, args, stats, extra=metrics)
            print(f"[SAVE BEST] {args.out_dir / 'best_model.pth'}")

        if args.save_every and epoch % args.save_every == 0:
            save_checkpoint(args.out_dir / f"epoch_{epoch:04d}.pth", model, optimizer, scaler, epoch, best_score, args, stats, extra=metrics)

        if args.vis_every and (epoch % args.vis_every == 0 or epoch == 1):
            try:
                save_visualization(
                    model,
                    val_rows,
                    args.data_root,
                    stats,
                    args.out_dir / "vis" / f"epoch_{epoch:04d}.png",
                    device,
                    args,
                    max_rows=args.vis_cases,
                )
            except Exception as e:
                print(f"[WARN] visualization failed: {type(e).__name__}: {e}")

    print("\n[DONE]")
    print(f"best_model: {args.out_dir / 'best_model.pth'}")
    print(f"last_model: {args.out_dir / 'last_model.pth'}")
    print(f"log       : {log_path}")


if __name__ == "__main__":
    main()
