#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
train_ca_shape_surrogate_v9_fastcache.py

读取 build_ca_shape_v9_fast_cache.py 生成的 manifest_fast.csv 训练。
优势：
  - x_cache_path 是未压缩 .npy，避免每个 batch 解压 npz
  - x 已提前标准化，训练时只裁剪/增强/追加条件通道
  - y_cache_path 是 uint8 .npy，读取更快
  - 支持 num-workers / persistent-workers / prefetch-factor

推荐命令：
  conda activate grains
  cd D:\code\grain_web\CA

  python .\ca_surrogate\train_ca_shape_surrogate_v9_fastcache.py `
    --manifest-fast "D:\ca_dataset\ca_shape_v9_multichannel_fastcache\manifest_fast.csv" `
    --cache-root "D:\ca_dataset\ca_shape_v9_multichannel_fastcache" `
    --out-dir ".\runs\ca_surrogate\ca_shape_v9_fastcache_b32_e160" `
    --source-name damask `
    --epochs 160 `
    --batch-size 4 `
    --crop-size 256 `
    --base-ch 32 `
    --lr 1e-4 `
    --device cuda `
    --amp `
    --num-workers 2 `
    --prefetch-factor 2 `
    --cache-mmap-items 96 `
    --eval-every 1 `
    --vis-every 5
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from collections import defaultdict, OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

try:
    from tqdm import tqdm
except Exception:
    tqdm = None

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:
    plt = None


def progress(x, desc=""):
    return tqdm(x, desc=desc) if tqdm is not None else x


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save_csv(path: Path, rows: list[dict[str, Any]], fieldnames=None):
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


def as_path(p: str | Path, root: Path) -> Path:
    p = Path(str(p))
    return p if p.is_absolute() else root / p


def safe_float(x, default=0.0) -> float:
    try:
        return float(x)
    except Exception:
        return float(default)


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def filter_rows(rows, split: str, source_name: str, target_fractions: list[float] | None):
    out = []
    tf = None
    if target_fractions:
        tf = {round(float(x), 3) for x in target_fractions}
    for r in rows:
        if str(r.get("split", "")).lower() != split.lower():
            continue
        sn = str(r.get("source_name", "damask")).lower()
        if source_name != "all" and sn != source_name.lower():
            continue
        if tf is not None:
            f = round(safe_float(r.get("target_fraction", 0.0)), 3)
            if f not in tf:
                continue
        out.append(r)
    return out


class LRU:
    def __init__(self, max_items=0):
        self.max_items = int(max_items)
        self.d = OrderedDict()

    def get(self, k):
        if self.max_items <= 0:
            return None
        if k in self.d:
            v = self.d.pop(k)
            self.d[k] = v
            return v
        return None

    def put(self, k, v):
        if self.max_items <= 0:
            return
        if k in self.d:
            self.d.pop(k)
        self.d[k] = v
        while len(self.d) > self.max_items:
            self.d.popitem(last=False)


class FastDataset(Dataset):
    def __init__(
        self,
        rows,
        cache_root: Path,
        crop_size=256,
        train=True,
        augment=True,
        cache_mmap_items=64,
        temperature=1300.0,
    ):
        self.rows = rows
        self.cache_root = cache_root
        self.crop_size = int(crop_size)
        self.train = bool(train)
        self.augment = bool(augment and train)
        self.cache = LRU(cache_mmap_items)
        self.temperature = float(temperature)

    def __len__(self):
        return len(self.rows)

    def _mmap(self, p: Path):
        s = str(p)
        obj = self.cache.get(s)
        if obj is not None:
            return obj
        arr = np.load(p, mmap_mode="r")
        self.cache.put(s, arr)
        return arr

    def _runtime(self, h, w, f):
        f = float(np.clip(f, 0, 1))
        temp_norm = (self.temperature - 1300.0) / 300.0
        return np.stack([
            np.full((h, w), f, np.float32),
            np.full((h, w), math.sqrt(max(f, 0.0)), np.float32),
            np.full((h, w), 1.0 - f, np.float32),
            np.full((h, w), temp_norm, np.float32),
        ], axis=0)

    def _crop_xy(self, x_m, y_m):
        c, h, w = x_m.shape
        cs = self.crop_size
        if cs <= 0 or (h <= cs and w <= cs):
            x = np.asarray(x_m, dtype=np.float32)
            y = np.asarray(y_m, dtype=np.float32)
            return x, y

        if self.train:
            top = random.randint(0, h - cs)
            left = random.randint(0, w - cs)
        else:
            top = (h - cs) // 2
            left = (w - cs) // 2

        x = np.asarray(x_m[:, top:top+cs, left:left+cs], dtype=np.float32)
        y = np.asarray(y_m[:, top:top+cs, left:left+cs], dtype=np.float32)
        return x, y

    def _augment(self, x, y):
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

    def __getitem__(self, idx):
        r = self.rows[idx]
        xp = as_path(r["x_cache_path"], self.cache_root)
        yp = as_path(r["y_cache_path"], self.cache_root)
        xm = self._mmap(xp)
        ym = self._mmap(yp)

        x, y = self._crop_xy(xm, ym)
        x, y = self._augment(x, y)

        f = safe_float(r.get("target_fraction", r.get("actual_fraction", 0.0)), 0.0)
        rt = self._runtime(x.shape[1], x.shape[2], f)
        x = np.concatenate([x, rt], axis=0).astype(np.float32)
        y = (y > 0.5).astype(np.float32)

        return {
            "x": torch.from_numpy(np.ascontiguousarray(x)),
            "y": torch.from_numpy(np.ascontiguousarray(y)),
            "fraction": torch.tensor(f, dtype=torch.float32),
            "key": r.get("key", ""),
        }


def gn_groups(ch):
    for g in [8, 4, 2, 1]:
        if ch % g == 0:
            return g
    return 1


class ResBlock(nn.Module):
    def __init__(self, ci, co, dropout=0.05):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ci, co, 3, padding=1, bias=False),
            nn.GroupNorm(gn_groups(co), co),
            nn.SiLU(True),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv2d(co, co, 3, padding=1, bias=False),
            nn.GroupNorm(gn_groups(co), co),
        )
        self.skip = nn.Conv2d(ci, co, 1) if ci != co else nn.Identity()
        self.act = nn.SiLU(True)

    def forward(self, x):
        return self.act(self.net(x) + self.skip(x))


class Down(nn.Module):
    def __init__(self, ci, co, dropout=0.05):
        super().__init__()
        self.block = ResBlock(ci, co, dropout)
        self.down = nn.Conv2d(co, co, 3, stride=2, padding=1)

    def forward(self, x):
        s = self.block(x)
        return s, self.down(s)


class Up(nn.Module):
    def __init__(self, ci, skip_ch, co, dropout=0.05):
        super().__init__()
        self.block = ResBlock(ci + skip_ch, co, dropout)

    def forward(self, x, s):
        x = F.interpolate(x, size=s.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(torch.cat([x, s], dim=1))


class UNetV9(nn.Module):
    def __init__(self, in_ch, base_ch=32, out_ch=4, dropout=0.05):
        super().__init__()
        b = int(base_ch)
        self.d1 = Down(in_ch, b, dropout)
        self.d2 = Down(b, b*2, dropout)
        self.d3 = Down(b*2, b*4, dropout)
        self.d4 = Down(b*4, b*8, dropout)
        self.mid = nn.Sequential(ResBlock(b*8, b*8, dropout), ResBlock(b*8, b*8, dropout))
        self.u3 = Up(b*8, b*8, b*4, dropout)
        self.u2 = Up(b*4, b*4, b*2, dropout)
        self.u1 = Up(b*2, b*2, b, dropout)
        self.u0 = Up(b, b, b, dropout)
        self.head = nn.Sequential(nn.Conv2d(b, b, 3, padding=1), nn.SiLU(True), nn.Conv2d(b, out_ch, 1))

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


def dice_loss(logit, target, eps=1e-6):
    p = torch.sigmoid(logit)
    dims = tuple(range(1, p.ndim))
    inter = (p * target).sum(dims)
    den = p.sum(dims) + target.sum(dims)
    return 1.0 - ((2 * inter + eps) / (den + eps)).mean()


def bce_balanced(logit, target, clip=25.0):
    with torch.no_grad():
        pos = target.sum()
        total = torch.tensor(float(target.numel()), device=target.device)
        neg = total - pos
        pw = torch.clamp(neg / (pos + 1e-6), min=1.0, max=float(clip))
    return F.binary_cross_entropy_with_logits(logit, target, pos_weight=pw)


def ch_loss(logit, target, weight, clip, bce_ratio):
    return float(weight) * (bce_ratio * bce_balanced(logit, target, clip) + (1.0 - bce_ratio) * dice_loss(logit, target))


def compute_loss(logits, y, args):
    lf = ch_loss(logits[:,0], y[:,0], args.lambda_final, args.pos_clip_final, args.bce_ratio)
    ls = ch_loss(logits[:,1], y[:,1], args.lambda_srx, args.pos_clip_srx, args.bce_ratio)
    ln = ch_loss(logits[:,2], y[:,2], args.lambda_new, args.pos_clip_new, args.bce_ratio)
    le = ch_loss(logits[:,3], y[:,3], args.lambda_erase, args.pos_clip_erase, args.bce_ratio)
    p = torch.sigmoid(logits)
    cons = F.relu(p[:,2] - p[:,0]).mean() + (p[:,3] * p[:,0]).mean()
    loss = lf + ls + ln + le + args.lambda_consistency * cons
    return loss, {
        "loss": float(loss.detach().cpu()),
        "loss_final": float(lf.detach().cpu()),
        "loss_srx": float(ls.detach().cpu()),
        "loss_new": float(ln.detach().cpu()),
        "loss_erase": float(le.detach().cpu()),
    }


def f1_np(prob, gt, thr):
    pred = prob >= thr
    gt = gt > 0.5
    tp = np.logical_and(pred, gt).sum()
    fp = np.logical_and(pred, ~gt).sum()
    fn = np.logical_and(~pred, gt).sum()
    return float((2*tp) / max(2*tp + fp + fn, 1))


def sweep_f1(prob, gt, thrs):
    best, best_t = -1.0, float(thrs[0])
    for t in thrs:
        v = f1_np(prob, gt, float(t))
        if v > best:
            best, best_t = v, float(t)
    return best, best_t


@torch.no_grad()
def evaluate(model, loader, device, args):
    model.eval()
    thrs = np.linspace(args.sweep_min, args.sweep_max, args.sweep_steps)
    vals = defaultdict(list)
    losses = []
    for batch in progress(loader, desc="val"):
        x = batch["x"].to(device, non_blocking=True)
        y = batch["y"].to(device, non_blocking=True)
        logits = model(x)
        loss, _ = compute_loss(logits, y, args)
        losses.append(float(loss.detach().cpu()))
        p = torch.sigmoid(logits).detach().cpu().numpy()
        yy = y.detach().cpu().numpy()
        for b in range(p.shape[0]):
            vals["final_fixed"].append(f1_np(p[b,0], yy[b,0], args.eval_threshold))
            vals["srx_fixed"].append(f1_np(p[b,1], yy[b,1], args.srx_threshold))
            vals["new_fixed"].append(f1_np(p[b,2], yy[b,2], args.eval_threshold))
            vals["erase_fixed"].append(f1_np(p[b,3], yy[b,3], args.eval_threshold))
            bf, bt = sweep_f1(p[b,0], yy[b,0], thrs)
            bn, _ = sweep_f1(p[b,2], yy[b,2], thrs)
            be, _ = sweep_f1(p[b,3], yy[b,3], thrs)
            vals["final_sweep"].append(bf)
            vals["final_best_thr"].append(bt)
            vals["new_sweep"].append(bn)
            vals["erase_sweep"].append(be)
    out = {k: float(np.mean(v)) if v else 0.0 for k, v in vals.items()}
    out["val_loss"] = float(np.mean(losses)) if losses else 0.0
    out["score"] = 0.52*out.get("final_sweep",0) + 0.22*out.get("new_sweep",0) + 0.14*out.get("erase_sweep",0) + 0.12*out.get("srx_fixed",0)
    return out


@torch.no_grad()
def save_vis(model, loader, device, path: Path, args):
    if plt is None:
        return
    model.eval()
    try:
        batch = next(iter(loader))
    except StopIteration:
        return
    x = batch["x"].to(device)
    y = batch["y"].to(device)
    logits = model(x)
    p = torch.sigmoid(logits).detach().cpu().numpy()
    yy = y.detach().cpu().numpy()
    n = min(p.shape[0], args.vis_cases)
    cols = 6
    fig, axes = plt.subplots(n, cols, figsize=(cols*2.4, n*2.3))
    if n == 1:
        axes = axes[None, :]
    for i in range(n):
        pred = p[i,0] >= args.eval_threshold
        gt = yy[i,0] > 0.5
        diff = np.zeros((*gt.shape,3), np.float32)
        diff[...,1] = (pred & gt).astype(np.float32)
        diff[...,0] = (pred & ~gt).astype(np.float32)
        diff[...,2] = ((~pred) & gt).astype(np.float32)
        imgs = [
            (gt.astype(np.float32), "GT final", "gray"),
            (pred.astype(np.float32), "Pred final", "gray"),
            (diff, "R extra G hit B miss", None),
            (p[i,0], "final prob", "viridis"),
            (p[i,1], "srx prob", "viridis"),
            (p[i,2]-p[i,3], "new-erase", "coolwarm"),
        ]
        for j, (img, title, cmap) in enumerate(imgs):
            ax = axes[i,j]
            ax.imshow(img, cmap=cmap) if cmap else ax.imshow(img)
            ax.set_title(title, fontsize=8)
            ax.axis("off")
    fig.suptitle(f"epoch {args._epoch:04d}", fontsize=12)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_ckpt(path, model, opt, scaler, epoch, best, args, metrics, base_in_ch):
    obj = {
        "epoch": epoch,
        "best_score": best,
        "model": model.state_dict(),
        "optimizer": opt.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "args": {k:(str(v) if isinstance(v, Path) else v) for k,v in vars(args).items() if not k.startswith("_")},
        "base_input_channels": int(base_in_ch),
        "runtime_channels": ["target_fraction", "sqrt_fraction", "one_minus_fraction", "temperature_norm"],
        "head_channels": ["final_gb", "srx", "new_gb", "erase_gb"],
        "metrics": metrics,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(obj, path)


def make_sampler(rows):
    cnt = defaultdict(int)
    fs = []
    for r in rows:
        f = round(safe_float(r.get("target_fraction", 0)), 2)
        fs.append(f)
        cnt[f] += 1
    weights = np.array([1/max(cnt[f],1) for f in fs], np.float64)
    weights /= weights.mean()
    return WeightedRandomSampler(torch.DoubleTensor(weights), len(rows), replacement=True)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest-fast", required=True, type=Path)
    p.add_argument("--cache-root", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--source-name", default="damask", choices=["damask","pred","all"])
    p.add_argument("--target-fractions", nargs="*", type=float, default=None)
    p.add_argument("--epochs", type=int, default=160)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--crop-size", type=int, default=256)
    p.add_argument("--base-ch", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--device", default="cuda")
    p.add_argument("--amp", action="store_true")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--prefetch-factor", type=int, default=2)
    p.add_argument("--cache-mmap-items", type=int, default=64)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--temperature", type=float, default=1300.0)
    p.add_argument("--balance-fractions", action="store_true")
    p.add_argument("--eval-every", type=int, default=1)
    p.add_argument("--vis-every", type=int, default=5)
    p.add_argument("--vis-cases", type=int, default=6)
    p.add_argument("--save-every", type=int, default=0)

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

    p.add_argument("--eval-threshold", type=float, default=0.50)
    p.add_argument("--srx-threshold", type=float, default=0.50)
    p.add_argument("--sweep-min", type=float, default=0.20)
    p.add_argument("--sweep-max", type=float, default=0.80)
    p.add_argument("--sweep-steps", type=int, default=13)
    p.add_argument("--resume", type=Path, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "vis").mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = True

    rows0 = load_csv(args.manifest_fast)
    train_rows = filter_rows(rows0, "train", args.source_name, args.target_fractions)
    val_rows = filter_rows(rows0, "val", args.source_name, args.target_fractions)
    if not train_rows:
        raise RuntimeError("No train rows.")
    if not val_rows:
        raise RuntimeError("No val rows.")

    # infer channels from first x
    x0 = np.load(as_path(train_rows[0]["x_cache_path"], args.cache_root), mmap_mode="r")
    base_in_ch = int(x0.shape[0])
    in_ch = base_in_ch + 4

    write_json(args.out_dir / "train_config.json", {
        **{k:(str(v) if isinstance(v, Path) else v) for k,v in vars(args).items()},
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "base_input_channels": base_in_ch,
        "model_input_channels": in_ch,
    })

    print("[DATA]")
    print(f"  train rows: {len(train_rows)}")
    print(f"  val rows  : {len(val_rows)}")
    print(f"  base C    : {base_in_ch}")
    print(f"  input C   : {in_ch}")
    print(f"  cache root: {args.cache_root}")

    train_ds = FastDataset(train_rows, args.cache_root, args.crop_size, True, True, args.cache_mmap_items, args.temperature)
    val_ds = FastDataset(val_rows, args.cache_root, args.crop_size, False, False, args.cache_mmap_items, args.temperature)

    sampler = make_sampler(train_rows) if args.balance_fractions else None
    loader_kwargs = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    if args.num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = args.prefetch_factor

    train_loader = DataLoader(train_ds, shuffle=(sampler is None), sampler=sampler, **loader_kwargs)

    val_kwargs = dict(
        batch_size=max(1, min(args.batch_size, 4)),
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )
    if args.num_workers > 0:
        val_kwargs["persistent_workers"] = True
        val_kwargs["prefetch_factor"] = args.prefetch_factor
    val_loader = DataLoader(val_ds, **val_kwargs)

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    model = UNetV9(in_ch, args.base_ch, 4, args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=bool(args.amp and device.type == "cuda"))

    start = 1
    best = -1e9
    if args.resume:
        ck = torch.load(args.resume, map_location=device)
        model.load_state_dict(ck["model"], strict=True)
        if ck.get("optimizer"):
            opt.load_state_dict(ck["optimizer"])
        if ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        start = int(ck.get("epoch", 0)) + 1
        best = float(ck.get("best_score", -1e9))
        print(f"[RESUME] {args.resume} start={start} best={best:.4f}")

    log_rows = []
    log_path = args.out_dir / "train_log.csv"

    for epoch in range(start, args.epochs+1):
        args._epoch = epoch
        model.train()
        meter = defaultdict(list)
        t0 = time.time()

        it = progress(train_loader, desc=f"train {epoch:04d}/{args.epochs:04d}")
        for batch in it:
            x = batch["x"].to(device, non_blocking=True)
            y = batch["y"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=bool(args.amp and device.type == "cuda")):
                logits = model(x)
                loss, parts = compute_loss(logits, y, args)

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()

            for k, v in parts.items():
                meter[k].append(float(v))
            if tqdm is not None:
                it.set_postfix({"loss": f"{np.mean(meter['loss']):.3f}", "final": f"{np.mean(meter['loss_final']):.3f}"})

        train_loss = float(np.mean(meter["loss"])) if meter["loss"] else 0.0
        metrics = evaluate(model, val_loader, device, args) if (epoch % args.eval_every == 0 or epoch == args.epochs) else {"score": best, "val_loss": 0.0}
        score = float(metrics.get("score", -1e9))

        row = {"epoch": epoch, "train_loss": train_loss, "time_sec": time.time()-t0, **metrics}
        log_rows.append(row)
        save_csv(log_path, log_rows)

        print(
            f"[EPOCH {epoch:04d}] train={train_loss:.4f} val={metrics.get('val_loss',0):.4f} "
            f"final_fixed={metrics.get('final_fixed',0):.4f} final_sweep={metrics.get('final_sweep',0):.4f} "
            f"new={metrics.get('new_sweep',0):.4f} erase={metrics.get('erase_sweep',0):.4f} "
            f"srx={metrics.get('srx_fixed',0):.4f} score={score:.4f} best={best:.4f}"
        )

        save_ckpt(args.out_dir / "last_model.pth", model, opt, scaler, epoch, best, args, metrics, base_in_ch)

        if score > best:
            best = score
            save_ckpt(args.out_dir / "best_model.pth", model, opt, scaler, epoch, best, args, metrics, base_in_ch)
            print(f"[SAVE BEST] {args.out_dir / 'best_model.pth'}")

        if args.save_every and epoch % args.save_every == 0:
            save_ckpt(args.out_dir / f"epoch_{epoch:04d}.pth", model, opt, scaler, epoch, best, args, metrics, base_in_ch)

        if args.vis_every and (epoch % args.vis_every == 0 or epoch == 1):
            try:
                save_vis(model, val_loader, device, args.out_dir / "vis" / f"epoch_{epoch:04d}.png", args)
            except Exception as e:
                print(f"[WARN] vis failed: {type(e).__name__}: {e}")

    print("\n[DONE]")
    print(f"best: {args.out_dir / 'best_model.pth'}")
    print(f"log : {log_path}")


if __name__ == "__main__":
    main()
