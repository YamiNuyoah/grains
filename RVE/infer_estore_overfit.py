
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
infer_estore_overfit.py

第二部分 all-overfit / fullres-hotrank E_store 推理文件。

特点：
  - 接收标准 zip 解压后的 sample_dir
  - 读取 sample_dir/features/step_0 下的 allfast channels
  - 读取 checkpoint 中保存的 channels / input_mean / input_std / y_mean / y_std
  - 输出 pred_log10.npy，可直接作为 CA 的变形储能输入
  - 保持原 server.py 需要的 single_inference_srxnet(...) 接口和返回字段

替换方式：
  方案 A：把本文件放到 RVE/infer_estore_overfit.py，然后把 server.py 的导入改成：
      from RVE.infer_estore_overfit import single_inference_srxnet

  方案 B：直接把本文件改名为 RVE/infer_srxnet.py，原 server.py 不用改。
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors

# =========================================================
# 配置：E_store / RVE 权重路径
# Windows 和 Docker/Linux 都可用
# =========================================================

_THIS_FILE = Path(__file__).resolve()
_RVE_DIR = _THIS_FILE.parent
_PROJECT_ROOT = _RVE_DIR.parent

_DEFAULT_CKPT_PATH = _RVE_DIR / "weights" / "best_model.pth"

_ENV_CKPT = os.environ.get("ESTORE_OVERFIT_CKPT", "").strip()

if _ENV_CKPT:
    # 兼容环境变量里误写成 Windows 反斜杠的情况
    _ENV_CKPT_FIXED = _ENV_CKPT.replace("\\", "/")
    _ENV_PATH = Path(_ENV_CKPT_FIXED)

    if _ENV_PATH.is_absolute():
        CKPT_PATH = _ENV_PATH
    else:
        CKPT_PATH = _PROJECT_ROOT / _ENV_PATH
else:
    CKPT_PATH = _DEFAULT_CKPT_PATH

CKPT_PATH = Path(CKPT_PATH).resolve()

if not CKPT_PATH.exists():
    raise FileNotFoundError(
        f"找不到 RVE 权重文件: {CKPT_PATH}\n"
        f"当前文件位置: {_THIS_FILE}\n"
        f"默认应存在: {_DEFAULT_CKPT_PATH}\n"
        f"Docker 容器内通常应为: /app/RVE/weights/best_model.pth"
    )

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_MODEL_CACHE = {}


class Block(nn.Module):
    def __init__(self, ci, co):
        super().__init__()
        g = min(8, int(co))
        self.net = nn.Sequential(
            nn.Conv2d(ci, co, 3, padding=1),
            nn.GroupNorm(g, co),
            nn.SiLU(True),
            nn.Conv2d(co, co, 3, padding=1),
            nn.GroupNorm(g, co),
            nn.SiLU(True),
        )

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    def __init__(self, in_ch, base=32):
        super().__init__()
        b = int(base)
        self.e1 = Block(in_ch, b)
        self.e2 = Block(b, 2 * b)
        self.e3 = Block(2 * b, 4 * b)
        self.e4 = Block(4 * b, 8 * b)
        self.pool = nn.MaxPool2d(2)
        self.mid = Block(8 * b, 16 * b)
        self.u4 = nn.ConvTranspose2d(16 * b, 8 * b, 2, 2)
        self.d4 = Block(16 * b, 8 * b)
        self.u3 = nn.ConvTranspose2d(8 * b, 4 * b, 2, 2)
        self.d3 = Block(8 * b, 4 * b)
        self.u2 = nn.ConvTranspose2d(4 * b, 2 * b, 2, 2)
        self.d2 = Block(4 * b, 2 * b)
        self.u1 = nn.ConvTranspose2d(2 * b, b, 2, 2)
        self.d1 = Block(2 * b, b)
        self.out = nn.Conv2d(b, 3, 1)

    def cat(self, x, e):
        if x.shape[-2:] != e.shape[-2:]:
            x = F.interpolate(x, e.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([x, e], 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2))
        e4 = self.e4(self.pool(e3))
        m = self.mid(self.pool(e4))
        x = self.d4(self.cat(self.u4(m), e4))
        x = self.d3(self.cat(self.u3(x), e3))
        x = self.d2(self.cat(self.u2(x), e2))
        x = self.d1(self.cat(self.u1(x), e1))
        return self.out(x)


def ensure_dir(p):
    Path(p).mkdir(parents=True, exist_ok=True)


def load_arr(p: Path, shape=None):
    if not p.exists():
        raise FileNotFoundError(str(p))
    a = np.load(p)
    if a.ndim == 0 and shape is not None:
        a = np.full(shape, float(a), np.float32)
    a = np.asarray(a, np.float32)
    if shape is not None and a.shape != shape:
        if a.size == 1:
            a = np.full(shape, float(a.reshape(-1)[0]), np.float32)
        else:
            raise ValueError(f"shape mismatch: {p} {a.shape} != {shape}")
    return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def norm01(a):
    lo, hi = np.nanpercentile(a, [1, 99])
    return np.clip((a - lo) / max(float(hi - lo), 1e-6), 0, 1).astype(np.float32)


def find_step_dir(sample_dir: Path, step_idx=0) -> Path:
    candidates = [
        sample_dir / "features" / f"step_{step_idx}",
        sample_dir / "data" / "features" / f"step_{step_idx}",
        sample_dir / "features" / "step_0",
    ]
    for p in candidates:
        if p.exists() and p.is_dir():
            return p
    raise FileNotFoundError(f"未找到 features/step_{step_idx}: {sample_dir}")


def build_model_from_ckpt(ckpt_path: str):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    channels = list(ck["channels"])
    input_mean = np.asarray(ck["input_mean"], np.float32)
    input_std = np.asarray(ck["input_std"], np.float32)
    y_mean = float(ck["y_mean"])
    y_std = float(ck["y_std"])
    base = int(ck.get("args", {}).get("base_ch", 32))

    device = torch.device(DEVICE)
    model = UNet(len(channels), base).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    return {
        "model": model,
        "channels": channels,
        "input_mean": input_mean,
        "input_std": input_std,
        "y_mean": y_mean,
        "y_std": y_std,
        "device": device,
        "ckpt_path": str(ckpt_path),
        "epoch": ck.get("epoch", None),
        "base_ch": base,
    }


def get_cached_model(ckpt_path=None):
    ckpt_path = str(ckpt_path or CKPT_PATH)
    if ckpt_path not in _MODEL_CACHE:
        _MODEL_CACHE[ckpt_path] = build_model_from_ckpt(ckpt_path)
        print(f"[INFO] loaded E_store overfit ckpt: {ckpt_path}")
        print(f"[INFO] device: {DEVICE}")
        print(f"[INFO] channels: {len(_MODEL_CACHE[ckpt_path]['channels'])}")
    return _MODEL_CACHE[ckpt_path]


def load_input_tensor(sample_dir: Path, pack, step_idx=0):
    step_dir = find_step_dir(sample_dir, step_idx)
    channels = pack["channels"]

    # 先用第一个通道确定 shape
    first = load_arr(step_dir / channels[0])
    shape = first.shape

    xs = [first]
    for ch in channels[1:]:
        xs.append(load_arr(step_dir / ch, shape))
    x = np.stack(xs, axis=0).astype(np.float32)

    xm = pack["input_mean"][:, None, None]
    xsig = pack["input_std"][:, None, None]
    x = (x - xm) / xsig
    return x.astype(np.float32), step_dir


def save_visualization(pred, rank, hot, out_png: Path):
    """
    只保存 Pred Stored Energy log10 单图。
    保持当前 viridis 色调，但轻微增强对比，让高能区域更明显。
    """
    pred = np.asarray(pred, dtype=np.float32)

    # 固定范围，但比之前稍微收紧一点
    # 这样整体色调不变，同时颜色变化更明显一些
    vmin = 6.2
    vmax = 8.8

    # 轻微增强高值区域的视觉对比
    # gamma > 1：高值区域会更突出一点
    norm = mcolors.PowerNorm(
        gamma=1.3,
        vmin=vmin,
        vmax=vmax,
        clip=True
    )

    fig, ax = plt.subplots(1, 1, figsize=(6, 5))

    im = ax.imshow(
        pred,
        cmap="viridis",
        norm=norm
    )

    ax.set_title("Pred Stored Energy log10")
    ax.axis("off")

    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("log10(E_store)")

    plt.tight_layout()
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)

def save_field_visualization(
    field,
    out_png: Path,
    title: str,
    cbar_label: str,
    cmap: str = "viridis",
    vmin=None,
    vmax=None,
    use_sci: bool = False,
):
    """
    保存任意二维场的可视化图。
    可用于 E_store_energy / rank / hotspot 等。
    """
    field = np.asarray(field, dtype=np.float64)

    finite = field[np.isfinite(field)]
    if finite.size == 0:
        vmin2, vmax2 = 0.0, 1.0
    else:
        if vmin is None or vmax is None:
            vmin2, vmax2 = np.percentile(finite, [1, 99])
            if vmax2 <= vmin2:
                vmin2, vmax2 = float(np.min(finite)), float(np.max(finite))
        else:
            vmin2, vmax2 = float(vmin), float(vmax)

    fig, ax = plt.subplots(1, 1, figsize=(6, 5))

    im = ax.imshow(
        field,
        cmap=cmap,
        vmin=vmin2,
        vmax=vmax2
    )

    ax.set_title(title)
    ax.axis("off")

    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(cbar_label)

    if use_sci:
        cbar.formatter.set_powerlimits((0, 0))
        cbar.update_ticks()

    plt.tight_layout()
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)

def save_energy_visualization(estore_energy, out_png: Path):
    """
    保存反处理后的线性尺度 E_store 可视化图。
    输入是 E_store_energy = 10 ** pred_log10。
    """
    estore_energy = np.asarray(estore_energy, dtype=np.float64)

    finite = estore_energy[np.isfinite(estore_energy)]
    if finite.size == 0:
        vmin, vmax = 0.0, 1.0
    else:
        # 用 1%~99% 百分位裁剪，避免极端值把色条拉坏
        vmin, vmax = np.percentile(finite, [1, 99])
        if vmax <= vmin:
            vmin, vmax = float(np.min(finite)), float(np.max(finite))

    fig, ax = plt.subplots(1, 1, figsize=(6, 5))

    im = ax.imshow(
        estore_energy,
        cmap="viridis",
        vmin=vmin,
        vmax=vmax
    )

    ax.set_title("Pred E_store Energy")
    ax.axis("off")

    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("E_store")
    cbar.ax.ticklabel_format(style="sci", axis="y", scilimits=(0, 0))

    plt.tight_layout()
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)


# =========================================================
# 第一部分 / 第二部分桥接文件同步
# =========================================================
def _find_existing_file(base_dirs, filename: str):
    """
    在标准 sample_dir 可能存在的位置寻找 labels.npy / pixel_size.json。
    优先级：damask_input > input > data/input > features/step_0。
    """
    for d in base_dirs:
        p = Path(d) / filename
        if p.exists() and p.is_file():
            return p
    return None


def sync_damask_input_files(sample_dir: Path, output_dir: Path, copy_to_root: bool = True) -> dict:
    """
    把第一部分组织分割结果需要的文件同步到第二部分 RVE 推理结果目录。

    目的：让第二部分输出目录同时拥有：
      - pred_log10.npy
      - damask_input/labels.npy
      - damask_input/pixel_size.json

    这样第三部分 CA surrogate 可以直接从第二部分结果目录读取：
      --estore-log10 <second_result>/pred_log10.npy
      --labels       <second_result>/damask_input/labels.npy

    兼容的输入包结构：
      sample_dir/damask_input/labels.npy
      sample_dir/input/labels.npy
      sample_dir/data/input/labels.npy
      sample_dir/features/step_0/labels.npy
    """
    sample_dir = Path(sample_dir)
    output_dir = Path(output_dir)
    dst_dir = output_dir / "damask_input"
    ensure_dir(dst_dir)

    candidate_dirs = [
        sample_dir / "damask_input",
        sample_dir / "input",
        sample_dir / "data" / "input",
        sample_dir / "features" / "step_0",
    ]

    copied = {}
    for fn in ["labels.npy", "pixel_size.json"]:
        src = _find_existing_file(candidate_dirs, fn)
        if src is None:
            copied[fn] = {"copied": False, "src": None, "dst": None}
            continue

        dst = dst_dir / fn
        shutil.copy2(src, dst)
        copied[fn] = {"copied": True, "src": str(src), "dst": str(dst)}

        # 为了后续手动测试方便，也在第二部分结果根目录放一份。
        # 如果你不想根目录出现 labels.npy / pixel_size.json，可以把 copy_to_root 设为 False。
        if copy_to_root:
            root_dst = output_dir / fn
            shutil.copy2(src, root_dst)
            copied[fn]["root_dst"] = str(root_dst)

    labels_path = copied.get("labels.npy", {}).get("dst")
    pixel_path = copied.get("pixel_size.json", {}).get("dst")

    info = {
        "damask_input_dir": str(dst_dir),
        "labels_path": labels_path,
        "pixel_size_json_path": pixel_path,
        "copied_files": copied,
    }

    with (output_dir / "damask_input_sync.json").open("w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)

    if labels_path is None:
        print(f"[WARN] 未在 sample_dir 中找到 labels.npy，第三部分 CA surrogate 可能无法直接使用: {sample_dir}")
    if pixel_path is None:
        print(f"[WARN] 未在 sample_dir 中找到 pixel_size.json: {sample_dir}")

    return info


def calc_stats(a):
    a = np.asarray(a)
    return {
        "min": float(np.nanmin(a)),
        "max": float(np.nanmax(a)),
        "mean": float(np.nanmean(a)),
        "std": float(np.nanstd(a)),
    }

def infer_one_sample(sample_dir, output_dir, step_idx=0, ckpt_path=None, boost_hot=0.0, boost_rank=0.0):
    sample_dir = Path(sample_dir)
    output_dir = Path(output_dir)
    ensure_dir(output_dir)

    # 将第一部分 damask_input 中的 labels.npy / pixel_size.json 同步到第二部分结果目录
    bridge_info = sync_damask_input_files(sample_dir, output_dir, copy_to_root=True)

    pack = get_cached_model(ckpt_path)
    model = pack["model"]
    device = pack["device"]

    x_np, step_dir = load_input_tensor(sample_dir, pack, step_idx=step_idx)
    x = torch.from_numpy(x_np[None]).float().to(device)

    with torch.no_grad():
        o = model(x)
        pred_raw = o[0, 0].float().cpu().numpy() * pack["y_std"] + pack["y_mean"]
        rank = torch.sigmoid(o[0, 1]).float().cpu().numpy()
        hot = torch.sigmoid(o[0, 2]).float().cpu().numpy()

    pred = pred_raw.copy()
    if float(boost_hot) != 0.0 or float(boost_rank) != 0.0:
        pred = pred + float(boost_hot) * norm01(hot) + float(boost_rank) * norm01(rank)

    pred_path = output_dir / "pred_log10.npy"
    raw_path = output_dir / "pred_log10_raw.npy"
    rank_path = output_dir / "pred_rank01.npy"
    hot_path = output_dir / "pred_hotspot_prob.npy"

    np.save(pred_path, pred.astype(np.float32))
    np.save(raw_path, pred_raw.astype(np.float32))
    np.save(rank_path, rank.astype(np.float32))
    np.save(hot_path, hot.astype(np.float32))

    # 新增：线性尺度的 E_store 原始数据
    estore_energy = np.power(10.0, pred.astype(np.float64)).astype(np.float32)
    estore_energy_path = output_dir / "E_store_energy.npy"
    np.save(estore_energy_path, estore_energy)

    # 兼容旧前端字段名
    np.save(output_dir / "pred.npy", pred.astype(np.float32))
    np.save(output_dir / "pred_low.npy", rank.astype(np.float32))
    np.save(output_dir / "pred_res.npy", hot.astype(np.float32))

    # log10(E_store) 可视化
    vis_path = output_dir / "pred_vis.png"
    save_visualization(pred, rank, hot, vis_path)

    # 反处理后的 E_store 可视化
    estore_energy_vis_path = output_dir / "E_store_energy_vis.png"
    save_field_visualization(
        estore_energy,
        estore_energy_vis_path,
        title="Pred E_store Energy",
        cbar_label="E_store",
        cmap="viridis",
        use_sci=True,
    )

    # rank 可视化
    rank_vis_path = output_dir / "pred_rank01_vis.png"
    save_field_visualization(
        rank,
        rank_vis_path,
        title="Energy Rank Field",
        cbar_label="rank01",
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
    )

    # hotspot 可视化
    hotspot_vis_path = output_dir / "pred_hotspot_prob_vis.png"
    save_field_visualization(
        hot,
        hotspot_vis_path,
        title="Hotspot Probability",
        cbar_label="probability",
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
    )

    pred_stats = calc_stats(pred)
    estore_energy_stats = calc_stats(estore_energy)
    rank_stats = calc_stats(rank)
    hotspot_stats = calc_stats(hot)

    info = {
        "sample_name": sample_dir.name,
        "step_idx": step_idx,
        "step_dir": str(step_dir),
        "ckpt_path": pack["ckpt_path"],
        "channels": pack["channels"],

        "damask_input_dir": bridge_info.get("damask_input_dir"),
        "labels_path": bridge_info.get("labels_path"),
        "pixel_size_json_path": bridge_info.get("pixel_size_json_path"),
        "damask_input_sync": bridge_info,

        "pred_path": str(pred_path),
        "pred_low_path": str(rank_path),
        "pred_res_path": str(hot_path),
        "pred_raw_path": str(raw_path),

        "estore_energy_path": str(estore_energy_path),
        "estore_energy_vis_path": str(estore_energy_vis_path),
        "rank_vis_path": str(rank_vis_path),
        "hotspot_vis_path": str(hotspot_vis_path),

        "rank_path": str(rank_path),
        "hotspot_path": str(hot_path),
        "vis_path": str(vis_path),

        "shape": list(pred.shape),

        "pred_stats_real": pred_stats,
        "estore_energy_stats": estore_energy_stats,
        "rank_stats": rank_stats,
        "hotspot_stats": hotspot_stats,

        "visualizations": {
            "E_store_energy": {
                "label": "E_store Energy",
                "path": str(estore_energy_vis_path),
                "npy_path": str(estore_energy_path),
                "stats": estore_energy_stats,
                "unit": "E_store",
            },
            "pred_log10": {
                "label": "log10(E_store)",
                "path": str(vis_path),
                "npy_path": str(pred_path),
                "stats": pred_stats,
                "unit": "log10(E_store)",
            },
            "rank01": {
                "label": "Energy Rank Field",
                "path": str(rank_vis_path),
                "npy_path": str(rank_path),
                "stats": rank_stats,
                "unit": "rank01",
            },
            "hotspot": {
                "label": "Hotspot Probability",
                "path": str(hotspot_vis_path),
                "npy_path": str(hot_path),
                "stats": hotspot_stats,
                "unit": "probability",
            },
        },
    }

    with (output_dir / "infer_estore_summary.json").open("w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)

    return info


def single_inference_srxnet(sample_dir, output_dir, loading_condition="Uniaxial", strain_rate="0.001", step_idx=0):
    """
    保持原 server.py 的调用接口不变。
    """
    if not os.path.isdir(sample_dir):
        raise FileNotFoundError(f"sample_dir 不存在: {sample_dir}")

    info = infer_one_sample(
        sample_dir=sample_dir,
        output_dir=output_dir,
        step_idx=step_idx,
        ckpt_path=CKPT_PATH,
    )

    st = info["pred_stats_real"]
    st_energy = info.get("estore_energy_stats", st)

    return {
        "pred_path": info["pred_path"],
        "pred_low_path": info["pred_low_path"],
        "pred_res_path": info["pred_res_path"],

        "vis_path": info["vis_path"],

        # 第三部分 CA surrogate 需要这些文件
        "damask_input_dir": info.get("damask_input_dir"),
        "labels_path": info.get("labels_path"),
        "pixel_size_json_path": info.get("pixel_size_json_path"),

        "estore_energy_path": info.get("estore_energy_path"),
        "estore_energy_vis_path": info.get("estore_energy_vis_path"),
        "rank_vis_path": info.get("rank_vis_path"),
        "hotspot_vis_path": info.get("hotspot_vis_path"),

        "visualizations": info.get("visualizations", {}),

        "shape": info["shape"],

        # 默认统计值可以仍然保留，给旧前端兜底用
        "pred_mean": round(st_energy["mean"], 6),
        "pred_std": round(st_energy["std"], 6),
        "pred_min": round(st_energy["min"], 6),
        "pred_max": round(st_energy["max"], 6),

        "loading_condition": loading_condition,
        "strain_rate": strain_rate,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ckpt", default=CKPT_PATH)
    ap.add_argument("--step-idx", type=int, default=0)
    ap.add_argument("--boost-hot", type=float, default=0.0)
    ap.add_argument("--boost-rank", type=float, default=0.0)
    args = ap.parse_args()

    info = infer_one_sample(
        sample_dir=args.sample_dir,
        output_dir=args.out_dir,
        step_idx=args.step_idx,
        ckpt_path=args.ckpt,
        boost_hot=args.boost_hot,
        boost_rank=args.boost_rank,
    )
    print(json.dumps({
        "pred_path": info["pred_path"],
        "vis_path": info["vis_path"],
        "labels_path": info.get("labels_path"),
        "pixel_size_json_path": info.get("pixel_size_json_path"),
        "damask_input_dir": info.get("damask_input_dir"),
        "shape": info["shape"],
        "pred_stats": info["pred_stats_real"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
