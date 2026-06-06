# -*- coding: utf-8 -*-
"""
post_decode_v10_composed.py

作用：
对 V10 推理输出的 new_prob / erase_prob / pre_GB 做 composed decode，
不要再直接使用 final_prob > threshold。

输出：
- composed_final_boundary.npy
- composed_N_GRAIN.npy
- composed_final_boundary.png
- composed_N_GRAIN.png
- composed_debug.png
- composed_meta.json

推荐先用于单个 Web 推理结果目录测试。
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from scipy import ndimage as ndi


def norm01(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    finite = np.isfinite(x)
    if not finite.any():
        return np.zeros_like(x, dtype=np.float32)

    v = x[finite]
    lo, hi = np.percentile(v, 1), np.percentile(v, 99)
    if hi - lo < eps:
        lo, hi = float(v.min()), float(v.max())
    if hi - lo < eps:
        return np.zeros_like(x, dtype=np.float32)

    y = (x - lo) / (hi - lo)
    return np.clip(y, 0.0, 1.0).astype(np.float32)


def load_npy_or_png(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        return np.load(path)

    img = Image.open(path).convert("L")
    arr = np.asarray(img).astype(np.float32) / 255.0
    return arr


def find_first(root: Path, names):
    for name in names:
        hits = list(root.rglob(name))
        if hits:
            return hits[0]
    return None


def load_prob(root: Path, kind: str) -> tuple[np.ndarray, Path]:
    names = {
        "new": [
            "new_prob.npy",
            "pred_new_prob.npy",
            "new.npy",
            "new_prob.png",
            "pred_new_prob.png",
        ],
        "erase": [
            "erase_prob.npy",
            "pred_erase_prob.npy",
            "erase.npy",
            "erase_prob.png",
            "pred_erase_prob.png",
        ],
        "final": [
            "final_prob.npy",
            "pred_final_prob.npy",
            "final.npy",
            "final_prob.png",
            "pred_final_prob.png",
        ],
        "srx": [
            "srx_prob.npy",
            "pred_srx_prob.npy",
            "srx.npy",
            "srx_prob.png",
            "pred_srx_prob.png",
        ],
        "pre_gb": [
            "pre_gb.npy",
            "pre_GB.npy",
            "gb_pre.npy",
            "pre_gb.png",
            "pre_GB.png",
        ],
        "e": [
            "input_E.npy",
            "E.npy",
            "estore_log10.npy",
            "pred_log10.npy",
            "E_store_proxy_log10.npy",
            "input_E.png",
            "E.png",
        ],
    }

    path = find_first(root, names[kind])
    if path is None:
        raise FileNotFoundError(
            f"Cannot find {kind} under {root}. Tried: {names[kind]}"
        )

    return load_npy_or_png(path), path


def labels_to_boundary(labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels)
    b = np.zeros(labels.shape, dtype=bool)

    b[:-1, :] |= labels[:-1, :] != labels[1:, :]
    b[1:, :] |= labels[:-1, :] != labels[1:, :]

    b[:, :-1] |= labels[:, :-1] != labels[:, 1:]
    b[:, 1:] |= labels[:, :-1] != labels[:, 1:]

    b[labels <= 0] = False
    return b


def load_labels(labels_path: Path | None, run_dir: Path) -> tuple[np.ndarray | None, Path | None]:
    candidates = []

    if labels_path is not None:
        candidates.append(labels_path)

    candidates += [
        run_dir / "labels.npy",
        run_dir / "damask_input" / "labels.npy",
        run_dir.parent / "labels.npy",
        run_dir.parent / "damask_input" / "labels.npy",
        run_dir.parent.parent / "damask_input" / "labels.npy",
    ]

    for p in candidates:
        if p.exists():
            return np.load(p), p

    return None, None


def resize_to(arr: np.ndarray, shape: tuple[int, int], order: int = 1) -> np.ndarray:
    if arr.shape[:2] == shape:
        return arr

    zoom_y = shape[0] / arr.shape[0]
    zoom_x = shape[1] / arr.shape[1]
    return ndi.zoom(arr, (zoom_y, zoom_x), order=order)


def orient_boundary_score(prob: np.ndarray, pre_gb: np.ndarray, name: str):
    """
    自动判断概率方向：
    如果 prob 在晶界附近更高，则直接使用；
    如果 prob 在晶界附近更低，则使用 1 - prob。
    """
    p = norm01(prob)

    gb = pre_gb.astype(bool)
    near = ndi.binary_dilation(gb, iterations=2)
    far = ~ndi.binary_dilation(gb, iterations=8)

    if near.sum() < 10 or far.sum() < 10:
        return p, False, {
            "name": name,
            "near_mean": None,
            "far_mean": None,
            "inverted": False,
            "reason": "not enough near/far pixels",
        }

    near_mean = float(p[near].mean())
    far_mean = float(p[far].mean())

    inverted = near_mean < far_mean
    if inverted:
        p = 1.0 - p

    info = {
        "name": name,
        "near_mean": near_mean,
        "far_mean": far_mean,
        "inverted": bool(inverted),
    }
    return p.astype(np.float32), bool(inverted), info


def remove_small(binary: np.ndarray, min_size: int) -> np.ndarray:
    if min_size <= 0:
        return binary.astype(bool)

    lab, n = ndi.label(binary)
    if n == 0:
        return binary.astype(bool)

    counts = np.bincount(lab.ravel())
    keep = counts >= min_size
    keep[0] = False
    return keep[lab]


def fill_small_holes(binary: np.ndarray, max_hole: int) -> np.ndarray:
    if max_hole <= 0:
        return binary.astype(bool)

    inv = ~binary.astype(bool)
    lab, n = ndi.label(inv)
    if n == 0:
        return binary.astype(bool)

    counts = np.bincount(lab.ravel())

    border_labels = np.unique(
        np.concatenate([
            lab[0, :],
            lab[-1, :],
            lab[:, 0],
            lab[:, -1],
        ])
    )

    fill = np.zeros_like(binary, dtype=bool)
    for i in range(1, n + 1):
        if i in border_labels:
            continue
        if counts[i] <= max_hole:
            fill |= lab == i

    return binary.astype(bool) | fill


def boundary_to_grain_labels(boundary: np.ndarray) -> np.ndarray:
    """
    boundary=True 表示晶界。
    输出：
      0 = 晶界
      1,2,3... = 晶粒区域
    """
    interior = ~boundary.astype(bool)
    labels, _ = ndi.label(interior)
    labels = labels.astype(np.int32)
    labels[boundary] = 0
    return labels


def save_mask_png(path: Path, arr: np.ndarray, invert: bool = False):
    x = arr.astype(bool)
    if invert:
        x = ~x
    img = (x.astype(np.uint8) * 255)
    Image.fromarray(img).save(path)


def save_label_png(path: Path, labels: np.ndarray):
    """
    简单保存标签可视化。
    晶界 0 为黑色，晶粒区域用灰度。
    """
    lab = labels.astype(np.int32)
    out = np.zeros(lab.shape, dtype=np.uint8)

    if lab.max() > 0:
        rng = np.random.default_rng(123)
        lut = rng.integers(40, 255, size=lab.max() + 1, dtype=np.uint8)
        lut[0] = 0
        out = lut[lab]

    Image.fromarray(out).save(path)


def parse_fraction(path: Path):
    s = str(path).replace("\\", "/")
    m = re.search(r"fraction[_\-]?([0-9.]+)", s, re.I)
    if m:
        try:
            return float(m.group(1))
        except Exception:
            return None
    return None


def composed_decode_one(
    run_dir: Path,
    out_dir: Path,
    labels_path: Path | None,
    new_thr: float,
    erase_thr: float,
    pre_gb_dilate: int,
    new_dilate: int,
    final_dilate: int,
    min_boundary_area: int,
    hole_area: int,
    restrict_erase_to_old_gb: bool,
):
    out_dir.mkdir(parents=True, exist_ok=True)

    new_prob, new_path = load_prob(run_dir, "new")
    erase_prob, erase_path = load_prob(run_dir, "erase")

    labels, labels_used = load_labels(labels_path, run_dir)

    pre_gb = None
    pre_gb_path = None

    try:
        pre_gb_raw, pre_gb_path = load_prob(run_dir, "pre_gb")
        pre_gb = norm01(pre_gb_raw) > 0.5
    except Exception:
        if labels is None:
            raise FileNotFoundError(
                "pre_gb not found, and labels.npy not found. "
                "Please pass --labels or make sure pre_gb.npy exists."
            )
        pre_gb = labels_to_boundary(labels)

    shape = new_prob.shape[:2]

    erase_prob = resize_to(erase_prob, shape, order=1)
    pre_gb = resize_to(pre_gb.astype(np.float32), shape, order=0) > 0.5

    if pre_gb_dilate > 0:
        pre_gb = ndi.binary_dilation(pre_gb, iterations=pre_gb_dilate)

    new_score, new_inv, new_info = orient_boundary_score(new_prob, pre_gb, "new")
    erase_score, erase_inv, erase_info = orient_boundary_score(erase_prob, pre_gb, "erase")

    # ==============================
    # V10 safe composed decode
    # ==============================

    # 1) erase_score 目前更像 old GB / keep GB score，不再把它当“删除概率”
    old_score = erase_score

    # 保守策略：旧晶界默认保留
    # 这样至少不会把晶粒骨架删没
    keep_old = pre_gb.copy()

    # 可选增强：如果 old_score 高但 pre_gb 漏掉，也补回来
    old_extra = old_score >= erase_thr
    old_extra = old_extra & ndi.binary_dilation(pre_gb, iterations=3)
    keep_old = keep_old | old_extra

    # 2) new_score 不直接当边界，而是先当“新增区域倾向”
    new_region = new_score >= new_thr

    # 去掉小块噪声
    new_region = remove_small(new_region, min_boundary_area * 4)

    # 从新增区域里提取边缘，而不是把整片区域当晶界
    new_inner = ndi.binary_erosion(new_region, iterations=1)
    new_boundary = new_region ^ new_inner

    # 限制新增边界不要变成大面积填充
    new_boundary = remove_small(new_boundary, min_boundary_area)

    if new_dilate > 0:
        new_boundary = ndi.binary_dilation(new_boundary, iterations=new_dilate)

    # 3) 最终边界 = 旧晶界骨架 + 新增区域边缘
    final_boundary = keep_old | new_boundary

    # safe decode 模式下不再主动删除旧晶界
    # 这里保留 erase_boundary 变量，只是为了兼容后面的保存/可视化代码
    erase_boundary = np.zeros_like(pre_gb, dtype=bool)

    final_boundary = remove_small(final_boundary, min_boundary_area)
    final_boundary = fill_small_holes(final_boundary, hole_area)

    if final_dilate > 0:
        final_boundary = ndi.binary_dilation(final_boundary, iterations=final_dilate)

    pred_labels = boundary_to_grain_labels(final_boundary)

    np.save(out_dir / "composed_new_score.npy", new_score.astype(np.float32))
    np.save(out_dir / "composed_erase_score.npy", erase_score.astype(np.float32))
    np.save(out_dir / "composed_keep_old.npy", keep_old.astype(np.uint8))
    np.save(out_dir / "composed_new_boundary.npy", new_boundary.astype(np.uint8))
    np.save(out_dir / "composed_erase_boundary.npy", erase_boundary.astype(np.uint8))
    np.save(out_dir / "composed_final_boundary.npy", final_boundary.astype(np.uint8))
    np.save(out_dir / "composed_N_GRAIN.npy", pred_labels.astype(np.int32))

    save_mask_png(out_dir / "composed_final_boundary.png", final_boundary)
    save_mask_png(out_dir / "composed_final_interior.png", final_boundary, invert=True)
    save_label_png(out_dir / "composed_N_GRAIN.png", pred_labels)

    # debug image
    fig, axes = plt.subplots(1, 7, figsize=(21, 3.2))

    axes[0].imshow(pre_gb, cmap="gray")
    axes[0].set_title("pre_GB")

    axes[1].imshow(new_score, cmap="viridis")
    axes[1].set_title(f"new score\nthr={new_thr}")

    axes[2].imshow(erase_score, cmap="viridis")
    axes[2].set_title(f"erase score\nthr={erase_thr}")

    axes[3].imshow(keep_old, cmap="gray")
    axes[3].set_title("keep old")

    axes[4].imshow(new_boundary, cmap="gray")
    axes[4].set_title("add new")

    axes[5].imshow(final_boundary, cmap="gray")
    axes[5].set_title("final boundary")

    axes[6].imshow(final_boundary, cmap="gray")
    axes[6].set_title(f"final boundary\ncount={pred_labels.max()}")

    for ax in axes:
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(out_dir / "composed_debug.png", dpi=180)
    plt.close(fig)

    meta = {
        "run_dir": str(run_dir),
        "out_dir": str(out_dir),
        "labels": str(labels_used) if labels_used else None,
        "pre_gb_path": str(pre_gb_path) if pre_gb_path else None,
        "new_prob_path": str(new_path),
        "erase_prob_path": str(erase_path),
        "new_thr": float(new_thr),
        "erase_thr": float(erase_thr),
        "pre_gb_dilate": int(pre_gb_dilate),
        "new_dilate": int(new_dilate),
        "final_dilate": int(final_dilate),
        "min_boundary_area": int(min_boundary_area),
        "hole_area": int(hole_area),
        "restrict_erase_to_old_gb": bool(restrict_erase_to_old_gb),
        "new_info": new_info,
        "erase_info": erase_info,
        "grain_count": int(pred_labels.max()),
        "boundary_ratio": float(final_boundary.mean()),
        "fraction_guess": parse_fraction(run_dir),
    }

    with open(out_dir / "composed_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("[DONE]")
    print("  run_dir       :", run_dir)
    print("  out_dir       :", out_dir)
    print("  grain_count   :", pred_labels.max())
    print("  boundary_ratio:", final_boundary.mean())
    print("  new inverted  :", new_inv)
    print("  erase inverted:", erase_inv)


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--run-dir", required=True, help="V10 推理输出目录，里面应包含 new_prob / erase_prob / pre_gb 或 labels")
    ap.add_argument("--out-dir", default=None, help="输出目录；默认 run-dir/composed_decode")
    ap.add_argument("--labels", default=None, help="labels.npy，可选；如果 run-dir 里没有 pre_gb，则用 labels 生成 pre_gb")

    ap.add_argument("--new-thr", type=float, default=0.45)
    ap.add_argument("--erase-thr", type=float, default=0.85)

    ap.add_argument("--pre-gb-dilate", type=int, default=1)
    ap.add_argument("--new-dilate", type=int, default=0)
    ap.add_argument("--final-dilate", type=int, default=0)

    ap.add_argument("--min-boundary-area", type=int, default=8)
    ap.add_argument("--hole-area", type=int, default=0)

    ap.add_argument("--no-restrict-erase", action="store_true")

    args = ap.parse_args()

    run_dir = Path(args.run_dir).resolve()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else run_dir / "composed_decode"
    labels = Path(args.labels).resolve() if args.labels else None

    composed_decode_one(
        run_dir=run_dir,
        out_dir=out_dir,
        labels_path=labels,
        new_thr=args.new_thr,
        erase_thr=args.erase_thr,
        pre_gb_dilate=args.pre_gb_dilate,
        new_dilate=args.new_dilate,
        final_dilate=args.final_dilate,
        min_boundary_area=args.min_boundary_area,
        hole_area=args.hole_area,
        restrict_erase_to_old_gb=not args.no_restrict_erase,
    )


if __name__ == "__main__":
    main()