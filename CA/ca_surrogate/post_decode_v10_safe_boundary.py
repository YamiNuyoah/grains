# -*- coding: utf-8 -*-
"""
V10 composed 后处理安全版：
目标：
1. 永远保留旧晶界 pre_GB
2. 不再用 erase_score 删除旧晶界
3. new_score 只提取“细线骨架”，不允许整块区域进入 final_boundary
4. 输出 final_boundary.npy / N_GRAIN.npy / composed_debug_safe.png

用法示例：
python .\ca_surrogate\post_decode_v10_safe_boundary.py `
  --run-dir "...\\fraction_0.990" `
  --labels "...\\damask_input\\labels.npy" `
  --new-thr 0.55 `
  --old-dilate 0 `
  --old-exclude 2 `
  --min-line-len 20 `
  --max-add-ratio 0.015
"""

import argparse
from pathlib import Path
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy import ndimage as ndi


def norm01(x):
    x = np.asarray(x, dtype=np.float32)
    lo, hi = np.nanpercentile(x, [1, 99])
    if hi <= lo:
        lo, hi = float(np.nanmin(x)), float(np.nanmax(x))
    if hi <= lo:
        return np.zeros_like(x, dtype=np.float32)
    y = (x - lo) / (hi - lo)
    return np.clip(y, 0, 1).astype(np.float32)


def load_first(run_dir: Path, names):
    for name in names:
        p = run_dir / name
        if p.exists():
            return np.load(p), p
    return None, None


def boundary_from_labels(labels):
    labels = np.asarray(labels)
    b = np.zeros(labels.shape, dtype=bool)
    b[1:, :] |= labels[1:, :] != labels[:-1, :]
    b[:-1, :] |= labels[1:, :] != labels[:-1, :]
    b[:, 1:] |= labels[:, 1:] != labels[:, :-1]
    b[:, :-1] |= labels[:, 1:] != labels[:, :-1]
    return b

def resize_bool_nearest(mask, target_shape):
    """
    把 bool mask 用最近邻缩放到 target_shape。
    这里不能用双线性，否则晶界会被模糊。
    """
    mask = np.asarray(mask).astype(np.uint8)

    if tuple(mask.shape) == tuple(target_shape):
        return mask.astype(bool)

    try:
        import cv2
        resized = cv2.resize(
            mask,
            (int(target_shape[1]), int(target_shape[0])),
            interpolation=cv2.INTER_NEAREST,
        )
        return resized.astype(bool)
    except Exception:
        zoom_y = target_shape[0] / mask.shape[0]
        zoom_x = target_shape[1] / mask.shape[1]
        resized = ndi.zoom(mask, (zoom_y, zoom_x), order=0)
        return resized.astype(bool)

def skeletonize_safe(mask):
    mask = mask.astype(bool)

    try:
        from skimage.morphology import skeletonize
        return skeletonize(mask).astype(bool)
    except Exception:
        # 没有 skimage 时的简易退化版：用距离变换取中心线近似
        dist = ndi.distance_transform_edt(mask)
        mx = ndi.maximum_filter(dist, size=3)
        skel = mask & (dist >= mx - 1e-6) & (dist > 0)
        return skel.astype(bool)


def remove_small_components(mask, min_size=20):
    lab, n = ndi.label(mask)
    if n <= 0:
        return mask.astype(bool)

    sizes = np.bincount(lab.ravel())
    keep = np.zeros(n + 1, dtype=bool)
    keep[1:] = sizes[1:] >= int(min_size)
    return keep[lab]


def keep_top_by_score(mask, score, max_ratio):
    mask = mask.astype(bool)
    max_pix = int(mask.size * float(max_ratio))
    if max_pix <= 0:
        return np.zeros_like(mask, dtype=bool)

    idx = np.flatnonzero(mask.ravel())
    if idx.size <= max_pix:
        return mask

    vals = score.ravel()[idx]
    order = np.argsort(vals)[::-1]
    keep_idx = idx[order[:max_pix]]

    out = np.zeros(mask.size, dtype=bool)
    out[keep_idx] = True
    return out.reshape(mask.shape)


def make_grain_labels_from_boundary(boundary):
    """
    boundary=True 表示晶界。
    非晶界区域做连通域，得到 N_GRAIN。
    """
    interior = ~boundary.astype(bool)
    lab, n = ndi.label(interior)

    # 晶界位置设为 0，晶粒从 1 开始
    out = lab.astype(np.int32)
    out[boundary] = 0
    return out, int(n)


def save_debug(out_path, pre_gb, new_score, erase_score, keep_old, add_new, final_boundary, grain_labels):
    fig, axes = plt.subplots(1, 7, figsize=(22, 4), dpi=160)

    axes[0].imshow(pre_gb, cmap="gray")
    axes[0].set_title("pre_GB")

    axes[1].imshow(new_score, cmap="viridis", vmin=0, vmax=1)
    axes[1].set_title("new score")

    if erase_score is None:
        axes[2].imshow(np.zeros_like(new_score), cmap="viridis", vmin=0, vmax=1)
        axes[2].set_title("erase score none")
    else:
        axes[2].imshow(erase_score, cmap="viridis", vmin=0, vmax=1)
        axes[2].set_title("erase score ignored")

    axes[3].imshow(keep_old, cmap="gray")
    axes[3].set_title("keep old")

    axes[4].imshow(add_new, cmap="gray")
    axes[4].set_title("add new skeleton")

    axes[5].imshow(final_boundary, cmap="gray")
    axes[5].set_title("final boundary")

    axes[6].imshow(grain_labels, cmap="tab20")
    axes[6].set_title(f"N_GRAIN count={int(grain_labels.max())}")

    for ax in axes:
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--labels", required=True)

    ap.add_argument("--new-thr", type=float, default=0.55)
    ap.add_argument("--old-dilate", type=int, default=0)
    ap.add_argument("--old-exclude", type=int, default=2)
    ap.add_argument("--min-line-len", type=int, default=20)
    ap.add_argument("--max-add-ratio", type=float, default=0.015)
    ap.add_argument("--close-iter", type=int, default=1)

    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    labels_path = Path(args.labels)

    labels = np.load(labels_path)
    pre_gb_raw = boundary_from_labels(labels)

    # 优先用 new_prob/new_score；没有就尝试 final_prob
    new_raw, new_path = load_first(
        run_dir,
        [
            "new_prob.npy",
            "new_score.npy",
            "pred_new.npy",
            "final_prob.npy",
            "decode_prob.npy",
        ],
    )

    if new_raw is None:
        raise FileNotFoundError(
            f"Cannot find new_prob/new_score/final_prob under: {run_dir}"
        )

    # 关键修复：模型输出是 256×256，labels 可能是 400×400，
    # 所以 pre_GB 必须缩放到 new_raw 的尺寸。
    target_shape = np.asarray(new_raw).shape[-2:]
    pre_gb = resize_bool_nearest(pre_gb_raw, target_shape)

    print("[SHAPE]")
    print("labels        :", labels.shape)
    print("pre_gb raw    :", pre_gb_raw.shape)
    print("new_raw       :", np.asarray(new_raw).shape)
    print("pre_gb resized:", pre_gb.shape)

    erase_raw, erase_path = load_first(
        run_dir,
        [
            "erase_prob.npy",
            "erase_score.npy",
            "pred_erase.npy",
        ],
    )

    new_score = norm01(new_raw)
    erase_score = norm01(erase_raw) if erase_raw is not None else None

    keep_old = pre_gb.copy()

    if args.old_dilate > 0:
        keep_old = ndi.binary_dilation(keep_old, iterations=args.old_dilate)

    # 1) new_score 阈值先得到候选区域
    cand = new_score >= float(args.new_thr)

    # 2) 不能让整块区域进 final_boundary，必须骨架化
    cand = skeletonize_safe(cand)

    # 3) 去掉紧贴旧晶界的假新增线，避免只是把旧线变粗
    if args.old_exclude > 0:
        old_buf = ndi.binary_dilation(pre_gb, iterations=int(args.old_exclude))
        cand = cand & (~old_buf)

    # 4) 过滤短碎线
    cand = remove_small_components(cand, min_size=int(args.min_line_len))

    # 5) 限制新增线比例，防止又变成大面积污染
    cand = keep_top_by_score(cand, new_score, max_ratio=float(args.max_add_ratio))

    # 6) 可以轻微闭合新增线，但不能膨胀成块
    if args.close_iter > 0:
        cand = ndi.binary_closing(cand, iterations=int(args.close_iter))
        cand = skeletonize_safe(cand)
        cand = remove_small_components(cand, min_size=int(args.min_line_len))

    add_new = cand.astype(bool)

    # 关键：不删除旧晶界
    final_boundary = keep_old | add_new

    grain_labels, grain_count = make_grain_labels_from_boundary(final_boundary)

    np.save(run_dir / "safe_keep_old.npy", keep_old.astype(np.uint8))
    np.save(run_dir / "safe_add_new.npy", add_new.astype(np.uint8))
    np.save(run_dir / "safe_final_boundary.npy", final_boundary.astype(np.uint8))
    np.save(run_dir / "N_GRAIN.npy", grain_labels.astype(np.int32))
    np.save(run_dir / "final_boundary.npy", final_boundary.astype(np.uint8))

    save_debug(
        run_dir / "composed_debug_safe.png",
        pre_gb=pre_gb,
        new_score=new_score,
        erase_score=erase_score,
        keep_old=keep_old,
        add_new=add_new,
        final_boundary=final_boundary,
        grain_labels=grain_labels,
    )

    print("[DONE]")
    print("run_dir      :", run_dir)
    print("new source   :", new_path)
    print("erase source :", erase_path)
    print("new_thr      :", args.new_thr)
    print("add_new pix  :", int(add_new.sum()))
    print("final pix    :", int(final_boundary.sum()))
    print("grain_count  :", grain_count)
    print("debug        :", run_dir / "composed_debug_safe.png")


if __name__ == "__main__":
    main()