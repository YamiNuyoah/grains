import argparse
import itertools
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from skimage import morphology, measure, segmentation
from skimage.transform import resize


def load_first(run_dir, names):
    run_dir = Path(run_dir)
    for n in names:
        p = run_dir / n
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
    mask = np.asarray(mask).astype(np.uint8)
    if tuple(mask.shape) == tuple(target_shape):
        return mask.astype(bool)
    out = resize(
        mask,
        target_shape,
        order=0,
        preserve_range=True,
        anti_aliasing=False,
    )
    return out > 0.5


def to01(x):
    x = np.asarray(x, np.float32)
    mn = float(np.min(x))
    mx = float(np.max(x))
    if mx - mn < 1e-8:
        return np.zeros_like(x, dtype=np.float32)
    return (x - mn) / (mx - mn)


def remove_small_components(mask, min_size):
    lab = measure.label(mask, connectivity=2)
    out = np.zeros_like(mask, dtype=bool)
    for rid in range(1, lab.max() + 1):
        comp = (lab == rid)
        if comp.sum() >= min_size:
            out |= comp
    return out


def skeleton_keep_long(mask, min_line_len):
    sk = morphology.skeletonize(mask > 0)
    lab = measure.label(sk, connectivity=2)
    out = np.zeros_like(sk, dtype=bool)
    for rid in range(1, lab.max() + 1):
        comp = (lab == rid)
        if comp.sum() >= min_line_len:
            out |= comp
    return out


def count_grains(boundary):
    # boundary=True 表示边界
    regions = measure.label(~boundary, connectivity=1)
    ids = np.unique(regions)
    ids = ids[ids != 0]
    return len(ids), regions


def overlay_rgb(pre_gb, add_new, final_boundary):
    h, w = pre_gb.shape
    img = np.zeros((h, w, 3), dtype=np.float32)

    # 红：final extra
    # 绿：hit / overlap
    # 蓝：miss (old only)
    old = pre_gb > 0
    new = add_new > 0
    fin = final_boundary > 0

    extra = fin & (~old)
    hit = fin & old
    miss = old & (~fin)

    img[..., 0] = extra.astype(np.float32)   # red
    img[..., 1] = hit.astype(np.float32)     # green
    img[..., 2] = miss.astype(np.float32)    # blue
    return img


def save_debug(out_png, pre_gb, new_score, keep_old, add_new, final_boundary, n_grain):
    fig, axes = plt.subplots(1, 6, figsize=(18, 3))
    axes[0].imshow(pre_gb, cmap="gray")
    axes[0].set_title("pre_GB")

    axes[1].imshow(new_score, cmap="viridis")
    axes[1].set_title("new score")

    axes[2].imshow(keep_old, cmap="gray")
    axes[2].set_title("keep old")

    axes[3].imshow(add_new, cmap="gray")
    axes[3].set_title("add new")

    axes[4].imshow(final_boundary, cmap="gray")
    axes[4].set_title("final boundary")

    _, reg = count_grains(final_boundary)
    axes[5].imshow(reg, cmap="tab20")
    axes[5].set_title(f"N_GRAIN={n_grain}")

    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


def decode_one(
    run_dir,
    labels_path,
    new_thr,
    old_exclude,
    min_line_len,
    max_add_ratio,
    close_iter,
    min_area,
):
    run_dir = Path(run_dir)
    labels = np.load(labels_path)
    pre_gb_raw = boundary_from_labels(labels)

    new_raw, new_path = load_first(
        run_dir,
        ["new_prob.npy", "new_score.npy", "pred_new.npy", "final_prob.npy", "decode_prob.npy"]
    )
    if new_raw is None:
        raise FileNotFoundError(f"Cannot find new score/prob in {run_dir}")

    target_shape = np.asarray(new_raw).shape[-2:]
    pre_gb = resize_bool_nearest(pre_gb_raw, target_shape)
    new_score = to01(new_raw)

    # 候选新边界
    cand = new_score >= float(new_thr)

    # 不允许太靠近旧边界
    if old_exclude > 0:
        old_buf = ndi.binary_dilation(pre_gb, iterations=int(old_exclude))
        cand = cand & (~old_buf)

    # 小区域先去掉
    cand = remove_small_components(cand, min_area)

    # skeleton
    add_new = skeleton_keep_long(cand, min_line_len)

    # 限制新增边界总量
    old_pixels = max(1, int(pre_gb.sum()))
    new_pixels = int(add_new.sum())
    ratio = new_pixels / old_pixels

    if ratio > max_add_ratio:
        # 如果太多，就按分量大小从大到小保留直到不超限
        lab = measure.label(add_new, connectivity=2)
        comps = []
        for rid in range(1, lab.max() + 1):
            comp = (lab == rid)
            comps.append((comp.sum(), comp))
        comps.sort(key=lambda x: x[0], reverse=True)

        kept = np.zeros_like(add_new, dtype=bool)
        cur = 0
        limit = int(max_add_ratio * old_pixels)
        for sz, comp in comps:
            if cur + sz <= limit:
                kept |= comp
                cur += sz
        add_new = kept

    keep_old = pre_gb.copy()
    final_boundary = keep_old | add_new

    if close_iter > 0:
        final_boundary = ndi.binary_closing(final_boundary, iterations=int(close_iter))

    final_boundary = morphology.thin(final_boundary)
    n_grain, regions = count_grains(final_boundary)

    return {
        "pre_gb": pre_gb,
        "new_score": new_score,
        "keep_old": keep_old,
        "add_new": add_new,
        "final_boundary": final_boundary,
        "regions": regions,
        "n_grain": n_grain,
        "new_pixels": int(add_new.sum()),
        "old_pixels": int(pre_gb.sum()),
        "ratio": float(add_new.sum()) / max(1, int(pre_gb.sum())),
        "source_file": str(new_path),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out-root", required=True)

    ap.add_argument("--new-thrs", nargs="+", type=float, default=[0.45, 0.50, 0.55])
    ap.add_argument("--old-excludes", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--min-line-lens", nargs="+", type=int, default=[8, 12, 20])
    ap.add_argument("--max-add-ratios", nargs="+", type=float, default=[0.01, 0.02, 0.03])
    ap.add_argument("--close-iters", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--min-area", type=int, default=8)
    args = ap.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    summary_rows = []

    combos = list(itertools.product(
        args.new_thrs,
        args.old_excludes,
        args.min_line_lens,
        args.max_add_ratios,
        args.close_iters,
    ))

    print(f"[INFO] total combos = {len(combos)}")

    for idx, (new_thr, old_exclude, min_line_len, max_add_ratio, close_iter) in enumerate(combos, 1):
        tag = (
            f"new{new_thr:.2f}_"
            f"oldex{old_exclude}_"
            f"len{min_line_len}_"
            f"ratio{max_add_ratio:.3f}_"
            f"close{close_iter}"
        )
        out_dir = out_root / tag
        out_dir.mkdir(parents=True, exist_ok=True)

        print(f"[{idx}/{len(combos)}] {tag}")

        res = decode_one(
            run_dir=args.run_dir,
            labels_path=args.labels,
            new_thr=new_thr,
            old_exclude=old_exclude,
            min_line_len=min_line_len,
            max_add_ratio=max_add_ratio,
            close_iter=close_iter,
            min_area=args.min_area,
        )

        np.save(out_dir / "pre_gb.npy", res["pre_gb"].astype(np.uint8))
        np.save(out_dir / "new_score.npy", res["new_score"].astype(np.float32))
        np.save(out_dir / "keep_old.npy", res["keep_old"].astype(np.uint8))
        np.save(out_dir / "add_new.npy", res["add_new"].astype(np.uint8))
        np.save(out_dir / "final_boundary.npy", res["final_boundary"].astype(np.uint8))
        np.save(out_dir / "N_GRAIN.npy", res["regions"].astype(np.int32))

        save_debug(
            out_dir / "debug.png",
            res["pre_gb"],
            res["new_score"],
            res["keep_old"],
            res["add_new"],
            res["final_boundary"],
            res["n_grain"],
        )

        summary_rows.append({
            "tag": tag,
            "new_thr": new_thr,
            "old_exclude": old_exclude,
            "min_line_len": min_line_len,
            "max_add_ratio": max_add_ratio,
            "close_iter": close_iter,
            "n_grain": res["n_grain"],
            "new_pixels": res["new_pixels"],
            "old_pixels": res["old_pixels"],
            "new_old_ratio": res["ratio"],
            "source_file": res["source_file"],
        })

    csv_path = out_root / "summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"[DONE] summary saved to: {csv_path}")


if __name__ == "__main__":
    main()