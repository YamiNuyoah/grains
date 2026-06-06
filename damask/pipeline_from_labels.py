#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
pipeline_from_labels.py

作用：
1. 从 watershed 分割得到的 labels.npy 读取二维晶粒标签图
2. 自动将 labels==0 的边界/背景像素融入最近非 0 晶粒（默认开启）
3. 合并小晶粒（可选）
4. 将标签重编号为 0-based 连续 grain ID
4. 生成几何特征图：
   - GS_map.npy   : 晶粒尺寸图（等效直径, um）
   - LGB_map.npy  : 到最近晶界距离（um）
   - LGC_map.npy  : 到晶粒核心/质心的归一化距离（0~1）
   - GB_mask.npy  : 晶界二值图
5. 保存 metadata.json / grain_stats.csv
6. 可选生成 srx_inputs.npy（供 surrogate / 调试用）

不负责：
- polycrystal.vti
- material.yaml
- load.yaml
- numerics.yaml

这些交给后续 auto_prepare_damask_inputs.py
"""

import argparse
import csv
import json
import traceback
from pathlib import Path

import numpy as np
from scipy import ndimage
from skimage import measure


# -----------------------------
# 基础工具
# -----------------------------
def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def save_json(obj, path: Path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def load_labels(path: Path) -> np.ndarray:
    arr = np.load(path)
    if arr.ndim != 2:
        raise ValueError(f"labels must be 2D, got shape={arr.shape}")
    if not np.issubdtype(arr.dtype, np.integer):
        arr = arr.astype(np.int32)
    return arr


def label_basic_info(labels: np.ndarray) -> dict:
    """返回标签图的基本检查信息。"""
    unique_ids = np.unique(labels)
    return {
        "shape": list(labels.shape),
        "dtype": str(labels.dtype),
        "min": int(labels.min()) if labels.size else None,
        "max": int(labels.max()) if labels.size else None,
        "n_unique": int(len(unique_ids)),
        "has_zero": bool(np.any(labels == 0)),
        "zero_count": int(np.sum(labels == 0)),
        "zero_fraction": float(np.mean(labels == 0)) if labels.size else 0.0,
        "unique_preview": [int(x) for x in unique_ids[:50]],
    }


def fill_zero_with_nearest_label(labels: np.ndarray) -> np.ndarray:
    """
    将 labels==0 的边界/背景像素填充为最近的非 0 label。

    用途：
    - infer.py 输出给 DAMASK 的 labels.npy 应该是 1..N；
    - 如果中间仍残留 0，通常代表晶界/背景；
    - 在这里先把 0 融入邻近晶粒，再进行 0-based 重编号。

    注意：
    - 这一步处理的是 pipeline 的输入 labels；
    - 后续 relabel_zero_based 后会再次出现 0，但那时 0 是正常的第一个 grain id，
      不是边界区域。
    """
    labels = labels.copy().astype(np.int32)
    zero_mask = labels == 0

    if not np.any(zero_mask):
        return labels

    if not np.any(labels != 0):
        raise ValueError("labels 全部为 0，无法填充到最近晶粒。")

    _, indices = ndimage.distance_transform_edt(
        zero_mask,
        return_distances=True,
        return_indices=True,
    )

    labels[zero_mask] = labels[
        indices[0][zero_mask],
        indices[1][zero_mask],
    ]

    return labels


# -----------------------------
# 标签清洗与重编号
# -----------------------------
def merge_small_regions(labels: np.ndarray, min_area: int = 20, dilation_iters: int = 2) -> np.ndarray:
    """
    合并面积小于 min_area 的小区域到邻域中出现最多的相邻晶粒。
    注意：这里假设 labels 中不同整数代表不同 grain id。
    """
    labels = labels.copy()

    # regionprops 要求正整数标签；若原始包含负数不适用，这里默认没有负数
    props = measure.regionprops(labels.astype(np.int32))
    small_labels = [p.label for p in props if p.area < min_area]

    if len(small_labels) == 0:
        return labels

    for gid in small_labels:
        mask = (labels == gid)
        if not np.any(mask):
            continue

        neigh = ndimage.binary_dilation(mask, iterations=dilation_iters)
        neigh_ids = labels[neigh]
        neigh_ids = neigh_ids[neigh_ids != gid]

        if neigh_ids.size == 0:
            # 没有邻居时跳过
            continue

        # 用出现最多的邻居 grain id 作为合并目标
        target = np.bincount(neigh_ids.astype(np.int64)).argmax()
        labels[mask] = target

    return labels


def relabel_zero_based(labels: np.ndarray):
    """
    将 labels 重映射为连续 0-based grain id。
    例如原标签 [3,7,9] -> [0,1,2]
    """
    unique_ids = np.unique(labels)
    id_map = {int(old): int(new) for new, old in enumerate(unique_ids)}
    labels_new = np.vectorize(id_map.get, otypes=[np.int32])(labels)
    return labels_new, id_map


# -----------------------------
# 几何特征计算
# -----------------------------
def compute_gb_mask(labels: np.ndarray) -> np.ndarray:
    """
    生成晶界二值图，边界像素为 1，晶内为 0
    """
    gb = np.zeros_like(labels, dtype=np.uint8)

    # 上下比较
    diff_ud = (labels[:-1, :] != labels[1:, :])
    gb[:-1, :] |= diff_ud
    gb[1:, :]  |= diff_ud

    # 左右比较
    diff_lr = (labels[:, :-1] != labels[:, 1:])
    gb[:, :-1] |= diff_lr
    gb[:, 1:]  |= diff_lr

    return gb.astype(np.uint8)


def compute_geometry_maps(labels: np.ndarray, um_per_px: float):
    """
    返回：
    gs_map  : 每个像素所属晶粒的等效直径（um）
    lgb_map : 到最近晶界距离（um）
    lgc_map : 到晶粒核心/质心的归一化距离（0~1）
    gb_mask : 晶界二值图
    """
    h, w = labels.shape
    gb_mask = compute_gb_mask(labels)

    # 距离最近晶界距离（单位 um）
    # distance_transform_edt 中，非零点到最近零点距离
    # 所以这里对“非晶界区域”做 EDT
    non_gb = (1 - gb_mask).astype(np.uint8)
    lgb_map = ndimage.distance_transform_edt(non_gb) * um_per_px
    lgb_map = lgb_map.astype(np.float32)

    # regionprops 需要正标签，因此 +1
    props = measure.regionprops(labels + 1)

    gs_map = np.zeros((h, w), dtype=np.float32)
    lgc_map = np.zeros((h, w), dtype=np.float32)

    for p in props:
        gid = p.label - 1
        mask = (labels == gid)
        if not np.any(mask):
            continue

        area_px = float(p.area)
        # 等效直径：直径使得圆面积等于该晶粒面积
        eq_diameter_px = np.sqrt(4.0 * area_px / np.pi)
        eq_diameter_um = eq_diameter_px * um_per_px
        gs_map[mask] = eq_diameter_um

        cy, cx = p.centroid
        yy, xx = np.where(mask)
        dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        if dist.size > 0:
            dmax = max(float(dist.max()), 1e-8)
            lgc_map[yy, xx] = (dist / dmax).astype(np.float32)

    return gs_map, lgb_map, lgc_map, gb_mask


def save_grain_stats(labels: np.ndarray, um_per_px: float, out_csv: Path):
    """
    保存每个 grain 的统计信息
    """
    props = measure.regionprops(labels + 1)

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "grain_id",
            "area_px",
            "area_um2",
            "eq_diameter_px",
            "eq_diameter_um",
            "centroid_x_px",
            "centroid_y_px",
        ])

        for p in props:
            gid = p.label - 1
            area_px = float(p.area)
            area_um2 = area_px * (um_per_px ** 2)
            eq_diameter_px = np.sqrt(4.0 * area_px / np.pi)
            eq_diameter_um = eq_diameter_px * um_per_px
            cy, cx = p.centroid

            writer.writerow([
                int(gid),
                area_px,
                area_um2,
                eq_diameter_px,
                eq_diameter_um,
                cx,
                cy,
            ])


# -----------------------------
# patch / surrogate 输入构建
# -----------------------------
def build_srx_input_stack(gs_map, lgb_map, lgc_map, gb_mask):
    """
    构建一个基础输入 stack:
    channel 顺序:
    0: GS_map
    1: LGB_map
    2: LGC_map
    3: GB_mask
    shape = (H, W, 4)
    """
    stack = np.stack([
        gs_map.astype(np.float32),
        lgb_map.astype(np.float32),
        lgc_map.astype(np.float32),
        gb_mask.astype(np.float32),
    ], axis=-1)
    return stack


def extract_center_patches(arr: np.ndarray, patch_size_px: int):
    """
    将整张图按非重叠 patch 切分。
    输入 arr shape: (H, W, C)
    输出 patches shape: (N, patch_size, patch_size, C)
    """
    h, w, c = arr.shape
    ph = patch_size_px
    pw = patch_size_px

    if ph <= 0 or pw <= 0:
        raise ValueError("patch_size_px must be positive")

    n_h = h // ph
    n_w = w // pw

    if n_h == 0 or n_w == 0:
        raise ValueError(
            f"patch size {patch_size_px} is too large for image shape {(h, w)}"
        )

    cropped = arr[:n_h * ph, :n_w * pw, :]
    patches = []

    for i in range(n_h):
        for j in range(n_w):
            patch = cropped[i * ph:(i + 1) * ph, j * pw:(j + 1) * pw, :]
            patches.append(patch)

    patches = np.stack(patches, axis=0).astype(np.float32)
    return patches


# -----------------------------
# 单 case 处理
# -----------------------------
def process_case(
    labels_path: Path,
    out_dir: Path,
    um_per_px: float,
    min_area: int = 20,
    patch_um: float = 50.0,
    save_patches: bool = False,
    seed: int = 42,
    zero_mode: str = "fill",
):
    np.random.seed(seed)
    ensure_dir(out_dir)

    report = {
        "labels_path": str(labels_path),
        "out_dir": str(out_dir),
        "status": "ok",
        "steps": [],
    }

    try:
        # 1. 读取 labels
        labels_raw = load_labels(labels_path).astype(np.int32)
        raw_info = label_basic_info(labels_raw)
        report["steps"].append({
            "step": "load_labels",
            **raw_info,
        })

        print(
            f"[labels input] min={raw_info['min']}, max={raw_info['max']}, "
            f"has_zero={raw_info['has_zero']}, zero_fraction={raw_info['zero_fraction']:.4%}"
        )

        # 2. 保险处理：把输入 labels 中的 0 边界/背景融入最近晶粒
        zero_mode = str(zero_mode).lower().strip()
        if zero_mode not in ("fill", "keep"):
            raise ValueError("zero_mode must be 'fill' or 'keep'")

        if zero_mode == "fill":
            labels_zero_fixed = fill_zero_with_nearest_label(labels_raw)
        else:
            labels_zero_fixed = labels_raw.copy()

        zero_fixed_info = label_basic_info(labels_zero_fixed)
        report["steps"].append({
            "step": "zero_boundary_fill",
            "zero_mode": zero_mode,
            **zero_fixed_info,
        })

        print(
            f"[after zero fill] min={zero_fixed_info['min']}, max={zero_fixed_info['max']}, "
            f"has_zero={zero_fixed_info['has_zero']}, zero_fraction={zero_fixed_info['zero_fraction']:.4%}"
        )

        # 3. 合并小区域
        labels_merged = merge_small_regions(labels_zero_fixed, min_area=min_area)

        # 4. 重编号为 0-based
        labels_clean, id_map = relabel_zero_based(labels_merged)

        # 保存处理后的 labels
        np.save(out_dir / "labels.npy", labels_clean)

        # 4. 保存像素尺寸
        save_json({"um_per_pixel": float(um_per_px)}, out_dir / "pixel_size.json")

        # 5. 计算几何图
        gs_map, lgb_map, lgc_map, gb_mask = compute_geometry_maps(labels_clean, um_per_px)

        np.save(out_dir / "GS_map.npy", gs_map)
        np.save(out_dir / "LGB_map.npy", lgb_map)
        np.save(out_dir / "LGC_map.npy", lgc_map)
        np.save(out_dir / "GB_mask.npy", gb_mask)

        # 6. grain stats
        save_grain_stats(labels_clean, um_per_px, out_dir / "grain_stats.csv")

        # 7. metadata
        metadata = {
            "shape": list(labels_clean.shape),
            "n_grains": int(labels_clean.max() + 1),
            "um_per_pixel": float(um_per_px),
            "min_area": int(min_area),
            "patch_um": float(patch_um),
            "source_labels": str(labels_path),
            "zero_mode": zero_mode,
            "input_has_zero_before_fill": raw_info["has_zero"],
            "input_zero_fraction_before_fill": raw_info["zero_fraction"],
            "has_zero_after_zero_fill": zero_fixed_info["has_zero"],
            "labels_clean_min": int(labels_clean.min()),
            "labels_clean_max": int(labels_clean.max()),
            "old_to_new": {str(k): int(v) for k, v in id_map.items()},
        }
        save_json(metadata, out_dir / "metadata.json")

        report["steps"].append({
            "step": "feature_maps",
            "n_grains": metadata["n_grains"],
        })

        # 8. 可选：保存 surrogate patch 输入
        if save_patches:
            stack = build_srx_input_stack(gs_map, lgb_map, lgc_map, gb_mask)
            patch_size_px = int(round(patch_um / um_per_px))
            patch_size_px = max(4, patch_size_px)

            patches = extract_center_patches(stack, patch_size_px=patch_size_px)
            np.save(out_dir / "srx_inputs.npy", patches)

            patch_meta = {
                "patch_um": float(patch_um),
                "patch_size_px": int(patch_size_px),
                "num_patches": int(patches.shape[0]),
                "channels": ["GS_map", "LGB_map", "LGC_map", "GB_mask"],
                "patch_shape": list(patches.shape),
            }
            save_json(patch_meta, out_dir / "patch_metadata.json")

            report["steps"].append({
                "step": "save_patches",
                "num_patches": int(patches.shape[0]),
                "patch_size_px": int(patch_size_px),
            })

        save_json(report, out_dir / "pipeline_report.json")
        return report

    except Exception as e:
        report["status"] = "error"
        report["error"] = str(e)
        report["traceback"] = traceback.format_exc()
        save_json(report, out_dir / "pipeline_report.json")
        return report


# -----------------------------
# CLI
# -----------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Build cleaned labels and geometry maps from watershed labels.npy"
    )
    parser.add_argument("--labels", type=str, required=True, help="Path to input labels.npy")
    parser.add_argument("--out", type=str, required=True, help="Output directory")
    parser.add_argument("--min-area", type=int, default=20, help="Minimum grain area in pixels")
    parser.add_argument("--patch-um", type=float, default=0.213, help="Patch size in um for optional srx_inputs.npy")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--um-per-px", type=float, default=None, help="Pixel size in um/px")
    parser.add_argument("--save-patches", action="store_true", help="Save srx_inputs.npy patches")
    parser.add_argument(
        "--zero-mode",
        type=str,
        default="fill",
        choices=["fill", "keep"],
        help="fill=把输入 labels 中的 0 当作边界/背景并融入最近晶粒；keep=保留 0 作为普通 label",
    )
    args = parser.parse_args()

    labels_path = Path(args.labels)
    out_dir = Path(args.out)

    if not labels_path.exists():
        raise FileNotFoundError(f"labels file not found: {labels_path}")

    # 若未显式指定 um_per_px，则尝试从 labels 同目录下 pixel_size.json 读取
    um_per_px = args.um_per_px
    if um_per_px is None:
        pixel_json = labels_path.parent / "pixel_size.json"
        if pixel_json.exists():
            with open(pixel_json, "r", encoding="utf-8") as f:
                pj = json.load(f)
            um_per_px = float(pj.get("um_per_pixel", 0.2123))
        else:
            um_per_px = 0.2123

    report = process_case(
        labels_path=labels_path,
        out_dir=out_dir,
        um_per_px=um_per_px,
        min_area=args.min_area,
        patch_um=args.patch_um,
        save_patches=args.save_patches,
        seed=args.seed,
        zero_mode=args.zero_mode,
    )

    if report["status"] == "ok":
        print(f"[OK] pipeline finished for {labels_path}")
        print(f"     output -> {out_dir}")
    else:
        print(f"[ERROR] pipeline failed for {labels_path}")
        print(report.get("error", "unknown error"))


if __name__ == "__main__":
    main()