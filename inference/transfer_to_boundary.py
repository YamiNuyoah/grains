#!/usr/bin/env python3
# long_boundary_binary.py
# 目标：从显微图中提取“连起来的长晶界”，生成白底黑线二值图。
# 输出的二值图可直接交给你现有 infer.py 的 binary input 分支使用。

import argparse
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.signal import convolve2d
from scipy.spatial import cKDTree
from skimage.draw import line
from skimage.measure import label, regionprops
from skimage.morphology import (
    skeletonize,
    binary_closing,
    binary_dilation,
    remove_small_objects,
    disk,
)


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def imread_unicode(path: Path, flags=cv2.IMREAD_GRAYSCALE):
    """兼容 Windows 中文路径读取。"""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, flags)
    if img is None:
        raise RuntimeError(f"Failed to read image: {path}")
    return img


def imwrite_unicode(path: Path, img: np.ndarray):
    """兼容 Windows 中文路径写入。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower()
    if ext == "":
        path = path.with_suffix(".png")
        ext = ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise RuntimeError(f"Failed to encode image: {path}")
    buf.tofile(str(path))


def normalize01(x: np.ndarray, mask=None):
    x = x.astype(np.float32)
    if mask is not None and np.any(mask):
        vals = x[mask]
    else:
        vals = x.ravel()

    if vals.size == 0:
        return np.zeros_like(x, dtype=np.float32)

    lo, hi = np.percentile(vals, [1, 99])
    if hi <= lo + 1e-6:
        return np.zeros_like(x, dtype=np.float32)

    x = np.clip(x, lo, hi)
    return ((x - lo) / (hi - lo + 1e-6)).astype(np.float32)


def build_ignore_mask(
    shape,
    border_px=5,
    mask_scale_bar=True,
    scale_x0=0.68,
    scale_y0=0.76,
):
    """
    忽略区域：
    1. 图像外框；
    2. 右下角比例尺/文字区域。
    这些区域会被设成白底，不参与晶界检测。
    """
    h, w = shape[:2]
    ignore = np.zeros((h, w), dtype=bool)

    b = int(max(0, border_px))
    if b > 0:
        ignore[:b, :] = True
        ignore[-b:, :] = True
        ignore[:, :b] = True
        ignore[:, -b:] = True

    if mask_scale_bar:
        x0 = int(np.clip(scale_x0, 0.0, 1.0) * w)
        y0 = int(np.clip(scale_y0, 0.0, 1.0) * h)
        ignore[y0:, x0:] = True

    return ignore


def estimate_boundary_support(gray: np.ndarray, ignore_mask=None, blackhat_kernel=21):
    """
    生成晶界支持图：
    - 主要抓“暗的细长线”：local background - image
    - blackhat 增强暗线
    - Sobel 只作为辅助，避免把晶内纹理全当边界
    """
    gray = gray.astype(np.uint8)

    if ignore_mask is None:
        ignore_mask = np.zeros_like(gray, dtype=bool)

    work = gray.copy()
    if np.any(~ignore_mask):
        bg_value = int(np.median(work[~ignore_mask]))
    else:
        bg_value = int(np.median(work))
    work[ignore_mask] = bg_value

    # 降低 JPG 网点/噪声
    work = cv2.medianBlur(work, 3)

    # 轻微均衡，但不要太强，否则晶内纹理会被放大
    clahe = cv2.createCLAHE(clipLimit=1.2, tileGridSize=(8, 8))
    eq = clahe.apply(work)

    # 暗线：局部背景 - 当前像素
    bg_ks = max(15, int(blackhat_kernel) * 2 + 1)
    if bg_ks % 2 == 0:
        bg_ks += 1
    local_bg = cv2.medianBlur(eq, bg_ks)
    darkness = np.maximum(local_bg.astype(np.float32) - eq.astype(np.float32), 0.0)
    darkness = normalize01(darkness, ~ignore_mask)

    # blackhat：暗线增强
    k = max(5, int(blackhat_kernel))
    if k % 2 == 0:
        k += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    blackhat = cv2.morphologyEx(eq, cv2.MORPH_BLACKHAT, kernel).astype(np.float32)
    blackhat = normalize01(blackhat, ~ignore_mask)

    # Sobel 边缘：只作为辅助
    blur = cv2.GaussianBlur(eq, (0, 0), sigmaX=0.8)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    grad = normalize01(grad, ~ignore_mask)

    # 关键：以暗线为主，梯度为辅
    support = np.maximum(0.85 * darkness, 0.75 * blackhat)
    support = np.maximum(support, 0.35 * grad * np.maximum(darkness, blackhat))
    support = normalize01(support, ~ignore_mask)
    support[ignore_mask] = 0.0

    return support, eq


def hysteresis_threshold(support, ignore_mask, high_percentile=84.0, low_percentile=62.0):
    valid = ~ignore_mask
    vals = support[valid]
    vals = vals[np.isfinite(vals)]

    if vals.size == 0:
        return np.zeros_like(support, dtype=bool), 1.0, 1.0

    high = float(np.percentile(vals, high_percentile))
    low = float(np.percentile(vals, low_percentile))
    low = min(low, high * 0.80)

    strong = support >= high
    weak = support >= low
    strong[ignore_mask] = False
    weak[ignore_mask] = False

    weak_cc, num = ndi.label(weak)
    if num == 0:
        return strong, high, low

    ids = np.unique(weak_cc[strong])
    ids = ids[ids > 0]
    candidate = np.isin(weak_cc, ids)
    candidate[ignore_mask] = False

    return candidate, high, low


def find_skeleton_endpoints(skel: np.ndarray):
    skel_u8 = skel.astype(np.uint8)
    kernel = np.array(
        [[1, 1, 1],
         [1, 10, 1],
         [1, 1, 1]],
        dtype=np.uint8
    )
    conv = convolve2d(skel_u8, kernel, mode="same", boundary="fill", fillvalue=0)
    return np.argwhere(conv == 11)


def bridge_short_gaps(skel, support, max_gap=12, min_line_support=0.22, passes=2):
    """
    把相距较近、且中间有边界证据的骨架端点连起来。
    只连短缝，避免乱连。
    """
    skel = skel.copy().astype(bool)

    for _ in range(max(0, int(passes))):
        endpoints = find_skeleton_endpoints(skel)
        if len(endpoints) < 2:
            break

        tree = cKDTree(endpoints)
        used = np.zeros(len(endpoints), dtype=bool)
        changed = False

        # 标记端点属于哪个连通分量，避免优先连接同一条边界的两个远端
        comp = label(skel, connectivity=2)

        for i, p1 in enumerate(endpoints):
            if used[i]:
                continue

            idxs = tree.query_ball_point(p1, r=float(max_gap))
            best_j = -1
            best_score = -1e9

            for j in idxs:
                if j <= i or used[j]:
                    continue

                p2 = endpoints[j]
                dist = float(np.linalg.norm(p1 - p2))
                if dist < 2 or dist > max_gap:
                    continue

                # 同一组件的端点通常不需要再连
                c1 = comp[p1[0], p1[1]]
                c2 = comp[p2[0], p2[1]]
                if c1 > 0 and c1 == c2:
                    continue

                rr, cc = line(int(p1[0]), int(p1[1]), int(p2[0]), int(p2[1]))
                vals = support[rr, cc]
                mean_support = float(vals.mean())
                good_ratio = float((vals >= min_line_support).mean())

                if mean_support < min_line_support and good_ratio < 0.45:
                    continue

                # 分数：支持度越高越好，距离越短越好
                score = mean_support + 0.25 * good_ratio - 0.015 * dist

                if score > best_score:
                    best_score = score
                    best_j = j

            if best_j >= 0:
                p2 = endpoints[best_j]
                rr, cc = line(int(p1[0]), int(p1[1]), int(p2[0]), int(p2[1]))
                skel[rr, cc] = True
                used[i] = True
                used[best_j] = True
                changed = True

        if not changed:
            break

        skel = skeletonize(skel)

    return skel


def keep_long_connected_skeleton(skel, min_length=80, min_bbox_diag=35):
    """
    只保留连起来的长边界。
    area 约等于骨架长度。
    """
    cc = label(skel, connectivity=2)
    keep = np.zeros_like(skel, dtype=bool)

    for r in regionprops(cc):
        length = int(r.area)
        minr, minc, maxr, maxc = r.bbox
        bbox_diag = float(np.hypot(maxr - minr, maxc - minc))

        if length >= min_length or bbox_diag >= min_bbox_diag:
            keep[cc == r.label] = True

    return keep


def make_long_boundary_binary(
    gray,
    high_percentile=84.0,
    low_percentile=62.0,
    min_length=80,
    min_bbox_diag=35,
    max_gap=12,
    thickness=2,
    close_radius=1,
    blackhat_kernel=21,
    border_px=5,
    mask_scale_bar=True,
    scale_x0=0.68,
    scale_y0=0.76,
):
    ignore = build_ignore_mask(
        gray.shape,
        border_px=border_px,
        mask_scale_bar=mask_scale_bar,
        scale_x0=scale_x0,
        scale_y0=scale_y0,
    )

    support, eq = estimate_boundary_support(
        gray,
        ignore_mask=ignore,
        blackhat_kernel=blackhat_kernel,
    )

    candidate, high, low = hysteresis_threshold(
        support,
        ignore,
        high_percentile=high_percentile,
        low_percentile=low_percentile,
    )

    if close_radius > 0:
        candidate = binary_closing(candidate, footprint=disk(int(close_radius)))

    candidate = remove_small_objects(candidate, min_size=max(8, int(min_length // 4)))
    candidate[ignore] = False

    skel = skeletonize(candidate)

    # 用 support 的低阈值作为断缝连接依据
    min_line_support = max(0.12, float(low) * 0.75)
    skel = bridge_short_gaps(
        skel,
        support=support,
        max_gap=max_gap,
        min_line_support=min_line_support,
        passes=2,
    )

    long_skel = keep_long_connected_skeleton(
        skel,
        min_length=min_length,
        min_bbox_diag=min_bbox_diag,
    )

    boundary = long_skel.copy()
    if thickness > 0:
        boundary = binary_dilation(boundary, footprint=disk(int(thickness)))

    boundary[ignore] = False

    # 输出：白底黑晶界，符合你当前 binary input 分支
    binary = np.full(gray.shape, 255, dtype=np.uint8)
    binary[boundary] = 0

    debug = {
        "equalized": eq,
        "support": (np.clip(support, 0, 1) * 255).astype(np.uint8),
        "candidate": candidate.astype(np.uint8) * 255,
        "skeleton_all": skel.astype(np.uint8) * 255,
        "skeleton_long": long_skel.astype(np.uint8) * 255,
        "boundary_mask": boundary.astype(np.uint8) * 255,
        "ignore_mask": ignore.astype(np.uint8) * 255,
        "high_threshold": high,
        "low_threshold": low,
    }

    return binary, debug


def process_one(input_path: Path, output_path: Path, args):
    gray = imread_unicode(input_path, cv2.IMREAD_GRAYSCALE)

    binary, debug = make_long_boundary_binary(
        gray,
        high_percentile=args.high_percentile,
        low_percentile=args.low_percentile,
        min_length=args.min_length,
        min_bbox_diag=args.min_bbox_diag,
        max_gap=args.max_gap,
        thickness=args.thickness,
        close_radius=args.close_radius,
        blackhat_kernel=args.blackhat_kernel,
        border_px=args.border_px,
        mask_scale_bar=not args.no_scale_mask,
        scale_x0=args.scale_x0,
        scale_y0=args.scale_y0,
    )

    imwrite_unicode(output_path, binary)

    if args.debug:
        debug_dir = output_path.parent / (output_path.stem + "_debug")
        debug_dir.mkdir(parents=True, exist_ok=True)
        for name, img in debug.items():
            if isinstance(img, np.ndarray):
                imwrite_unicode(debug_dir / f"{name}.png", img)

        txt = (
            f"input={input_path}\n"
            f"output={output_path}\n"
            f"high_threshold={debug['high_threshold']:.6f}\n"
            f"low_threshold={debug['low_threshold']:.6f}\n"
            f"high_percentile={args.high_percentile}\n"
            f"low_percentile={args.low_percentile}\n"
            f"min_length={args.min_length}\n"
            f"max_gap={args.max_gap}\n"
            f"thickness={args.thickness}\n"
        )
        (debug_dir / "params.txt").write_text(txt, encoding="utf-8")

    print(f"[OK] {input_path.name} -> {output_path}")


def collect_inputs(path: Path):
    if path.is_file():
        return [path]
    files = []
    for p in sorted(path.iterdir()):
        if p.suffix.lower() in IMAGE_EXTS:
            files.append(p)
    return files



# ============================================================
# PyCharm 直接点击运行配置区
# ============================================================
# 这里改成你的输入文件夹或单张图片路径
INPUT_PATH = Path(r"C:\Users\Yamiv\Desktop\grain_web\damask\image\256")

# 输出文件夹；建议不要和原图混在一起
OUTPUT_PATH = INPUT_PATH / "binary_for_infer"

# 是否保存 debug 图
DEBUG = True

# ----------------------------
# 检测参数：先用默认值
# ----------------------------
HIGH_PERCENTILE = 88.0
LOW_PERCENTILE = 62.0

# 只保留“长边界”；太多碎边就调大，比如 120/150
MIN_LENGTH = 120
MIN_BBOX_DIAG = 35

# 断缝连接距离；边界断得厉害就调大，比如 16/20；乱连就调小，比如 8
MAX_GAP = 12

# 输出黑色边界线宽度；给后续二值图推理建议 2 或 3
THICKNESS = 2

# 闭合半径；断裂多可调到 2，太粗/粘连就保持 1
CLOSE_RADIUS = 1

# 暗线增强核大小；晶界较宽可调 31，细晶界保持 21
BLACKHAT_KERNEL = 21

# 屏蔽边框和右下角比例尺区域
BORDER_PX = 5
MASK_SCALE_BAR = True
SCALE_X0 = 0.68
SCALE_Y0 = 0.76


def process_one_with_config(input_path: Path, output_path: Path):
    gray = imread_unicode(input_path, cv2.IMREAD_GRAYSCALE)

    binary, debug = make_long_boundary_binary(
        gray,
        high_percentile=HIGH_PERCENTILE,
        low_percentile=LOW_PERCENTILE,
        min_length=MIN_LENGTH,
        min_bbox_diag=MIN_BBOX_DIAG,
        max_gap=MAX_GAP,
        thickness=THICKNESS,
        close_radius=CLOSE_RADIUS,
        blackhat_kernel=BLACKHAT_KERNEL,
        border_px=BORDER_PX,
        mask_scale_bar=MASK_SCALE_BAR,
        scale_x0=SCALE_X0,
        scale_y0=SCALE_Y0,
    )

    imwrite_unicode(output_path, binary)

    if DEBUG:
        debug_dir = output_path.parent / (output_path.stem + "_debug")
        debug_dir.mkdir(parents=True, exist_ok=True)

        for name, img in debug.items():
            if isinstance(img, np.ndarray):
                imwrite_unicode(debug_dir / f"{name}.png", img)

        txt = (
            f"input={input_path}\n"
            f"output={output_path}\n"
            f"high_threshold={debug['high_threshold']:.6f}\n"
            f"low_threshold={debug['low_threshold']:.6f}\n"
            f"HIGH_PERCENTILE={HIGH_PERCENTILE}\n"
            f"LOW_PERCENTILE={LOW_PERCENTILE}\n"
            f"MIN_LENGTH={MIN_LENGTH}\n"
            f"MAX_GAP={MAX_GAP}\n"
            f"THICKNESS={THICKNESS}\n"
        )
        (debug_dir / "params.txt").write_text(txt, encoding="utf-8")

    print(f"[OK] {input_path.name} -> {output_path}")


def main():
    input_path = Path(INPUT_PATH)
    output_path = Path(OUTPUT_PATH)

    print("=" * 80)
    print("Long boundary binary generator")
    print(f"INPUT_PATH  = {input_path}")
    print(f"OUTPUT_PATH = {output_path}")
    print("=" * 80)

    if not input_path.exists():
        raise RuntimeError(f"输入路径不存在: {input_path}")

    if input_path.is_file():
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if output_path.suffix.lower() == "":
            output_file = output_path / f"{input_path.stem}_boundary_binary.png"
        else:
            output_file = output_path

        process_one_with_config(input_path, output_file)
        return

    output_path.mkdir(parents=True, exist_ok=True)

    image_files = []
    for p in sorted(input_path.iterdir()):
        if not p.is_file():
            continue

        if p.suffix.lower() not in IMAGE_EXTS:
            continue

        # 避免重复处理已经生成的二值图
        if p.stem.endswith("_boundary_binary"):
            continue

        image_files.append(p)

    if not image_files:
        print(f"[WARN] 没有找到图片: {input_path}")
        return

    print(f"Found {len(image_files)} image(s).")

    for img_path in image_files:
        out_file = output_path / f"{img_path.stem}_boundary_binary.png"
        try:
            process_one_with_config(img_path, out_file)
        except Exception as e:
            print(f"[ERROR] {img_path.name}: {e}")

    print("=" * 80)
    print("完成。输出目录：")
    print(output_path)
    print("=" * 80)


if __name__ == "__main__":
    main()
