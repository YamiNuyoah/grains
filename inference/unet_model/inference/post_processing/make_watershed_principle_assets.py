# -*- coding: utf-8 -*-
"""
make_watershed_principle_assets.py

用途：
    为毕业论文“图2-5 Watershed 分割原理示意图”生成配图素材。

特点：
    1. 不依赖 PyTorch / U-Net / DAMASK；
    2. 可直接在 PyCharm 中右键运行；
    3. 手动输入图像路径和输出文件夹路径；
    4. 支持普通灰度金相图，也支持黑白晶界图；
    5. 输出中间过程图：晶界掩膜、内部区域、距离变换、marker、地形图、watershed 标签图等。

依赖：
    pip install opencv-python numpy scipy scikit-image matplotlib
"""

from pathlib import Path
import json

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.measure import label, regionprops
from skimage.morphology import (
    binary_closing,
    binary_dilation,
    disk,
    h_maxima,
    remove_small_holes,
    remove_small_objects,
    skeletonize,
)
from skimage.segmentation import watershed, relabel_sequential, find_boundaries

import matplotlib.pyplot as plt


# -----------------------------
# 基础工具
# -----------------------------
def setup_chinese_font():
    """尽量启用 Windows 中文字体，避免 matplotlib 中文乱码。"""
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei", "SimHei", "SimSun", "Noto Sans CJK SC", "Arial Unicode MS", "DejaVu Sans"
    ]
    plt.rcParams["axes.unicode_minus"] = False


def imread_gray(path: str) -> np.ndarray:
    """支持中文路径的灰度读取。"""
    path = str(path).strip().strip('"').strip("'")
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"无法读取图像：{path}")
    return img


def imwrite(path: Path, img: np.ndarray):
    """支持中文路径的保存。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower()
    if ext == "":
        ext = ".png"
        path = path.with_suffix(ext)
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise RuntimeError(f"无法编码图像：{path}")
    buf.tofile(str(path))


def normalize01(x: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    x = x.astype(np.float32)
    vals = x[mask] if mask is not None and np.any(mask) else x.ravel()
    if vals.size == 0:
        return np.zeros_like(x, dtype=np.float32)
    lo, hi = np.percentile(vals, [1, 99])
    if hi <= lo:
        hi = lo + 1.0
    x = np.clip(x, lo, hi)
    return (x - lo) / (hi - lo + 1e-6)


def to_u8(x: np.ndarray) -> np.ndarray:
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)


def save_colormap(path: Path, x: np.ndarray, cmap=cv2.COLORMAP_VIRIDIS, mask=None):
    xn = normalize01(x, mask=mask)
    color = cv2.applyColorMap(to_u8(xn), cmap)
    if mask is not None:
        color[~mask.astype(bool)] = (245, 245, 245)
    imwrite(path, color)


def labels_to_color(labels: np.ndarray) -> np.ndarray:
    labels = labels.astype(np.int32)
    h, w = labels.shape
    maxlab = int(labels.max())
    rng = np.random.default_rng(42)
    colors = rng.integers(40, 240, size=(maxlab + 1, 3), dtype=np.uint8)
    colors[0] = np.array([245, 245, 245], dtype=np.uint8)
    rgb = colors[labels.ravel()].reshape(h, w, 3)
    return rgb


def is_binary_like(gray: np.ndarray) -> bool:
    vals = np.unique(gray)
    if len(vals) <= 8:
        return True
    near_bw = ((gray <= 25) | (gray >= 230)).mean()
    mid_ratio = ((gray > 45) & (gray < 210)).mean()
    dark_ratio = (gray < 127).mean()
    bright_ratio = (gray >= 127).mean()
    has_two_phases = (0.01 < dark_ratio < 0.50) and (bright_ratio > 0.45)
    return bool(has_two_phases and (near_bw > 0.90 or mid_ratio < 0.10))


# -----------------------------
# 晶界证据与 watershed
# -----------------------------
def boundary_from_gray_image(gray: np.ndarray):
    """
    从普通金相灰度图构造一个用于原理示意的晶界证据图和晶界掩膜。
    这不是完整 U-Net 推理，只用于生成 Watershed 原理图素材。
    """
    gray = gray.astype(np.uint8)

    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    eq = clahe.apply(gray)
    blur = cv2.GaussianBlur(eq, (0, 0), sigmaX=0.8)

    # Sobel 梯度：增强灰度突变位置
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    grad = normalize01(np.sqrt(gx * gx + gy * gy))

    # 黑帽：增强暗线状晶界
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    blackhat = cv2.morphologyEx(eq, cv2.MORPH_BLACKHAT, kernel).astype(np.float32)
    blackhat = normalize01(blackhat)

    support = normalize01(np.maximum(grad, 0.85 * blackhat))

    # 自动阈值 + 形态学，使原理图更直观
    u8 = to_u8(support)
    _, bw = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    boundary = bw > 0

    boundary = binary_closing(boundary, footprint=disk(1))
    boundary = binary_dilation(boundary, footprint=disk(1))
    boundary = remove_small_objects(boundary, min_size=12)

    return support.astype(np.float32), boundary.astype(bool), eq


def boundary_from_binary_image(gray: np.ndarray):
    """从黑白晶界图构造中心线晶界和晶界证据。"""
    boundary = gray < 127
    if boundary.mean() > 0.5:  # 兼容白线黑底
        boundary = ~boundary

    boundary = binary_closing(boundary, footprint=disk(1))
    boundary = remove_small_objects(boundary.astype(bool), min_size=8)
    centerline = skeletonize(boundary)
    boundary_for_seg = binary_dilation(centerline, footprint=disk(1))
    support = ndi.gaussian_filter(centerline.astype(np.float32), sigma=0.8)
    support = normalize01(support)
    return support.astype(np.float32), boundary_for_seg.astype(bool), gray


def make_markers(distance_smooth: np.ndarray, internal: np.ndarray):
    vals = distance_smooth[internal]
    if vals.size < 20:
        return np.zeros_like(distance_smooth, dtype=np.int32)

    median_radius = float(np.percentile(vals, 75))
    h_value = max(0.8, median_radius * 0.20)
    min_distance = int(np.clip(median_radius * 0.75, 5, 18))

    peak_mask = h_maxima(distance_smooth, h=h_value) & internal
    peak_cc = label(peak_mask)

    markers = np.zeros_like(distance_smooth, dtype=np.int32)
    next_id = 1
    for r in regionprops(peak_cc):
        coords = r.coords
        if coords.size == 0:
            continue
        v = distance_smooth[coords[:, 0], coords[:, 1]]
        rr, cc = coords[np.argmax(v)]
        markers[rr, cc] = next_id
        next_id += 1

    if markers.max() <= 1:
        coords = peak_local_max(
            distance_smooth,
            min_distance=min_distance,
            labels=internal,
            threshold_abs=np.percentile(vals, 50),
        )
        markers = np.zeros_like(distance_smooth, dtype=np.int32)
        for i, (rr, cc) in enumerate(coords, start=1):
            markers[rr, cc] = i

    markers = ndi.label(markers > 0)[0]
    return markers.astype(np.int32)


def overlay_markers(gray: np.ndarray, markers: np.ndarray) -> np.ndarray:
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    coords = np.argwhere(markers > 0)
    for rr, cc in coords:
        cv2.circle(vis, (int(cc), int(rr)), 4, (0, 0, 255), thickness=-1)
        cv2.circle(vis, (int(cc), int(rr)), 6, (255, 255, 255), thickness=1)
    return vis


def overlay_boundaries(gray: np.ndarray, labels: np.ndarray) -> np.ndarray:
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    b = find_boundaries(labels, mode="outer")
    vis[b] = (0, 0, 255)
    return vis


def run_watershed_principle(image_path: str, out_dir: str):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gray = imread_gray(image_path)

    if is_binary_like(gray):
        mode = "binary_boundary"
        support, boundary_mask, enhanced = boundary_from_binary_image(gray)
    else:
        mode = "gray_metallography"
        support, boundary_mask, enhanced = boundary_from_gray_image(gray)

    # 图像边缘设为晶界，避免边界区域绕通
    boundary_mask = boundary_mask.copy()
    boundary_mask[0, :] = True
    boundary_mask[-1, :] = True
    boundary_mask[:, 0] = True
    boundary_mask[:, -1] = True

    internal = ~boundary_mask
    min_area = max(20, int(0.0008 * gray.shape[0] * gray.shape[1]))
    internal = remove_small_holes(internal, area_threshold=max(16, min_area // 2))
    internal = remove_small_objects(internal, min_size=min_area)

    distance = ndi.distance_transform_edt(internal)
    sigma = 1.0
    distance_smooth = ndi.gaussian_filter(distance, sigma=sigma)

    markers = make_markers(distance_smooth, internal)

    if markers.max() <= 1:
        labels = label(internal)
    else:
        dist_norm = normalize01(distance_smooth, internal)
        support_norm = normalize01(support, internal)
        terrain = -0.65 * dist_norm + 0.35 * support_norm
        labels = watershed(terrain, markers=markers, mask=internal, watershed_line=False)

    labels = remove_small_objects(labels, min_size=min_area)
    labels, _, _ = relabel_sequential(labels)

    terrain_vis = normalize01((-0.65 * normalize01(distance_smooth, internal) + 0.35 * normalize01(support, internal)), internal)
    marker_vis = overlay_markers(enhanced, markers)
    labels_rgb = labels_to_color(labels)
    overlay_vis = overlay_boundaries(enhanced, labels)

    # 保存单独素材
    imwrite(out_dir / "00_input_gray.png", gray)
    imwrite(out_dir / "01_enhanced_gray.png", enhanced)
    imwrite(out_dir / "02_boundary_mask.png", boundary_mask.astype(np.uint8) * 255)
    imwrite(out_dir / "03_internal_mask.png", internal.astype(np.uint8) * 255)
    save_colormap(out_dir / "04_distance_transform.png", distance_smooth, cv2.COLORMAP_TURBO, mask=internal)
    imwrite(out_dir / "05_markers_overlay.png", marker_vis)
    save_colormap(out_dir / "06_watershed_terrain.png", terrain_vis, cv2.COLORMAP_VIRIDIS, mask=internal)
    imwrite(out_dir / "07_watershed_labels.png", cv2.cvtColor(labels_rgb, cv2.COLOR_RGB2BGR))
    imwrite(out_dir / "08_watershed_boundary_overlay.png", overlay_vis)

    # 保存元信息
    info = {
        "input_path": str(image_path),
        "mode": mode,
        "image_shape": list(gray.shape),
        "min_area": int(min_area),
        "marker_count": int(markers.max()),
        "label_count": int(labels.max()),
    }
    (out_dir / "watershed_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

    # 组合论文图
    setup_chinese_font()
    items = [
        ("(a) 输入图像", gray, "gray"),
        ("(b) 晶界掩膜", boundary_mask.astype(np.uint8) * 255, "gray"),
        ("(c) 晶粒内部区域", internal.astype(np.uint8) * 255, "gray"),
        ("(d) 距离变换图", distance_smooth, "turbo"),
        ("(e) Marker 种子点", cv2.cvtColor(marker_vis, cv2.COLOR_BGR2RGB), None),
        ("(f) Watershed 地形图", terrain_vis, "viridis"),
        ("(g) 分割标签图", labels_rgb, None),
        ("(h) 分割边界叠加图", cv2.cvtColor(overlay_vis, cv2.COLOR_BGR2RGB), None),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(13, 6.4), dpi=220)
    for ax, (title, img, cmap) in zip(axes.ravel(), items):
        if cmap is None:
            ax.imshow(img)
        else:
            ax.imshow(img, cmap=cmap)
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    fig.suptitle("图2-5 Watershed 分割原理示意图", fontsize=17, y=0.98)
    fig.tight_layout(rect=[0, 0.02, 1, 0.93])
    fig.savefig(out_dir / "figure_2_5_watershed_principle.png", bbox_inches="tight")
    plt.close(fig)

    print("\n[DONE] Watershed 原理图素材已生成：")
    print(out_dir)
    print("主要论文图：", out_dir / "figure_2_5_watershed_principle.png")
    print("marker 数量：", markers.max(), "，分割区域数量：", labels.max())


if __name__ == "__main__":
    print("=== 生成图2-5 Watershed 分割原理示意图素材 ===")
    print("输入图像可以是：普通金相图 / 二值晶界图 / 晶界概率图近似图")
    image_path = input("请输入输入图像路径：").strip().strip('"').strip("'")
    out_dir = input("请输入输出文件夹路径：").strip().strip('"').strip("'")

    if not image_path:
        raise SystemExit("未输入图像路径。")
    if not out_dir:
        raise SystemExit("未输入输出文件夹路径。")

    run_watershed_principle(image_path, out_dir)
