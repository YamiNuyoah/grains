from inference.unet_model.denoise import preprocess_and_denoise
import os
from pathlib import Path
import glob
import shutil
import json
import re

from types import SimpleNamespace
from RVE.prepare_estore_package_from_labels import build_standard_sample

import cv2
import numpy as np
import torch
import pytesseract
from scipy import ndimage as ndi
from scipy.signal import convolve2d
from scipy.spatial import cKDTree
from skimage.draw import line
from skimage.feature import peak_local_max
from skimage.measure import label, regionprops
from skimage.morphology import (
    remove_small_objects,
    remove_small_holes,
    skeletonize,
    binary_dilation,
    binary_closing,
    disk,
    h_maxima,
)
from skimage.segmentation import watershed, relabel_sequential, find_boundaries

try:
    from skimage.filters import threshold_otsu
    HAS_OTSU = True
except Exception:
    HAS_OTSU = False


# 参数配置
BOUNDARY_COLOR = (255, 255, 255)
BOUNDARY_THICKNESS = 0
UNCERTAIN_LABEL = -1
import shutil

if os.name == "nt":
    # Windows 本机运行时使用你的 Tesseract 路径
    pytesseract.pytesseract.tesseract_cmd = r"D:\Tesseract\tesseract.exe"
else:
    # Docker / Linux 容器中自动查找 tesseract
    tesseract_path = shutil.which("tesseract")
    if tesseract_path:
        pytesseract.pytesseract.tesseract_cmd = tesseract_path
    else:
        # 容器里没装 tesseract 时，不再使用 Windows 路径
        pytesseract.pytesseract.tesseract_cmd = ""


@torch.no_grad()
def load_patch_as_tensor(patch: np.ndarray, device, mean=0.5, std=0.5):
    patch = patch.astype(np.float32)
    if patch.max() > 1.0:
        patch = patch / 255.0
    patch = (patch - mean) / (std + 1e-8)
    patch = torch.from_numpy(patch).unsqueeze(0).unsqueeze(0)
    return patch.to(device)


def infer_full_image(image_np, model, device, patch_size=256, stride=128):
    """
    使用 infer_better 的整图滑窗推理：
    - 小图自动 reflect pad
    - 融合 logits 而不是概率
    - 最后统一 sigmoid
    """
    H, W = image_np.shape[:2]

    pad_h = max(0, patch_size - H)
    pad_w = max(0, patch_size - W)
    if pad_h > 0 or pad_w > 0:
        image_np = np.pad(image_np, ((0, pad_h), (0, pad_w)), mode="reflect")

    H2, W2 = image_np.shape[:2]
    logits_map = np.zeros((H2, W2), dtype=np.float32)
    weight_map = np.zeros((H2, W2), dtype=np.float32)

    win = np.hanning(patch_size)
    window2d = np.outer(win, win).astype(np.float32)
    window2d = np.maximum(window2d, 1e-3)

    ys = list(range(0, max(H2 - patch_size + 1, 1), stride))
    xs = list(range(0, max(W2 - patch_size + 1, 1), stride))
    if not ys or ys[-1] != H2 - patch_size:
        ys.append(H2 - patch_size)
    if not xs or xs[-1] != W2 - patch_size:
        xs.append(W2 - patch_size)

    model.eval()
    with torch.no_grad():
        for y in ys:
            for x in xs:
                patch = image_np[y:y + patch_size, x:x + patch_size]
                tensor = load_patch_as_tensor(patch, device)
                pred = model(tensor)
                if isinstance(pred, (list, tuple)):
                    pred = pred[0]
                logits = pred[0, 0].detach().cpu().numpy()
                logits_map[y:y + patch_size, x:x + patch_size] += logits * window2d
                weight_map[y:y + patch_size, x:x + patch_size] += window2d

    logits_map /= np.maximum(weight_map, 1e-6)
    logits_map = logits_map[:H, :W]
    logits_map = np.clip(logits_map, -50, 50)
    prob_map = 1.0 / (1.0 + np.exp(-logits_map))
    return np.clip(prob_map, 0.0, 1.0)


def get_boundary_threshold(prob_map, default_thr=0.45):
    if HAS_OTSU:
        try:
            thr = float(threshold_otsu(prob_map))
        except Exception:
            thr = default_thr
    else:
        thr = default_thr
    return float(np.clip(thr, 0.30, 0.60))


def enhance_grain_image(img: np.ndarray) -> np.ndarray:
    img_u8 = img.astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=1.2, tileGridSize=(8, 8))
    img_clahe = clahe.apply(img_u8)
    blur = cv2.GaussianBlur(img_clahe, (0, 0), sigmaX=1.0)
    sharp = cv2.addWeighted(img_clahe, 1.1, blur, -0.1, 0)
    return np.clip(sharp, 0, 255).astype(np.uint8)


def find_skeleton_endpoints(skel: np.ndarray) -> np.ndarray:
    skel_u8 = skel.astype(np.uint8)
    kernel = np.array([[1, 1, 1], [1, 10, 1], [1, 1, 1]], dtype=np.uint8)
    conv = convolve2d(skel_u8, kernel, mode="same", boundary="fill", fillvalue=0)
    return np.argwhere(conv == 11)


def hysteresis_boundary(prob_map: np.ndarray, high_thr: float, low_thr: float) -> np.ndarray:
    strong = prob_map >= high_thr
    weak = prob_map >= low_thr
    weak_labels, num = ndi.label(weak)
    if num == 0:
        return strong
    strong_ids = np.unique(weak_labels[strong])
    strong_ids = strong_ids[strong_ids > 0]
    return np.isin(weak_labels, strong_ids)


def connect_boundary_endpoints(boundary_mask: np.ndarray,
                               prob_map: np.ndarray,
                               max_dist: int = 10,
                               min_support_prob: float = 0.18):
    skel = skeletonize(boundary_mask)
    endpoints = find_skeleton_endpoints(skel)
    if len(endpoints) < 2:
        return boundary_mask

    tree = cKDTree(endpoints)
    used = np.zeros(len(endpoints), dtype=bool)

    for i, p1 in enumerate(endpoints):
        if used[i]:
            continue

        idxs = tree.query_ball_point(p1, r=max_dist)
        best_j = -1
        best_score = -1e9

        for j in idxs:
            if j <= i or used[j]:
                continue
            p2 = endpoints[j]
            dist = np.linalg.norm(p1 - p2)
            if dist < 2 or dist > max_dist:
                continue

            rr, cc = line(int(p1[0]), int(p1[1]), int(p2[0]), int(p2[1]))
            if boundary_mask[rr, cc].mean() > 0.7:
                continue

            support = float(prob_map[rr, cc].mean())
            if support < min_support_prob:
                continue

            score = support - 0.08 * dist
            if score > best_score:
                best_score = score
                best_j = j

        if best_j >= 0:
            p2 = endpoints[best_j]
            rr, cc = line(int(p1[0]), int(p1[1]), int(p2[0]), int(p2[1]))
            boundary_mask[rr, cc] = True
            used[i] = True
            used[best_j] = True

    return boundary_mask

def normalize01(x, mask=None):
    x = x.astype(np.float32)
    if mask is not None and np.any(mask):
        vals = x[mask]
    else:
        vals = x.ravel()

    lo, hi = np.percentile(vals, [1, 99])
    x = np.clip(x, lo, hi)
    return (x - lo) / (hi - lo + 1e-6)

def compute_boundary_support_from_image(img_np, prob_map, debug_dir=None):
    """
    生成边界支持图 support_map。

    prob_map 是模型预测的晶界概率。
    img_edge 是从原始灰度图中提取的弱边界证据。
    support_map = 模型晶界概率 + 原图边缘证据。

    用途：
    1. 判断某条 watershed 分割线是否有真实边界依据；
    2. 对过大的晶粒区域做二次分裂。
    """
    img_u8 = img_np.astype(np.uint8)

    # 轻微增强，让低对比晶界更明显
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    img_eq = clahe.apply(img_u8)

    img_blur = cv2.GaussianBlur(img_eq, (0, 0), sigmaX=0.8)

    # 梯度边缘
    gx = cv2.Sobel(img_blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img_blur, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    grad = normalize01(grad)

    # 黑帽：专门增强暗线状晶界
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    blackhat = cv2.morphologyEx(img_eq, cv2.MORPH_BLACKHAT, kernel).astype(np.float32)
    blackhat = normalize01(blackhat)

    img_edge = np.maximum(grad, blackhat)

    prob_smooth = ndi.gaussian_filter(prob_map.astype(np.float32), sigma=1.0)

    # 模型预测优先，原图弱边界作为补充
    support_map = np.maximum(prob_smooth, 0.65 * img_edge)
    support_map = normalize01(support_map)

    if debug_dir is not None:
        debug_dir = Path(debug_dir)
        debug_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(
            str(debug_dir / "debug_image_edge_support.png"),
            (img_edge * 255).astype(np.uint8)
        )
        cv2.imwrite(
            str(debug_dir / "debug_boundary_support_map.png"),
            (support_map * 255).astype(np.uint8)
        )

    return support_map

def segment_grains_from_boundary(prob_map, thr=None, min_grain_area=50, debug_dir=None):
    if thr is None:
        thr = get_boundary_threshold(prob_map, default_thr=0.45)

    prob_smooth = ndi.gaussian_filter(prob_map, sigma=1.0)

    high_thr = thr
    low_thr = max(0.12, thr * 0.45)

    boundary_mask = hysteresis_boundary(
        prob_map=prob_smooth,
        high_thr=high_thr,
        low_thr=low_thr
    )

    # 只做温和闭合，不再画直线补缝
    boundary_mask = binary_closing(boundary_mask, footprint=disk(1))

    # 关键：轻微加粗晶界，帮助断开的晶界闭合
    boundary_mask = binary_dilation(boundary_mask, footprint=disk(1))

    internal = ~boundary_mask
    internal = remove_small_objects(internal, min_size=max(8, min_grain_area // 3))
    internal = remove_small_holes(internal, area_threshold=max(8, min_grain_area // 3))

    distance = ndi.distance_transform_edt(internal)
    dist_vals = distance[distance > 0]

    if len(dist_vals) < 20:
        labels = label(internal)
        labels = remove_small_objects(labels, min_size=min_grain_area)
        labels, _, _ = relabel_sequential(labels)
        return labels, internal.astype(np.uint8), distance, thr, boundary_mask

    # 生成更少、更稳定的 marker
    median_radius = float(np.percentile(dist_vals, 75))
    sigma = float(np.clip(median_radius * 0.15, 0.8, 2.0))
    distance_smooth = ndi.gaussian_filter(distance, sigma=sigma)

    min_distance = int(np.clip(median_radius * 0.75, 5, 18))

    # 用 h-maxima 抑制浅峰，减少假 marker
    h_value = max(0.8, median_radius * 0.20)

    peak_mask = h_maxima(distance_smooth, h=h_value) & internal
    peak_cc = label(peak_mask)

    markers = np.zeros_like(distance, dtype=np.int32)
    next_id = 1

    for r in regionprops(peak_cc):
        coords = r.coords
        if len(coords) == 0:
            continue

        # 每个峰区域只取距离最大的那个点作为 marker
        vals = distance_smooth[coords[:, 0], coords[:, 1]]
        best = coords[np.argmax(vals)]

        markers[best[0], best[1]] = next_id
        next_id += 1

    # 如果 h-maxima 太严格，没有 marker，则退回 peak_local_max
    if markers.max() <= 1:
        coords_peak = peak_local_max(
            distance_smooth,
            min_distance=min_distance,
            labels=internal,
            threshold_abs=np.percentile(distance_smooth[internal], 50)
        )

        markers = np.zeros_like(distance, dtype=np.int32)
        for i, (r0, c0) in enumerate(coords_peak, start=1):
            markers[r0, c0] = i

    markers = ndi.label(markers > 0)[0]

    print(f"[Markers] count = {markers.max()}, h = {h_value:.2f}, min_distance = {min_distance}")

    if markers.max() <= 1:
        labels = label(internal)
    else:
        distance_norm = normalize01(distance_smooth, internal)
        prob_norm = normalize01(prob_smooth, internal)

        # 距离项让每个晶粒从中心长出，概率项让边界更倾向停在模型预测晶界上
        terrain = -0.65 * distance_norm + 0.35 * prob_norm

        labels = watershed(
            terrain,
            markers=markers,
            mask=internal,
            watershed_line=False
        )

    labels = remove_small_objects(labels, min_size=min_grain_area)
    labels, _, _ = relabel_sequential(labels)

    if debug_dir is not None:
        debug_dir = Path(debug_dir)
        debug_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(debug_dir / "debug_prob.png"), (np.clip(prob_map, 0, 1) * 255).astype(np.uint8))
        cv2.imwrite(str(debug_dir / "debug_prob_smooth.png"), (np.clip(prob_smooth, 0, 1) * 255).astype(np.uint8))
        cv2.imwrite(str(debug_dir / "debug_boundary_mask.png"), boundary_mask.astype(np.uint8) * 255)
        cv2.imwrite(str(debug_dir / "debug_internal.png"), internal.astype(np.uint8) * 255)

        marker_vis = np.zeros_like(prob_map, dtype=np.uint8)
        marker_vis[markers > 0] = 255
        cv2.imwrite(str(debug_dir / "debug_markers.png"), marker_vis)

    return labels, internal.astype(np.uint8), distance_smooth, thr, boundary_mask

def is_binary_like_image(img_np: np.ndarray) -> bool:
    """
    判断输入是否更像“黑色晶界 + 白色晶粒内部”的二值/准二值图。

    原来的判断使用 <=10 或 >=245，且要求比例 >0.98。
    这对 PNG 纯二值图没问题，但 JPG 压缩后的黑白边界图会出现 10~245 的过渡灰度，
    容易被误判成普通金相图，然后进入 U-Net 分支，粗黑线两侧会被识别成两条边界。
    """
    img = img_np.astype(np.uint8)

    vals = np.unique(img)
    if len(vals) <= 8:
        return True

    # JPG 压缩后二值图常见：绝大多数像素仍然接近黑/白，但不是严格 0/255。
    near_bw = ((img <= 25) | (img >= 230)).mean()
    mid_ratio = ((img > 45) & (img < 210)).mean()

    dark_ratio = (img < 127).mean()
    bright_ratio = (img >= 127).mean()

    # 必须同时有一定比例黑线和白色内部，避免把普通暗图/亮图误判为二值边界图。
    has_two_phases = (0.015 < dark_ratio < 0.45) and (bright_ratio > 0.50)

    # 近黑白比例高，且中间灰度很少，就认为是准二值图。
    return bool(has_two_phases and (near_bw > 0.92 or mid_ratio < 0.08))


def connect_boundary_endpoints_to_frame(boundary_mask: np.ndarray, max_dist_to_frame: int = 12):
    """
    将靠近图像边缘的晶界端点连接到最近的图像边框。

    作用：
    - 解决边界线没有真正接触图像边缘时，
      白色内部区域绕过端点连通，导致多个边缘晶粒被合并的问题。
    """
    boundary_mask = boundary_mask.copy().astype(bool)
    H, W = boundary_mask.shape

    skel = skeletonize(boundary_mask)
    endpoints = find_skeleton_endpoints(skel)

    for r, c in endpoints:
        r = int(r)
        c = int(c)

        distances = {
            "top": r,
            "bottom": H - 1 - r,
            "left": c,
            "right": W - 1 - c,
        }

        side = min(distances, key=distances.get)
        dmin = distances[side]

        if dmin > max_dist_to_frame:
            continue

        if side == "top":
            r2, c2 = 0, c
        elif side == "bottom":
            r2, c2 = H - 1, c
        elif side == "left":
            r2, c2 = r, 0
        else:
            r2, c2 = r, W - 1

        rr, cc = line(r, c, r2, c2)
        boundary_mask[rr, cc] = True

    return boundary_mask


def build_centerline_boundary_from_binary(
    img_np: np.ndarray,
    close_radius: int = 1,
    final_radius: int = 1,
    max_dist_to_frame: int = 14,
):
    """
    将粗黑二值晶界转换成“中心线晶界”。

    核心逻辑：
    1. 先把 JPG/PNG 的黑色晶界阈值化；
    2. 对粗晶界做 skeletonize，取线条中心，而不是取粗线两侧边缘；
    3. 再把中心线温和加粗到固定宽度，保证连通域分割时能真正隔开晶粒。
    """
    img = img_np.astype(np.uint8)

    # 对准二值图，127 比 Otsu 更稳定；Otsu 在黑线占比很低时有时会偏向白色峰。
    boundary_mask = img < 127

    # 如果输入是白线黑底，自动翻转为“黑线=晶界”的逻辑。
    if boundary_mask.mean() > 0.5:
        boundary_mask = ~boundary_mask

    # 先对原始粗线补小缝，避免 skeleton 后断裂。
    if close_radius and close_radius > 0:
        boundary_mask = binary_closing(boundary_mask, footprint=disk(int(close_radius)))

    boundary_mask = remove_small_objects(boundary_mask.astype(bool), min_size=8)

    # 关键：粗线 -> 单像素中心线。
    centerline = skeletonize(boundary_mask)

    # 把靠近图像边缘的中心线端点接到边框。
    centerline = connect_boundary_endpoints_to_frame(
        centerline,
        max_dist_to_frame=max_dist_to_frame
    )

    # 用固定半径重新生成分割用晶界。final_radius=1 通常得到约 3 px 宽，
    # 足够阻断连通域，但不会变成“两条边界”。
    if final_radius and final_radius > 0:
        boundary_for_seg = binary_dilation(centerline, footprint=disk(int(final_radius)))
    else:
        boundary_for_seg = centerline.copy()

    # 外框设为晶界，防止白色区域从图像边缘绕通。
    boundary_for_seg[0, :] = True
    boundary_for_seg[-1, :] = True
    boundary_for_seg[:, 0] = True
    boundary_for_seg[:, -1] = True

    return boundary_for_seg.astype(bool), centerline.astype(bool), boundary_mask.astype(bool)


def segment_grains_from_binary_input(img_np: np.ndarray, min_grain_area=50, debug_dir=None):
    """
    针对已经是二值/准二值边界图的输入。

    和旧版不同：
    - 不再把整条粗黑线直接当作概率边界；
    - 先 skeletonize 成中心线，再用固定宽度边界做连通域；
    - 这样粗边界不会在后续分析中表现成两条平行边界。
    """

    boundary_mask, centerline, raw_boundary = build_centerline_boundary_from_binary(
        img_np=img_np,
        close_radius=1,
        final_radius=1,
        max_dist_to_frame=14,
    )

    internal = ~boundary_mask

    internal = remove_small_holes(
        internal,
        area_threshold=max(16, min_grain_area // 2)
    )

    internal = remove_small_objects(
        internal,
        min_size=min_grain_area
    )

    # 二值晶界图已经给出了拓扑结构，直接连通域分割比 watershed 更稳。
    labels = label(internal)
    labels = remove_small_objects(labels, min_size=min_grain_area)
    labels, _, _ = relabel_sequential(labels)

    # prob_map 只表达“中心线晶界证据”，不要再表达粗黑线两侧边缘。
    prob_map = centerline.astype(np.float32)
    distance_map = ndi.distance_transform_edt(internal)
    thr = 0.5

    if debug_dir is not None:
        debug_dir = Path(debug_dir)
        debug_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(debug_dir / "debug_binary_raw_boundary.png"), raw_boundary.astype(np.uint8) * 255)
        cv2.imwrite(str(debug_dir / "debug_binary_centerline.png"), centerline.astype(np.uint8) * 255)
        cv2.imwrite(str(debug_dir / "debug_binary_boundary_for_seg.png"), boundary_mask.astype(np.uint8) * 255)
        cv2.imwrite(str(debug_dir / "debug_binary_internal.png"), internal.astype(np.uint8) * 255)

    return labels, internal.astype(np.uint8), distance_map, thr, prob_map

def estimate_median_grain_area(labels, min_grain_area=20):
    """
    根据已有 label 估计正常晶粒的中位面积。
    用于判断黑色区域是否像一个正常晶粒。
    """
    areas = [
        r.area for r in regionprops(labels)
        if r.label > 0 and r.area >= max(3, min_grain_area // 2)
    ]

    if len(areas) == 0:
        return float(max(10, min_grain_area))

    return float(np.median(areas))

def fill_zero_with_nearest_label(label_img: np.ndarray) -> np.ndarray:
    """
    将 labels 中的 0 区域填充为最近的非 0 label。
    这样 labels.npy 中不会再保留晶界/背景 0。
    """
    labels_filled = label_img.copy().astype(np.int32)

    zero_mask = labels_filled == 0

    if not np.any(zero_mask):
        return labels_filled

    if labels_filled.max() <= 0:
        raise ValueError("labels 全部为 0，无法填充到最近晶粒。")

    # distance_transform_edt 对 True 区域寻找最近 False 区域
    # 这里 True = 0 区域，False = 非 0 晶粒区域
    _, indices = ndi.distance_transform_edt(
        zero_mask,
        return_distances=True,
        return_indices=True
    )

    labels_filled[zero_mask] = labels_filled[
        indices[0][zero_mask],
        indices[1][zero_mask]
    ]

    return labels_filled

def split_large_black_regions_current(
    labels,
    internal_mask,
    prob_map,
    median_area=None,
    min_region_area=20,
    lower_ratio=0.35,
    upper_ratio=1.80,
    large_split_ratio=1.60,
    max_boundary_prob=0.45,
    debug_dir=None,
):
    """
    黑色未分割区域补救 v3。

    当前 prob_map 是晶界概率图。

    处理对象：
        labels == 0 且 internal_mask > 0

    功能：
        1. 小黑区忽略，不生成点状晶粒；
        2. 面积接近正常晶粒的黑区，补成一个晶粒；
        3. 面积明显过大的黑区，内部 watershed 分裂成多个晶粒。
    """
    labels_fixed = labels.copy().astype(np.int32)
    internal_bool = internal_mask.astype(bool)

    if median_area is None:
        median_area = estimate_median_grain_area(
            labels_fixed,
            min_grain_area=min_region_area
        )

    black_internal = (labels_fixed == 0) & internal_bool
    uncertain_mask = np.zeros_like(labels_fixed, dtype=bool)

    if not np.any(black_internal):
        return labels_fixed, uncertain_mask

    black_cc = label(black_internal)
    next_label = int(labels_fixed.max()) + 1

    rescue_min_area = max(
        int(min_region_area),
        int(0.12 * median_area)
    )

    black_candidate_debug = np.zeros_like(labels_fixed, dtype=np.uint8)
    black_split_debug = np.zeros_like(labels_fixed, dtype=np.uint8)

    for r in regionprops(black_cc):
        area = int(r.area)
        region_mask = black_cc == r.label

        if area < rescue_min_area:
            continue

        black_candidate_debug[region_mask] = 255

        mean_boundary_prob = float(prob_map[region_mask].mean())

        # 对大黑区不要用 mean_boundary_prob 卡太死。
        # 大黑区里可能包含边界和内部，平均值不一定很低。
        is_large_black = area > large_split_ratio * median_area

        if (not is_large_black) and mean_boundary_prob > max_boundary_prob:
            uncertain_mask[region_mask] = True
            continue

        # 情况 A：面积像一个正常晶粒，直接补成一个晶粒
        if lower_ratio * median_area <= area <= upper_ratio * median_area:
            labels_fixed[region_mask] = next_label
            next_label += 1
            continue

        # 情况 B：面积明显过大，尝试分裂
        if is_large_black:
            region_dist = ndi.distance_transform_edt(region_mask)
            dist_vals = region_dist[region_dist > 0]

            if len(dist_vals) < 20:
                uncertain_mask[region_mask] = True
                continue

            est_radius = np.sqrt(max(median_area, 1.0) / np.pi)

            dist_smooth = ndi.gaussian_filter(
                region_dist,
                sigma=float(np.clip(est_radius * 0.10, 0.6, 1.8))
            )

            expected_n = int(np.clip(round(area / median_area), 2, 30))
            min_distance = int(np.clip(est_radius * 0.55, 2, 16))

            coords = peak_local_max(
                dist_smooth,
                min_distance=min_distance,
                labels=region_mask,
                threshold_abs=np.percentile(dist_smooth[region_mask], 35)
            )

            if len(coords) < 2:
                # 如果找不到多个 marker，不要直接补成一个巨大晶粒
                uncertain_mask[region_mask] = True
                continue

            if len(coords) > expected_n:
                scores = dist_smooth[coords[:, 0], coords[:, 1]]
                keep = np.argsort(scores)[::-1][:expected_n]
                coords = coords[keep]

            markers = np.zeros_like(labels_fixed, dtype=np.int32)
            for i, (rr, cc) in enumerate(coords, start=1):
                markers[rr, cc] = i

            markers = ndi.label(markers > 0)[0]

            if markers.max() < 2:
                uncertain_mask[region_mask] = True
                continue

            dist_norm = normalize01(dist_smooth, region_mask)
            prob_norm = normalize01(prob_map, region_mask)

            # 对黑区分裂：距离负责生成块，prob_map 负责让边界贴近模型晶界
            terrain = -0.45 * dist_norm + 0.55 * prob_norm

            sub_labels = watershed(
                terrain,
                markers=markers,
                mask=region_mask,
                watershed_line=False
            )

            min_part_area = max(
                int(min_region_area),
                int(0.12 * median_area)
            )

            valid_parts = []

            for sid in range(1, int(sub_labels.max()) + 1):
                sub_mask = sub_labels == sid
                sub_area = int(np.sum(sub_mask))

                if sub_area >= min_part_area:
                    valid_parts.append(sub_mask)

            if len(valid_parts) < 2:
                uncertain_mask[region_mask] = True
                continue

            for sub_mask in valid_parts:
                labels_fixed[sub_mask] = next_label
                black_split_debug[sub_mask] = 255
                next_label += 1

            continue

        # 情况 C：面积不合适，不补
        uncertain_mask[region_mask] = True

    labels_fixed, _, _ = relabel_sequential(labels_fixed)

    if debug_dir is not None:
        debug_dir = Path(debug_dir)
        debug_dir.mkdir(parents=True, exist_ok=True)

        cv2.imwrite(
            str(debug_dir / "debug_black_internal.png"),
            black_internal.astype(np.uint8) * 255
        )
        cv2.imwrite(
            str(debug_dir / "debug_black_candidates.png"),
            black_candidate_debug
        )
        cv2.imwrite(
            str(debug_dir / "debug_black_split.png"),
            black_split_debug
        )
        cv2.imwrite(
            str(debug_dir / "debug_uncertain_mask.png"),
            uncertain_mask.astype(np.uint8) * 255
        )
        cv2.imwrite(
            str(debug_dir / "debug_zero_after_black_rescue.png"),
            (labels_fixed == 0).astype(np.uint8) * 255
        )

    print(
        f"[Black rescue v3] median_area={median_area:.1f}, "
        f"rescue_min_area={rescue_min_area}, "
        f"large_split_ratio={large_split_ratio}, "
        f"max_boundary_prob={max_boundary_prob:.3f}"
    )

    return labels_fixed, uncertain_mask

def merge_tiny_labels_to_neighbors(labels, min_area=20):
    """
    把极小 label 合并到相邻晶粒，避免点状假晶粒参与统计。
    """
    labels_fixed = labels.copy().astype(np.int32)

    for r in regionprops(labels_fixed):
        lab = r.label
        area = int(r.area)

        if lab <= 0 or area >= min_area:
            continue

        region_mask = labels_fixed == lab

        dilated = binary_dilation(region_mask, footprint=disk(1))
        neighbor_pixels = labels_fixed[dilated & (~region_mask)]

        neighbor_pixels = neighbor_pixels[neighbor_pixels > 0]
        neighbor_pixels = neighbor_pixels[neighbor_pixels != lab]

        if len(neighbor_pixels) == 0:
            labels_fixed[region_mask] = 0
            continue

        vals, counts = np.unique(neighbor_pixels, return_counts=True)
        target = vals[np.argmax(counts)]

        labels_fixed[region_mask] = target

    labels_fixed, _, _ = relabel_sequential(labels_fixed)
    return labels_fixed

def merge_unsupported_boundaries(
    labels,
    support_map,
    min_support=0.20,
    min_boundary_len=3,
    debug_dir=None,
):
    """
    合并没有边界证据的相邻 label。

    作用：
    - 删除 watershed 在低边界区域产生的竖直/水平假切线；
    - 只保留 support_map 上有证据的分割线。
    """
    labels = labels.copy().astype(np.int32)

    pair_values = {}

    def add_pair(a, b, v):
        if a <= 0 or b <= 0 or a == b:
            return
        if a > b:
            a, b = b, a
        pair_values.setdefault((int(a), int(b)), []).append(float(v))

    # 上下相邻
    a = labels[:-1, :]
    b = labels[1:, :]
    s = np.maximum(support_map[:-1, :], support_map[1:, :])
    ys, xs = np.where((a > 0) & (b > 0) & (a != b))
    for y, x in zip(ys, xs):
        add_pair(a[y, x], b[y, x], s[y, x])

    # 左右相邻
    a = labels[:, :-1]
    b = labels[:, 1:]
    s = np.maximum(support_map[:, :-1], support_map[:, 1:])
    ys, xs = np.where((a > 0) & (b > 0) & (a != b))
    for y, x in zip(ys, xs):
        add_pair(a[y, x], b[y, x], s[y, x])

    parent = {}

    def find_root(x):
        parent.setdefault(x, x)
        if parent[x] != x:
            parent[x] = find_root(parent[x])
        return parent[x]

    def union(a, b):
        ra, rb = find_root(a), find_root(b)
        if ra != rb:
            parent[rb] = ra

    merged_boundary_debug = np.zeros_like(labels, dtype=np.uint8)

    for (a, b), vals in pair_values.items():
        if len(vals) < min_boundary_len:
            continue

        vals = np.array(vals, dtype=np.float32)

        # 用 70 分位数，比均值更能反映“这条边界上是否有局部强证据”
        boundary_support = float(np.percentile(vals, 70))

        if boundary_support < min_support:
            union(a, b)

    # 应用合并
    new_labels = np.zeros_like(labels, dtype=np.int32)
    label_map = {}
    next_id = 1

    for lab in np.unique(labels):
        if lab == 0:
            continue

        root = find_root(int(lab))

        if root not in label_map:
            label_map[root] = next_id
            next_id += 1

        new_labels[labels == lab] = label_map[root]

    new_labels, _, _ = relabel_sequential(new_labels)

    if debug_dir is not None:
        cv2.imwrite(
            str(Path(debug_dir) / "debug_after_merge_unsupported.png"),
            (new_labels > 0).astype(np.uint8) * 255
        )

    return new_labels

def split_oversized_labels_by_edges(
    labels,
    img_np,
    prob_map,
    min_grain_area=50,
    area_ratio=3.0,
    max_splits=4,
    min_split_support=0.14,
    max_candidate_rank=1,
    top_gap_ratio=1.25,
    severe_area_ratio=6.0,
    debug_dir=None,
):
    """
    保守版过大正 label 二次分裂。

    目标：
    - 只处理真正明显偏大的 label；
    - 避免把正常晶粒也二次切碎；
    - 对真正大块，如果距离峰 marker 不够，再使用 support_map fallback。
    """
    labels_new = labels.copy().astype(np.int32)

    support_map = compute_boundary_support_from_image(
        img_np=img_np,
        prob_map=prob_map,
        debug_dir=debug_dir,
    )

    props = [
        r for r in regionprops(labels_new)
        if r.label > 0 and r.area >= min_grain_area
    ]

    if len(props) == 0:
        return labels_new

    areas = np.array([r.area for r in props], dtype=np.float32)

    ref_area = float(np.percentile(areas, 50))
    ref_len = np.sqrt(ref_area)
    ref_eq_diam = float(np.sqrt(4.0 * ref_area / np.pi))

    # 面积排名，rank=1 表示最大 label
    sorted_props = sorted(props, key=lambda p: p.area, reverse=True)
    rank_map = {
        int(p.label): rank
        for rank, p in enumerate(sorted_props, start=1)
    }

    top_area = float(sorted_props[0].area)

    if len(sorted_props) >= 2:
        second_area = float(sorted_props[1].area)
    else:
        second_area = 1.0

    top_gap = top_area / (second_area + 1e-6)

    print(
        f"[Oversized setup] ref_area={ref_area:.1f}, "
        f"top_area={top_area:.1f}, second_area={second_area:.1f}, "
        f"top_gap={top_gap:.3f}"
    )

    next_label = int(labels_new.max()) + 1

    split_debug = np.zeros_like(labels_new, dtype=np.uint8)
    candidate_debug = np.zeros_like(labels_new, dtype=np.uint8)

    for r in props:
        lab = int(r.label)
        area = int(r.area)
        region_mask = labels_new == lab

        minr, minc, maxr, maxc = r.bbox
        bbox_h = maxr - minr
        bbox_w = maxc - minc

        touch_border = (
            minr <= 1 or minc <= 1 or
            maxr >= labels_new.shape[0] - 1 or
            maxc >= labels_new.shape[1] - 1
        )

        eq_diam = float(np.sqrt(4.0 * area / np.pi))

        candidate_reasons = []

        rank = rank_map.get(lab, 999)

        is_top_candidate = rank <= max_candidate_rank
        is_area_big = area >= area_ratio * ref_area

        # 关键新增：
        # 最大晶粒必须明显大于第二大晶粒，才认为它是异常欠分割块。
        # 或者它本身极端大，超过 severe_area_ratio * ref_area。
        is_top_outlier = (
                rank == 1 and top_gap >= top_gap_ratio
        )

        is_extremely_large = (
                area >= severe_area_ratio * ref_area
        )

        is_severe_oversize = is_top_outlier or is_extremely_large

        if is_top_candidate and is_area_big and is_severe_oversize:
            if is_top_outlier:
                candidate_reasons.append("top_gap_outlier")
            if is_extremely_large:
                candidate_reasons.append("extremely_large")

        if len(candidate_reasons) == 0:
            if is_top_candidate and is_area_big:
                print(
                    f"[Oversized skip] label={lab}, area={area}: "
                    f"not severe enough, top_gap={top_gap:.3f}, "
                    f"area/ref={area / (ref_area + 1e-6):.2f}"
                )
            continue

        candidate_debug[region_mask] = 255

        print(
            f"[Oversized candidate] label={lab}, area={area}, "
            f"bbox=({bbox_h},{bbox_w}), touch_border={touch_border}, "
            f"reasons={candidate_reasons}"
        )

        dist = ndi.distance_transform_edt(region_mask)
        dist_vals = dist[dist > 0]

        if len(dist_vals) < 20:
            continue

        est_radius = np.sqrt(max(ref_area, 1.0) / np.pi)

        dist_smooth = ndi.gaussian_filter(
            dist,
            sigma=float(np.clip(est_radius * 0.10, 0.6, 1.8))
        )

        expected_n = int(np.clip(round(area / ref_area), 2, max_splits))

        # 对 rank=1 的最大区域，至少尝试切成 3 块
        if rank <= max_candidate_rank:
            expected_n = max(expected_n, 3)

        # 先用距离场找 marker
        min_distance = int(np.clip(est_radius * 0.45, 2, 16))
        region_vals = dist_smooth[region_mask]
        thr_abs = float(np.percentile(region_vals, 30))

        coords = peak_local_max(
            dist_smooth,
            min_distance=min_distance,
            labels=region_mask,
            threshold_abs=thr_abs,
            exclude_border=False
        )

        markers = np.zeros_like(labels_new, dtype=np.int32)

        if len(coords) >= 2:
            if len(coords) > expected_n:
                scores = dist_smooth[coords[:, 0], coords[:, 1]]
                keep = np.argsort(scores)[::-1][:expected_n]
                coords = coords[keep]

            for i, (rr, cc) in enumerate(coords, start=1):
                markers[rr, cc] = i

            markers = ndi.label(markers > 0)[0]

        # 关键：fallback 只允许真正很大的 label 使用
        allow_fallback = (
                rank <= max_candidate_rank and
                area >= area_ratio * ref_area and
                is_severe_oversize
        )

        if markers.max() < 2 and allow_fallback:
            s_vals = support_map[region_mask]

            if len(s_vals) > 0:
                edge_thr = float(np.percentile(s_vals, 60))
                edge_thr = min(edge_thr, 0.32)
                edge_thr = max(edge_thr, 0.10)

                inner_mask = ndi.binary_erosion(
                    region_mask,
                    structure=np.ones((3, 3), dtype=bool),
                    iterations=1
                )

                internal_edges = (support_map >= edge_thr) & inner_mask
                internal_edges = binary_dilation(internal_edges, footprint=disk(1))

                seed_mask = region_mask & (~internal_edges)

                seed_min_area = max(
                    min_grain_area,
                    int(0.08 * ref_area)
                )

                seed_mask = remove_small_objects(
                    seed_mask,
                    min_size=seed_min_area
                )

                seed_cc = label(seed_mask)

                seed_props = [
                    p for p in regionprops(seed_cc)
                    if p.area >= seed_min_area
                ]

                if len(seed_props) > expected_n:
                    seed_props = sorted(
                        seed_props,
                        key=lambda p: p.area,
                        reverse=True
                    )[:expected_n]

                markers = np.zeros_like(labels_new, dtype=np.int32)

                for i, p in enumerate(seed_props, start=1):
                    markers[seed_cc == p.label] = i

                if markers.max() >= 2:
                    print(
                        f"[Oversized marker fallback] label={lab}, "
                        f"area={area}, seed_count={markers.max()}, "
                        f"edge_thr={edge_thr:.3f}"
                    )

        if markers.max() < 2:
            print(
                f"[Oversized skip] label={lab}, area={area}: "
                f"markers < 2"
            )
            continue

        dist_norm = normalize01(dist_smooth, region_mask)
        support_norm = normalize01(support_map, region_mask)

        # 不要过度依赖 support，否则会沿噪声乱切。
        terrain = -0.35 * dist_norm + 0.65 * support_norm

        sub_labels = watershed(
            terrain,
            markers=markers,
            mask=region_mask,
            watershed_line=False
        )

        split_boundary = find_boundaries(sub_labels, mode="inner") & region_mask

        if not np.any(split_boundary):
            print(f"[Oversized skip] label={lab}, area={area}: no split boundary")
            continue

        split_support = float(np.percentile(support_map[split_boundary], 65))

        if split_support < min_split_support:
            print(
                f"[Oversized skip] label={lab}, area={area}: "
                f"split_support={split_support:.3f} < {min_split_support:.3f}"
            )
            continue

        min_part_area = max(
            min_grain_area,
            int(0.15 * ref_area)
        )

        valid_parts = []

        for sid in range(1, int(sub_labels.max()) + 1):
            sub_mask = sub_labels == sid
            sub_area = int(np.sum(sub_mask))

            if sub_area >= min_part_area:
                valid_parts.append(sub_mask)

        if len(valid_parts) < 2:
            print(
                f"[Oversized skip] label={lab}, area={area}: "
                f"valid_parts={len(valid_parts)} < 2"
            )
            continue

        print(
            f"[Oversized split OK] label={lab}, area={area}, "
            f"parts={len(valid_parts)}, split_support={split_support:.3f}"
        )

        labels_new[region_mask] = 0

        for sub_mask in valid_parts:
            labels_new[sub_mask] = next_label
            split_debug[sub_mask] = 255
            next_label += 1

    labels_new, _, _ = relabel_sequential(labels_new)

    if debug_dir is not None:
        debug_dir = Path(debug_dir)
        debug_dir.mkdir(parents=True, exist_ok=True)

        cv2.imwrite(
            str(debug_dir / "debug_oversized_candidates.png"),
            candidate_debug
        )

        cv2.imwrite(
            str(debug_dir / "debug_split_oversized_labels.png"),
            split_debug
        )

    print(
        f"[Oversized split] ref_area={ref_area:.1f}, "
        f"area_ratio={area_ratio}, "
        f"max_splits={max_splits}, "
        f"max_candidate_rank={max_candidate_rank}, "
        f"min_split_support={min_split_support}"
    )

    return labels_new

def save_label_area_rank_debug(labels, debug_dir, top_k=30):
    """
    保存面积排名前 top_k 的 label 区域。
    用于判断左侧大区域到底是不是正 label，以及它的面积排名。
    """
    debug_dir = Path(debug_dir)
    debug_dir.mkdir(parents=True, exist_ok=True)

    props = [r for r in regionprops(labels) if r.label > 0]
    props = sorted(props, key=lambda r: r.area, reverse=True)

    rank_img = np.zeros_like(labels, dtype=np.uint8)

    for rank, r in enumerate(props[:top_k], start=1):
        rank_img[labels == r.label] = int(255 * (top_k - rank + 1) / top_k)
        minr, minc, maxr, maxc = r.bbox
        print(
            f"[Label area rank] rank={rank}, "
            f"label={r.label}, area={r.area}, "
            f"bbox=({maxr-minr},{maxc-minc}), "
            f"centroid=({r.centroid[0]:.1f},{r.centroid[1]:.1f})"
        )

    cv2.imwrite(
        str(debug_dir / "debug_label_area_rank_top.png"),
        rank_img
    )

# -----------------------------
# Single image inference
# -----------------------------
def single_inference(
    image_path,
    output_path,
    model,
    device,
    denoise_model=None,
    min_grain_area=None,
    source_image_path=None,
    pixel_size_override=None,
    force_binary_mode=False,
    refined_from=None,
):
    img_np = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img_np is None:
        raise RuntimeError("Failed to load image")

    # source_image_path 用于“手动修正边界”模式：
    # image_path 是用户编辑后的二值晶界图，source_image_path 仍然是原始金相图。
    display_image_path = source_image_path or image_path
    support_img_np = cv2.imread(display_image_path, cv2.IMREAD_GRAYSCALE)
    if support_img_np is None:
        support_img_np = img_np
        display_image_path = image_path

    # 不要再手动 resize 小图

    if pixel_size_override is not None:
        pixel_size_um = float(pixel_size_override)
        print(f"[Scale] use override pixel_size_um: {pixel_size_um:.4f} μm/px")
    else:
        pixel_size_um = detect_pixel_size(display_image_path)
        if pixel_size_um is None:
            pixel_size_um = 0.0298
            print("[Scale] fallback to default 0.0298 μm/px")
        else:
            print(f"[Scale] auto-detected: {pixel_size_um:.4f} μm/px")
    print(f"空间标定参数infer.py (μm): {pixel_size_um}")

    H, W = img_np.shape[:2]

    if min_grain_area is None:
        if min(H, W) < 128:
            min_grain_area = max(3, int(0.0015 * H * W))
        elif min(H, W) < 256:
            min_grain_area = max(8, int(0.0010 * H * W))
        else:
            min_grain_area = 50

    print(f"[Area] min_grain_area = {min_grain_area}")

    debug_dir = os.path.join(os.path.dirname(output_path), "debug")
    os.makedirs(debug_dir, exist_ok=True)

    binary_input_mode = force_binary_mode or is_binary_like_image(img_np)

    if binary_input_mode:
        print("[Mode] binary/quasi-binary boundary image detected -> centerline connected-component segmentation")

        labels, internal_mask, distance_map, thr, prob_map = segment_grains_from_binary_input(
            img_np=img_np,
            min_grain_area=min_grain_area,
            debug_dir=debug_dir,
        )
        boundary_mask = prob_map > 0.5

        cv2.imwrite(str(Path(debug_dir) / "debug_binary_input.png"), img_np)
        cv2.imwrite(str(Path(debug_dir) / "debug_binary_prob.png"), (prob_map * 255).astype(np.uint8))
        cv2.imwrite(str(Path(debug_dir) / "debug_binary_internal.png"), (internal_mask * 255).astype(np.uint8))

    else:
        model.eval()
        with torch.no_grad():
            prob_raw = infer_full_image(img_np, model, device, patch_size=256, stride=128)

            img_enh = enhance_grain_image(img_np)
            prob_enh = infer_full_image(img_enh, model, device, patch_size=256, stride=128)

        prob_map = np.where(
            prob_raw > 0.15,
            np.maximum(prob_raw, 0.25 * prob_enh),
            prob_raw
        )
        prob_map = np.clip(prob_map, 0.0, 1.0).astype(np.float32)

        labels, internal_mask, distance_map, thr, boundary_mask = segment_grains_from_boundary(
            prob_map=prob_map,
            thr=None,
            min_grain_area=min_grain_area,
            debug_dir=debug_dir,
        )

    # =====================================================
    # 后处理 1：估计晶粒面积尺度
    # =====================================================
    median_area = estimate_median_grain_area(
        labels,
        min_grain_area=min_grain_area
    )

    rescue_min_area = max(
        min_grain_area,
        int(0.15 * median_area)
    )

    # =====================================================
    # 后处理 2：黑区补救，只处理 labels == 0 且 internal_mask > 0
    # =====================================================
    labels, uncertain_mask = split_large_black_regions_current(
        labels=labels,
        internal_mask=internal_mask,
        prob_map=prob_map,
        median_area=median_area,
        min_region_area=rescue_min_area,
        lower_ratio=0.35,
        upper_ratio=1.80,
        large_split_ratio=1.60,
        max_boundary_prob=max(0.35, thr * 1.10),
        debug_dir=debug_dir,
    )

    labels, _, _ = relabel_sequential(labels)

    # =====================================================
    # 后处理 3：清理黑区补救可能产生的小 label
    # =====================================================
    tiny_merge_area = max(
        min_grain_area,
        int(0.10 * median_area)
    )

    labels = merge_tiny_labels_to_neighbors(
        labels,
        min_area=tiny_merge_area
    )

    labels, _, _ = relabel_sequential(labels)

    # =====================================================
    # 后处理 4：生成边界支持图
    # 普通金相图：模型晶界 + 原图弱边界。
    # 二值/准二值图：只使用中心线晶界证据，避免粗黑线两侧梯度再次变成双边界。
    # =====================================================
    if binary_input_mode:
        support_map = ndi.gaussian_filter(prob_map.astype(np.float32), sigma=0.8)
        support_map = normalize01(support_map)
        cv2.imwrite(
            str(Path(debug_dir) / "debug_binary_centerline_support_map.png"),
            (np.clip(support_map, 0, 1) * 255).astype(np.uint8)
        )
    else:
        support_map = compute_boundary_support_from_image(
            img_np=support_img_np,
            prob_map=prob_map,
            debug_dir=debug_dir,
        )

    # =====================================================
    # 后处理 5：过大正 label 二次分裂
    # 注意：二值/准二值图已经由用户给定晶界拓扑，不再做自动二次分裂，
    # 否则粗线两侧或 JPG 压缩边缘可能再次制造假分割。
    # =====================================================
    cv2.imwrite(
        str(Path(debug_dir) / "debug_zero_before_oversize.png"),
        (labels == 0).astype(np.uint8) * 255
    )

    raw_vis = labels_to_color_image_expand(
        labels,
        uncertain_mask=None,
        expand_radius=0
    )
    raw_vis = cv2.cvtColor(raw_vis, cv2.COLOR_RGB2BGR)
    cv2.imwrite(
        str(Path(debug_dir) / "debug_labels_raw_no_fill.png"),
        raw_vis
    )

    save_label_area_rank_debug(
        labels,
        debug_dir=debug_dir,
        top_k=30
    )

    if binary_input_mode:
        print("[Mode] binary input: skip oversized split and unsupported-boundary merge")
    else:
        labels = split_oversized_labels_by_edges(
            labels=labels,
            img_np=support_img_np,
            prob_map=prob_map,
            min_grain_area=min_grain_area,
            area_ratio=3.0,
            max_splits=5,
            min_split_support=0.14,
            max_candidate_rank=1,
            top_gap_ratio=1.25,
            severe_area_ratio=6.0,
            debug_dir=debug_dir,
        )

        labels, _, _ = relabel_sequential(labels)

        # =====================================================
        # 后处理 6：二次分裂后，再合并没有边界证据的横/竖假分割
        # 这是你当前流程缺的关键一步
        # =====================================================
        label_vis_after_split = labels_to_color_image_expand(
            labels,
            uncertain_mask=None,
            expand_radius=0
        )
        label_vis_after_split = cv2.cvtColor(label_vis_after_split, cv2.COLOR_RGB2BGR)

        cv2.imwrite(
            str(Path(debug_dir) / "debug_labels_after_oversize_before_merge.png"),
            label_vis_after_split
        )

        labels = merge_unsupported_boundaries(
            labels=labels,
            support_map=support_map,
            min_support=0.16,
            min_boundary_len=5,
            debug_dir=debug_dir,
        )

        labels, _, _ = relabel_sequential(labels)

    # =====================================================
    # 后处理 7：最后再清理一次小碎片
    # =====================================================
    labels = merge_tiny_labels_to_neighbors(
        labels,
        min_area=tiny_merge_area
    )

    labels, _, _ = relabel_sequential(labels)

    # =====================================================
    # Debug 输出
    # =====================================================
    cv2.imwrite(
        str(Path(debug_dir) / "debug_zero_after_final_postprocess.png"),
        (labels == 0).astype(np.uint8) * 255
    )

    tiny_debug = np.zeros_like(labels, dtype=np.uint8)
    for r in regionprops(labels):
        if r.label > 0 and r.area < tiny_merge_area:
            tiny_debug[labels == r.label] = 255

    cv2.imwrite(
        str(Path(debug_dir) / "debug_remaining_tiny_labels.png"),
        tiny_debug
    )

    stats = compute_grain_stats(
        labels=labels,
        uncertain_mask=uncertain_mask,
        pixel_size_um=pixel_size_um,
    )
    grain_count = stats["count"]
    mean_diameter = stats["mean_diameter"]

    foreground_area = np.sum(internal_mask > 0)
    uncertain_area = np.sum(uncertain_mask)
    uncertain_ratio = uncertain_area / foreground_area if foreground_area > 0 else 0.0

    print(f"[Boundary] threshold = {thr:.4f}")
    print(f"[Quality] uncertain area ratio = {uncertain_ratio:.3f}")
    print(f"晶粒数量: {grain_count}")
    print(f"平均晶粒等效直径 (μm): {mean_diameter}")

    cv2.imwrite(f"{output_path}_prob.png", (prob_map * 255).astype(np.uint8))

    boundary_edit_path = f"{output_path}_boundary_edit.png"
    cv2.imwrite(
        boundary_edit_path,
        (boundary_mask.astype(np.uint8) * 255)
    )
    print(f"[Saved] 可编辑晶界图: {boundary_edit_path}")

    if refined_from is not None:
        refine_manifest_path = f"{output_path}_manual_refine_manifest.json"
        with open(refine_manifest_path, "w", encoding="utf-8") as f:
            json.dump({
                "refined_from": str(refined_from),
                "source_image_path": str(display_image_path),
                "edited_boundary_path": str(image_path),
                "boundary_edit_path": str(boundary_edit_path),
            }, f, indent=2, ensure_ascii=False)

    label_vis = labels_to_color_image_expand(
        labels,
        uncertain_mask=uncertain_mask,
        expand_radius=None
    )

    label_vis = cv2.cvtColor(label_vis, cv2.COLOR_RGB2BGR)
    cv2.imwrite(f"{output_path}_labels.png", label_vis)
    print(f"[Saved] {output_path}_labels.png")

    input_copy_path = f"{output_path}_input.png"
    shutil.copy(display_image_path, input_copy_path)
    print(f"[Saved] 输入图像复制到: {input_copy_path}")

    damask_dir = os.path.join(os.path.dirname(output_path), "damask_input")
    os.makedirs(damask_dir, exist_ok=True)


    # 先把 0 边界融入最近晶粒
    labels_for_save = fill_zero_with_nearest_label(labels)

    # 再重新编号成 1, 2, 3, ...
    unique_labels = np.unique(labels_for_save)
    unique_labels = unique_labels[unique_labels != 0]

    relabel_dict = {old: new + 1 for new, old in enumerate(unique_labels)}
    for old, new in relabel_dict.items():
        labels_for_save[labels_for_save == old] = new

    num_grains = len(unique_labels)
    print(f"[DAMASK] 晶粒数量: {num_grains}")

    print("[DAMASK] labels.npy unique values after zero-fill:", np.unique(labels_for_save))

    damask_label_vis = labels_to_color_image_expand(
        labels_for_save,
        uncertain_mask=None,
        expand_radius=0
    )

    damask_label_vis = cv2.cvtColor(damask_label_vis, cv2.COLOR_RGB2BGR)

    cv2.imwrite(
        os.path.join(damask_dir, "labels_for_damask_no_zero.png"),
        damask_label_vis
    )

    print("[DAMASK] ✅ 已生成 labels_for_damask_no_zero.png")

    labels_npy_file = os.path.join(damask_dir, "labels.npy")
    np.save(labels_npy_file, labels_for_save)
    print(f"[DAMASK] ✅ 已生成 labels.npy: {labels_npy_file}")
    print("[DAMASK] labels.npy min:", labels_for_save.min())
    print("[DAMASK] labels.npy max:", labels_for_save.max())
    print("[DAMASK] labels.npy has zero:", np.any(labels_for_save == 0))

    pixel_file = os.path.join(damask_dir, "pixel_size.json")
    with open(pixel_file, "w", encoding="utf-8") as f:
        json.dump({"um_per_pixel": float(pixel_size_um)}, f, indent=2)
    print(f"[DAMASK] ✅ 已生成 pixel_size.json: {pixel_file}")

    # =====================================================
    # labels.npy + pixel_size.json -> features/step_0/*.npy -> zip
    # =====================================================
    try:
        task_output_dir = os.path.dirname(output_path)

        estore_package_root = os.path.join(task_output_dir, "estore_package")
        os.makedirs(estore_package_root, exist_ok=True)

        sample_name = f"sample_{Path(output_path).name}"
        zip_out = os.path.join(
            estore_package_root,
            f"{sample_name}_estore_input.zip"
        )

        estore_args = SimpleNamespace(
            labels=labels_npy_file,
            pixel_size_json=pixel_file,
            um_per_px=None,
            out_root=estore_package_root,
            sample_name=sample_name,
            zip_out=zip_out,

            # 和 prepare_estore_package_from_labels.py 默认参数保持一致
            min_area=20,
            zero_mode="fill",
            seed=2026,
            overwrite=True,

            # load 参数，后续可以再从前端传入
            dotf_yy_0=-0.02,
            dotf_yy_1=-0.04,
            load_N0=20,
            load_N1=20,
            load_t0=1.0,
            load_t1=1.0,
        )

        estore_sample_dir, estore_zip_path = build_standard_sample(estore_args)

        print(f"[E_STORE] ✅ 已生成标准输入 sample_dir: {estore_sample_dir}")
        print(f"[E_STORE] ✅ 已生成标准输入 zip: {estore_zip_path}")

    except Exception as e:
        estore_sample_dir = None
        estore_zip_path = None
        print(f"[E_STORE] ❌ 生成标准输入 zip 失败: {e}")

    return {
        "input_image": f"{output_path}_input.png",
        "labels_path": f"{output_path}_labels.png",
        "prob_path": f"{output_path}_prob.png",
        "boundary_edit_path": boundary_edit_path,
        "grain_count": grain_count,
        "mean_diameter_um": mean_diameter,
        "pixel_size_um": pixel_size_um,
        "scale_source": "hough",

        # 新增返回给后端 server.py 用
        "damask_dir": damask_dir,
        "labels_npy_path": labels_npy_file,
        "pixel_size_json_path": pixel_file,
        "estore_sample_dir": str(estore_sample_dir) if estore_sample_dir else None,
        "estore_zip_path": str(estore_zip_path) if estore_zip_path else None,
        "refined_from": refined_from,
    }


def refine_inference_from_boundary(
    original_image_path,
    edited_boundary_path,
    output_path,
    model,
    device,
    denoise_model=None,
    min_grain_area=None,
    pixel_size_um=None,
    refined_from=None,
):
    """
    手动修正晶界后的重新分割入口。

    注意：这里不会重新跑 U-Net。edited_boundary_path 是用户画过的二值晶界图，
    original_image_path 只用于保存输入图、计算边界支持图和保留像素标定。
    """
    return single_inference(
        image_path=edited_boundary_path,
        output_path=output_path,
        model=model,
        device=device,
        denoise_model=denoise_model,
        min_grain_area=min_grain_area,
        source_image_path=original_image_path,
        pixel_size_override=pixel_size_um,
        force_binary_mode=True,
        refined_from=refined_from or original_image_path,
    )


def ensure_same_shape(ref, *arrays):
    out = []
    for a in arrays:
        if a.shape != ref.shape:
            a = cv2.resize(a, (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_NEAREST)
        out.append(a)
    return tuple(out)


def detect_scale_bar_pixels_hough(gray):
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi / 180, threshold=80, minLineLength=40, maxLineGap=10)
    if lines is None:
        return None
    L_pixels = 0
    for line_ in lines:
        x1, y1, x2, y2 = line_[0]
        length = np.hypot(x2 - x1, y2 - y1)
        if length > L_pixels:
            L_pixels = length
    return L_pixels if L_pixels > 0 else None


def detect_scale_bar_pixels_blob(gray):
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    labels = label(bw > 0)
    props = regionprops(labels)
    candidates = []
    for r in props:
        minr, minc, maxr, maxc = r.bbox
        h = maxr - minr
        w = maxc - minc
        aspect = max(h, w) / (min(h, w) + 1e-6)
        if aspect > 5 and r.area > 200:
            candidates.append(max(h, w))
    return max(candidates) if candidates else None


def detect_scale_text(image):
    try:
        text = pytesseract.image_to_string(image)
    except Exception as e:
        print("[WARN] OCR failed, use default scale. Reason:", e)
        text = ""
    match = re.search(r'(\d+)\s*µm', text)
    if match:
        return float(match.group(1))
    return None


def detect_pixel_size(image_path, default=0.0298):
    img = cv2.imread(image_path)
    if img is None:
        return default

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    L = detect_scale_bar_pixels_hough(gray)
    method = "Hough"
    if L is None:
        L = detect_scale_bar_pixels_blob(gray)
        method = "Blob"

    if L is None or L < 20:
        print("[Scale] geometric detection failed → fallback")
        return default

    L_um = detect_scale_text(img)
    if L_um is None:
        candidates = [50, 100, 200, 500]
        px_sizes = [u / L for u in candidates if 0.05 < u / L < 5.0]
        if not px_sizes:
            return default
        pixel_size = min(px_sizes, key=lambda x: abs(x - default))
        print(f"[Scale] {method}: inferred {pixel_size:.4f} μm/px")
        return pixel_size

    pixel_size = L_um / L
    print(f"[Scale] {method}+OCR: {pixel_size:.4f} μm/px")
    return pixel_size


def compute_grain_stats(labels, uncertain_mask, pixel_size_um):
    props = [
        r for r in regionprops(labels)
        if r.label > 0 and not np.any(uncertain_mask[labels == r.label])
    ]

    if len(props) == 0:
        return {"count": 0, "mean_diameter": None}

    areas_um2 = np.array([r.area * pixel_size_um ** 2 for r in props])
    diameters = 2.0 * np.sqrt(areas_um2 / np.pi)
    return {
        "count": len(props),
        "mean_diameter": float(diameters.mean())
    }


def labels_to_color_image_expand(labels, uncertain_mask=None, expand_radius=4):
    from scipy import ndimage as ndi
    import numpy as np

    labels_vis = labels.copy().astype(np.int32)
    bg = (labels_vis == 0)

    if np.any(bg) and labels_vis.max() > 0:
        dist, indices = ndi.distance_transform_edt(bg, return_indices=True)

        if expand_radius is None:
            fill_mask = bg
        else:
            fill_mask = bg & (dist <= expand_radius)

        labels_vis[fill_mask] = labels_vis[
            indices[0][fill_mask],
            indices[1][fill_mask]
        ]

    maxlab = int(labels_vis.max())
    h, w = labels_vis.shape

    rng = np.random.default_rng(42)
    colors = rng.integers(0, 256, size=(maxlab + 1, 3), dtype=np.uint8)
    colors[0] = (0, 0, 0)

    vis = colors[labels_vis.ravel()].reshape((h, w, 3))

    if uncertain_mask is not None:
        vis[uncertain_mask] = np.array([180, 0, 180], dtype=np.uint8)

    return vis


def copy_latest_input_image(output_path: str) -> str:
    base_dir = os.path.dirname(__file__)
    input_dir = os.path.abspath(os.path.join(base_dir, "../../data/input"))
    files = glob.glob(os.path.join(input_dir, "*"))
    if not files:
        return ""
    latest_file = max(files, key=os.path.getmtime)
    input_copy_path = f"{output_path}_input.png"
    shutil.copy(latest_file, input_copy_path)
    print(f"[Saved] 输入图像复制到: {input_copy_path}")
    return os.path.relpath(input_copy_path, start=os.getcwd())

if __name__ == "__main__":
    import sys
    import os
    from pathlib import Path
    import torch

    # 根据你的项目结构导入模型
    from inference.unet_model.unet import UNet

    if len(sys.argv) < 2:
        print("用法: python infer.py <image_path>")
        raise SystemExit(1)

    image_path = sys.argv[1]

    model_path = r"C:\Users\Yamiv\Desktop\grain_web\inference\weights\best.pth"
    output_root = r"C:\Users\Yamiv\Desktop\grain_web\damask\image\256\results"
    os.makedirs(output_root, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    model = UNet()
    ckpt = torch.load(model_path, map_location=device)

    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model.load_state_dict(ckpt)

    model.to(device)
    model.eval()

    stem = Path(image_path).stem
    output_path = os.path.join(output_root, stem)

    result = single_inference(
        image_path=image_path,
        output_path=output_path,
        model=model,
        device=device,
        denoise_model=None,
        min_grain_area=None,
    )

    print("完成:", result)