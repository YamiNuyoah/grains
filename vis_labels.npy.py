# -*- coding: utf-8 -*-
"""
直接可视化 labels.npy

功能：
1. 读取 labels.npy
2. 生成随机彩色晶粒图
3. 生成黑色晶界叠加图
4. 保存 png 图片

只需要手动改下面几个路径。
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


# =========================================================
# 只改这里
# =========================================================

LABELS_NPY = r"D:\code\grain_web\inference\data\srx_output\226d1129-d1a4-4f17-9b26-2e1f1adf7a6c_srxnet\damask_input\labels.npy"

OUT_DIR = r"D:\code\grain_web\inference\data\srx_output\226d1129-d1a4-4f17-9b26-2e1f1adf7a6c_srxnet\damask_input\labels_vis"

# 是否保存高清图
DPI = 300

# 是否显示窗口
SHOW_FIG = True

# 背景 label 是否当作黑色处理，一般 labels 里 0 可能是背景
ZERO_AS_BACKGROUND = False


# =========================================================
# 工具函数
# =========================================================

def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def compute_gb_mask(labels: np.ndarray) -> np.ndarray:
    """
    根据 labels 计算晶界 mask。
    相邻像素 label 不同的位置视为晶界。
    """
    labels = np.asarray(labels)

    gb = np.zeros(labels.shape, dtype=bool)

    diff_y = labels[:-1, :] != labels[1:, :]
    gb[:-1, :] |= diff_y
    gb[1:, :] |= diff_y

    diff_x = labels[:, :-1] != labels[:, 1:]
    gb[:, :-1] |= diff_x
    gb[:, 1:] |= diff_x

    return gb


def label_to_color(labels: np.ndarray, zero_as_background=False) -> np.ndarray:
    """
    把 label 图转成 RGB 彩色图。
    使用固定随机种子，保证每次颜色一致。
    """
    labels = labels.astype(np.int64)
    h, w = labels.shape

    unique_labels = np.unique(labels)

    rng = np.random.default_rng(2026)

    color_map = {}

    for lab in unique_labels:
        lab_int = int(lab)

        if zero_as_background and lab_int == 0:
            color_map[lab_int] = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        else:
            # 稍微调亮，避免颜色太暗
            color = rng.random(3) * 0.65 + 0.25
            color_map[lab_int] = color.astype(np.float32)

    rgb = np.zeros((h, w, 3), dtype=np.float32)

    for lab in unique_labels:
        rgb[labels == lab] = color_map[int(lab)]

    return rgb


def overlay_boundary(rgb: np.ndarray, gb_mask: np.ndarray, boundary_color=(0, 0, 0)) -> np.ndarray:
    """
    在彩色 label 图上叠加黑色晶界。
    """
    out = rgb.copy()
    out[gb_mask] = np.array(boundary_color, dtype=np.float32)
    return out


def save_image(img, path, title=None, dpi=300):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(img)
    if title:
        ax.set_title(title)
    ax.axis("off")
    plt.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def save_gray(mask, path, title=None, dpi=300):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(mask, cmap="gray")
    if title:
        ax.set_title(title)
    ax.axis("off")
    plt.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# =========================================================
# 主程序
# =========================================================

def main():
    labels_path = Path(LABELS_NPY)
    out_dir = Path(OUT_DIR)
    ensure_dir(out_dir)

    if not labels_path.exists():
        raise FileNotFoundError(f"找不到 labels.npy: {labels_path}")

    labels = np.load(labels_path)

    if labels.ndim != 2:
        raise ValueError(f"labels.npy 必须是二维数组，当前 shape={labels.shape}")

    labels = labels.astype(np.int64)

    h, w = labels.shape
    unique_labels = np.unique(labels)
    n_labels = len(unique_labels)

    print("=" * 80)
    print("[INFO] labels path:", labels_path)
    print("[INFO] shape:", labels.shape)
    print("[INFO] dtype:", labels.dtype)
    print("[INFO] min label:", int(labels.min()))
    print("[INFO] max label:", int(labels.max()))
    print("[INFO] unique label count:", n_labels)
    print("[INFO] output dir:", out_dir)
    print("=" * 80)

    # 1. 彩色 label 图
    rgb = label_to_color(labels, zero_as_background=ZERO_AS_BACKGROUND)

    # 2. 晶界
    gb_mask = compute_gb_mask(labels)

    # 3. 彩色 + 黑色晶界
    rgb_with_boundary = overlay_boundary(rgb, gb_mask, boundary_color=(0, 0, 0))

    # 4. 保存
    color_path = out_dir / "labels_color.png"
    boundary_path = out_dir / "labels_boundary_mask.png"
    overlay_path = out_dir / "labels_color_with_black_boundary.png"

    save_image(rgb, color_path, title="Labels color", dpi=DPI)
    save_gray(gb_mask.astype(np.uint8), boundary_path, title="Grain boundary mask", dpi=DPI)
    save_image(rgb_with_boundary, overlay_path, title="Labels with black boundary", dpi=DPI)

    print("[DONE] saved:")
    print(" ", color_path)
    print(" ", boundary_path)
    print(" ", overlay_path)

    if SHOW_FIG:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        axes[0].imshow(rgb)
        axes[0].set_title("Labels color")
        axes[0].axis("off")

        axes[1].imshow(gb_mask, cmap="gray")
        axes[1].set_title("Boundary mask")
        axes[1].axis("off")

        axes[2].imshow(rgb_with_boundary)
        axes[2].set_title("Labels + black boundary")
        axes[2].axis("off")

        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()