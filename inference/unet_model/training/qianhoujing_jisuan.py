import os
import numpy as np
import torch
from PIL import Image

def compute_class_balance(label_dir: str):
    """
    自动统计标签文件夹中的前景比例，并返回 pos_weight 和 alpha
    前景定义为黑色像素 (0)，背景定义为白色像素 (255)
    """
    total_pixels = 0
    foreground_pixels = 0

    for fname in os.listdir(label_dir):
        if fname.endswith(('.png', '.jpg', '.bmp', '.tif')):
            path = os.path.join(label_dir, fname)
            label = np.array(Image.open(path).convert("L"))  # 灰度读取
            fg_pixels = (label == 0).sum()
            ratio = fg_pixels / (label.size + 1e-6)
            total_pixels += label.size
            # 黑色线条作为前景
            foreground_pixels += (label == 0).sum()

    background_pixels = total_pixels - foreground_pixels
    foreground_ratio = foreground_pixels / (total_pixels + 1e-6)
    pos_weight_value = background_pixels / (foreground_pixels + 1e-6)
    alpha_value = foreground_ratio  # 前景比例直接作为 alpha

    print(f"总像素数: {total_pixels}")
    print(f"前景像素数(黑线): {foreground_pixels}")
    print(f"前景比例: {foreground_ratio:.4f}")
    print(f"pos_weight = {pos_weight_value:.4f}")
    print(f"alpha = {alpha_value:.4f}")

    # 返回 pos_weight (Tensor) 和 alpha (float)
    return torch.tensor([pos_weight_value], dtype=torch.float32), alpha_value


def compute_pos_weight(label_dir: str):
    """
    单独返回 pos_weight，方便 BCEWithLogitsLoss 使用
    """
    pos_weight, _ = compute_class_balance(label_dir)
    return pos_weight
