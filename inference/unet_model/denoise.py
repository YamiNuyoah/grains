import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np

# 通道注意力模块
class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super(SEBlock, self).__init__()
        self.fc1 = nn.Linear(channels, channels // reduction)
        self.fc2 = nn.Linear(channels // reduction, channels)

    def forward(self, x):
        b, c, _, _ = x.size()
        y = F.adaptive_avg_pool2d(x, 1).view(b, c)
        y = F.relu(self.fc1(y))
        y = torch.sigmoid(self.fc2(y)).view(b, c, 1, 1)
        return x * y

# 残差块 + 注意力
class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
        self.se = SEBlock(channels)

    def forward(self, x):
        residual = x
        out = F.leaky_relu(self.bn1(self.conv1(x)), negative_slope=0.2)
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        return F.leaky_relu(out + residual, negative_slope=0.2)

# 去噪网络主体
class DenoiseNet(nn.Module):
    def __init__(self, in_channels=1, base_channels=32, num_blocks=4):
        super(DenoiseNet, self).__init__()
        self.conv_in = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1)
        self.blocks = nn.Sequential(*[ResidualBlock(base_channels) for _ in range(num_blocks)])
        self.conv_out = nn.Conv2d(base_channels, in_channels, kernel_size=3, padding=1)

    def forward(self, x):
        out = F.leaky_relu(self.conv_in(x), negative_slope=0.2)
        out = self.blocks(out)
        out = self.conv_out(out)  # ⚠️ 不做 sigmoid，保留动态范围
        return out

# 推理前预处理 + 去噪
def preprocess_and_denoise(image_path, denoise_model, device, alpha=0.2):
    # 读取灰度图
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"Failed to read image: {image_path}")

    img_eq = img.astype(np.float32)

    # 中值滤波去除小噪点
    img_med = cv2.GaussianBlur(img_eq, (3, 3), sigmaX=0.5)

    # 转为张量送入去噪网络
    tensor = torch.from_numpy(img_med).float().unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        clean = denoise_model(tensor).squeeze().cpu().numpy()
        clean = np.clip(clean, img.min(), img.max())

    # 融合原图，防止过度平滑
    fused = alpha * clean + (1 - alpha) * img_eq
    return fused.astype(np.float32)
