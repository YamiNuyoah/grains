"""
Unet Architecture written in PyTorch
Refactored to align with modular design and logits-only output (no in-model sigmoid)
"""

__author__ = "Matthew Patrick, Lauren Grae, Rosnel Leyva-Cortes (refactored)"

import torch
from torch import nn
from pathlib import Path
from typing import Tuple
from inference.utility.settings import DEVICE_COMPUTE_PLATFORM, LEARNING_RATE
import torchvision.transforms.functional as TF
import torch.nn.functional as F



# -----------------------------
# 3x3 Double Convolution block
# -----------------------------
class DropBlock2D(nn.Module):
    def __init__(self, block_size: int = 5, drop_prob: float = 0.1):
        super().__init__()
        self.block_size = block_size
        self.drop_prob = drop_prob

    def forward(self, x):
        if not self.training or self.drop_prob == 0.0:
            return x
        gamma = self.drop_prob / (self.block_size ** 2)
        mask = (torch.rand(x.shape[0], *x.shape[2:], device=x.device) < gamma).float()
        mask = F.max_pool2d(mask.unsqueeze(1), kernel_size=self.block_size, stride=1, padding=self.block_size // 2)
        mask = 1 - mask.squeeze(1)
        mask = mask.unsqueeze(1).expand_as(x)
        return x * mask * (mask.numel() / mask.sum())

class DoubleConvolution(nn.Module):
    """
    Two consecutive 3x3 Conv layers each followed by ReLU.
    Preserves spatial size with padding=1.
    """
    def __init__(self, in_channels: int, out_channels: int, block_size: int = 5, drop_prob: float = 0.1):
        super().__init__()
        self.first = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.act1 = nn.ReLU(inplace=True)
        self.dropblock1 = DropBlock2D(block_size=block_size, drop_prob=drop_prob)

        self.second = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.act2 = nn.ReLU(inplace=True)
        self.dropblock2 = DropBlock2D(block_size=block_size, drop_prob=drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.first(x)
        x = self.bn1(x)
        x = self.act1(x)
        x = self.dropblock1(x)

        x = self.second(x)
        x = self.bn2(x)
        x = self.act2(x)
        x = self.dropblock2(x)
        return x


# -----------------------------
# Down-sample block (maxpool)
# -----------------------------
class DownSample(nn.Module):
    """
    2x2 max pooling for spatial down-sampling.
    """
    def __init__(self):
        super().__init__()
        self.pool = nn.MaxPool2d(kernel_size=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(x)


# -----------------------------
# Up-sample block (transposed conv)
# -----------------------------
class UpSample(nn.Module):
    """
    2x2 transposed convolution for spatial up-sampling.
    """
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(x)


# -----------------------------
# Crop and concat for skip path
# -----------------------------
class CropAndConcat(nn.Module):
    """
    Center-crop the contracting feature to match current feature size,
    then concatenate along the channel dimension.
    """
    def forward(self, x: torch.Tensor, contracting_x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[2], x.shape[3]
        contracting_x = TF.center_crop(contracting_x, output_size=[h, w])
        return torch.cat([x, contracting_x], dim=1)


# -----------------------------
# U-Net
# -----------------------------
class UNet(nn.Module):
    """
    U-Net with modular blocks:
      - Contracting path: DoubleConv + MaxPool
      - Bottleneck: DoubleConv + Dropout
      - Expansive path: UpSample + CropAndConcat + DoubleConv
      - Final: 1x1 Conv to produce logits

    Notes:
      - Outputs logits (no sigmoid in model). Apply torch.sigmoid in loss/metrics.
      - Default in_channels=3 for grayscale; adjust as needed.
    """
    def __init__(self, in_channels: int = 1, out_channels: int = 1, dropout_p: float = 0.5):
        super().__init__()
        down_conv_sizes = [(in_channels, 64), (64, 128), (128, 256), (256, 512)]
        self.down_conv = nn.ModuleList([DoubleConvolution(i, o) for i, o in down_conv_sizes])
        self.down_sample = nn.ModuleList([DownSample() for _ in range(len(down_conv_sizes))])

        self.middle_conv = DoubleConvolution(512, 1024)
        self.dropout = nn.Dropout(p=dropout_p)

        upsample_sizes = [(1024, 512), (512, 256), (256, 128), (128, 64)]
        self.up_sample = nn.ModuleList([UpSample(i, o) for i, o in upsample_sizes])

        up_conv_sizes = [(1024, 512), (512, 256), (256, 128), (128, 64)]
        self.up_conv = nn.ModuleList([DoubleConvolution(i, o) for i, o in up_conv_sizes])

        self.concat = nn.ModuleList([CropAndConcat() for _ in range(len(up_conv_sizes))])

        self.final_conv = nn.Conv2d(64, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pass_through = []

        for i in range(len(self.down_conv)):
            x = self.down_conv[i](x)
            pass_through.append(x)
            x = self.down_sample[i](x)

        x = self.middle_conv(x)
        x = self.dropout(x)

        for i in range(len(self.up_conv)):
            x = self.up_sample[i](x)
            contracting_x = pass_through[-(i + 1)]
            x = self.concat[i](x, contracting_x)
            x = self.up_conv[i](x)

        out = self.final_conv(x)
        return out

# -----------------------------
# Utilities: load/init training
# -----------------------------
def load_model_weights(model_path: str | Path | UNet,
                       device: str = DEVICE_COMPUTE_PLATFORM,
                       in_channels: int = 1,
                       num_class: int = 1) -> UNet:
    """
    Load a UNet model or state_dict. Returns model set to eval mode.
    """
    if isinstance(model_path, UNet):
        model = model_path
    else:
        model = UNet(in_channels=in_channels, out_channels=num_class)
        if isinstance(model_path, (str, Path)):
            try:
                checkpoint = torch.load(model_path, map_location=device)
                if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                    model.load_state_dict(checkpoint["model_state_dict"], strict=False)
                else:
                    model.load_state_dict(checkpoint)
                print(f"✅ model loaded from: {model_path}")
            except Exception as e:
                print(f"⚠️ 无法加载提供的 state_dict: {e}")

    model.to(device)
    model.eval()
    return model


def initialize_model_training(
        pretrained_weights: str | Path | UNet | None,
        in_channels: int = 1,
        num_class: int = 1
) -> Tuple[UNet, torch.optim.Optimizer]:
    """
    Initialize UNet and optimizer for training.
    """
    if pretrained_weights:
        unet_model = load_model_weights(pretrained_weights,
                                        device=DEVICE_COMPUTE_PLATFORM,
                                        in_channels=in_channels,
                                        num_class=num_class)
        # switch to train after load
        unet_model.train(True)
    else:
        unet_model = UNet(in_channels=in_channels, out_channels=num_class)
        unet_model.to(DEVICE_COMPUTE_PLATFORM)

    print(f"Compute platform is: {DEVICE_COMPUTE_PLATFORM}")

    optimizer = torch.optim.Adam(unet_model.parameters(), lr=LEARNING_RATE)
    return unet_model, optimizer
