'''
Training process for Unet model
'''

import tqdm
import matplotlib.pyplot as plt
from inference.utility.settings import *
import torch.nn.functional as F
from pathlib import Path
from configparser import ConfigParser
from qianhoujing_jisuan import compute_class_balance
import tensorflow as tf
from tensorflow.keras import backend as K

init_training()

best_val_dice = 0.0
MIN_DELTA = 1e-4

config = ConfigParser()
config.read("D:/code/grains/MyUnetConfig.ini")
label_dir = config.get("PATH", "label_path")
pos_weight, alpha = compute_class_balance(label_dir)

class MeanIoUThresholds(tf.keras.metrics.Metric):
    def __init__(self, num_classes=2, name="mean_iou", **kwargs):
        super().__init__(name=name, **kwargs)
        self.num_classes = num_classes
        self.thresholds = tf.constant([0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95])
        self.mean_iou = tf.keras.metrics.MeanIoU(num_classes=num_classes)

    def update_state(self, y_true, y_pred, sample_weight=None):
        for t in self.thresholds:
            y_pred_thresh = tf.cast(y_pred > t, tf.int32)
            self.mean_iou.update_state(y_true, y_pred_thresh)

    def result(self):
        return self.mean_iou.result()

    def reset_states(self):
        self.mean_iou.reset_states()

def precision(y_true, y_pred):
    y_pred = (torch.sigmoid(y_pred) > 0.5).int()
    y_true = y_true.int()
    tp = (y_true * y_pred).sum().float()
    pp = y_pred.sum().float()
    return tp / (pp + 1e-8)

def recall(y_true, y_pred):
    y_pred = (torch.sigmoid(y_pred) > 0.5).int()
    y_true = y_true.int()
    tp = (y_true * y_pred).sum().float()
    pp = y_true.sum().float()
    return tp / (pp + 1e-8)

def f1_score(y_true, y_pred):
    p = precision(y_true, y_pred)
    r = recall(y_true, y_pred)
    return 2 * p * r / (p + r + 1e-8)

def mean_iou(y_true, y_pred):
    y_pred = (torch.sigmoid(y_pred) > 0.5).int()
    y_true = y_true.int()
    intersection = (y_true & y_pred).sum().float()
    union = (y_true | y_pred).sum().float()
    return (intersection + 1e-8) / (union + 1e-8)

def mean_iou_loss(y_true, y_pred):
    return -mean_iou(y_true, y_pred)

# ---------------- Loss Functions ----------------
class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        targets = targets.float()
        intersection = (probs * targets).sum()
        union = probs.sum() + targets.sum()
        dice = (2. * intersection + self.smooth) / (union + self.smooth)
        return -torch.log(dice)  # 用 -log(dice) 替代 1 - dice，避免梯度过小

class TverskyLoss(nn.Module):
    def __init__(self, alpha=0.7, beta=0.3, smooth=1e-6):
        super(TverskyLoss, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        targets = targets.float()
        tp = (probs * targets).sum()
        fp = (probs * (1 - targets)).sum()
        fn = ((1 - probs) * targets).sum()
        tversky = (tp + self.smooth) / (tp + self.alpha * fn + self.beta * fp + self.smooth)
        return 1 - tversky


class FocalLoss(torch.nn.Module):
    def __init__(self, alpha: float = 0.5, gamma: float = 2.0, momentum: float = 0.9):
        super().__init__()
        # 将 alpha 注册为 buffer，保证保存/加载时跟随模型
        self.register_buffer("alpha", torch.tensor(float(alpha), dtype=torch.float32))
        self.gamma = float(gamma)
        self.momentum = float(momentum)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor):
        # logits: (N, 1, H, W), targets: (N, 1, H, W) 或 (N, H, W)
        targets = targets.float()
        if targets.ndim == logits.ndim and targets.size(1) != logits.size(1):
            # 如果 targets 是 (N, C, H, W) 但 C 不等于 logits 的 C，进行 squeeze
            targets = targets[:, 0, ...]
        if targets.ndim == logits.ndim - 1:
            # 对齐维度到 (N, 1, H, W)
            targets = targets.unsqueeze(1)

        # 计算 BCE 基础项
        bce = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, targets, reduction="none"
        )
        # p_t = sigmoid(logits) 与目标匹配的概率
        prob = torch.sigmoid(logits)
        p_t = prob * targets + (1 - prob) * (1 - targets)

        # 动态更新 alpha（基于前景比例），用动量平滑
        fg_ratio = targets.mean().item()  # 前景比例 ∈ [0,1]
        new_alpha = self.momentum * self.alpha + (1.0 - self.momentum) * (1.0 - fg_ratio)
        # 就地更新 buffer，避免创建新张量丢失设备信息
        self.alpha.data = torch.clamp(new_alpha, 0.0, 1.0)

        # Focal scaling
        focal_weight = (1.0 - p_t) ** self.gamma
        loss = (self.alpha * focal_weight * bce).mean()
        return loss


class BCEDiceLoss(nn.Module):
    def __init__(self, pos_weight=None, lambda_bce=1.0, lambda_dice=1.0):
        super(BCEDiceLoss, self).__init__()
        if pos_weight is not None:
            self.register_buffer("pos_weight", pos_weight)
        else:
            self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
        self.lambda_bce = lambda_bce
        self.lambda_dice = lambda_dice

    def forward(self, logits, targets):
        targets = targets.float()
        if self.pos_weight is not None:
            lbce = F.binary_cross_entropy_with_logits(
                logits, targets, pos_weight=self.pos_weight.to(logits.device)
            )
        else:
            lbce = F.binary_cross_entropy_with_logits(logits, targets)
        ldice = self.dice(logits, targets)
        loss = self.lambda_bce * lbce + self.lambda_dice * ldice
        return loss

# BCE+Dice+Tversky+Focal
class CompositeLoss(nn.Module):
    def __init__(self, alpha, pos_weight=None, gamma=2.0,
                 lambda_bce=1.0, lambda_dice=0.7,
                 lambda_tversky=0.7, lambda_focal=0.5,
                 focal_momentum=0.9):
        super(CompositeLoss, self).__init__()

        if pos_weight is not None:
            self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        else:
            self.bce = nn.BCEWithLogitsLoss()

        self.dice = DiceLoss()
        self.tversky = TverskyLoss(alpha=0.7, beta=0.3)
        self.focal = FocalLoss(alpha=alpha, gamma=gamma, momentum=focal_momentum)

        self.lambda_bce = lambda_bce
        self.lambda_dice = lambda_dice
        self.lambda_tversky = lambda_tversky
        self.lambda_focal = lambda_focal

    def forward(self, logits, targets):
        targets = targets.float()
        lbce = self.bce(logits, targets)
        ldice = self.dice(logits, targets)
        ltvr = self.tversky(logits, targets)
        lfoc = self.focal(logits, targets)

        loss = (self.lambda_bce * lbce +
                self.lambda_dice * ldice +
                self.lambda_tversky * ltvr +
                self.lambda_focal * lfoc)

        return loss

def save_prediction_sample(model, dataloader, device, epoch, base_dir="output/training"):
    model.eval()
    existing = [d for d in os.listdir(base_dir) if d.endswith("_training")]
    if not existing:
        folder_name = "0001_training"
        new_dir = os.path.join(base_dir, folder_name)
        os.makedirs(new_dir, exist_ok=True)
    else:
        latest = sorted(existing)[-1]
        new_dir = os.path.join(base_dir, latest)

    pred_dir = os.path.join(new_dir, "predictions")
    os.makedirs(pred_dir, exist_ok=True)

    images, labels, names = next(iter(dataloader))
    images, labels = images.to(device), labels.to(device)

    with torch.no_grad():
        logits = model(images)
        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).float()

    for i in range(min(3, images.size(0))):
        fig, axs = plt.subplots(1, 3, figsize=(12, 4))

        img_np = images[i].cpu().permute(1, 2, 0).numpy()
        axs[0].imshow(img_np)
        axs[0].set_title("Input")

        label_np = labels[i].cpu().squeeze().numpy()
        axs[1].imshow(label_np, cmap="gray")
        axs[1].set_title("Ground Truth")

        pred_np = preds[i].cpu().squeeze().numpy()
        axs[2].imshow(pred_np, cmap="gray")
        axs[2].set_title("Prediction")

        for ax in axs: ax.axis("off")
        plt.tight_layout()
        plt.savefig(os.path.join(pred_dir, f"epoch{epoch + 1}_sample{i}.png"))
        plt.close(fig)

    model.train(True)

def training_step(batch_images, batch_labels, model, loss_fn, optimizer, device=DEVICE_COMPUTE_PLATFORM):
    model.train(True)
    optimizer.zero_grad()
    batch_images = batch_images.to(device)
    batch_labels = batch_labels.to(device)
    outputs = model.forward(batch_images)
    loss = loss_fn(outputs, batch_labels)
    loss.backward()
    optimizer.step()
    return loss, outputs


def validation_step(batch_images, batch_labels, model, loss_fn, device=DEVICE_COMPUTE_PLATFORM):
    model.eval()
    with torch.no_grad():
        batch_images = batch_images.to(device)
        batch_labels = batch_labels.to(device)
        outputs = model.forward(batch_images)
        loss = loss_fn(outputs, batch_labels)
        probs = torch.sigmoid(outputs)
        preds = (probs > 0.5).float()
        dice = dice_coefficient(preds, batch_labels)
        return loss, outputs, dice


def dice_coefficient(preds, targets, threshold=0.5, smooth=1.0):
    preds = (preds > threshold).float()
    num = 2 * (preds * targets).sum() + smooth
    den = preds.sum() + targets.sum() + smooth
    return num / den


def save_checkpoint(model, optimizer, epoch, train_loss, val_loss, val_dice, path):
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'train_loss': train_loss,
        'val_loss': val_loss,
        'val_dice': val_dice
    }, path)
    print(f"✅ Checkpoint 已保存到 {path}")


def epoch(model, train_dataloader, val_dataloader, loss_fn, optimizer, device, epoch):
    model.train(True)
    tqdm_train_dataloader = tqdm.tqdm(train_dataloader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS} - Training")
    train_losses = []
    val_losses = []
    val_dices, val_precisions, val_recalls, val_f1s, val_ious = [], [], [], [], []

    for images, labels, names in tqdm_train_dataloader:
        loss, outputs = training_step(images, labels, model, loss_fn, optimizer, device)
        train_losses.append(loss.item())

    tqdm_val_dataloader = tqdm.tqdm(val_dataloader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS} - Validation")
    with torch.no_grad():
        for images, labels, names in tqdm_val_dataloader:
            images, labels = images.to(device), labels.to(device)
            loss, validation_outputs, dice = validation_step(images, labels, model, loss_fn, device)
            val_losses.append(loss.item())
            val_dices.append(dice.item())

            val_precisions.append(precision(labels, validation_outputs).item())
            val_recalls.append(recall(labels, validation_outputs).item())
            val_f1s.append(f1_score(labels, validation_outputs).item())
            val_ious.append(mean_iou(labels, validation_outputs).item())

    train_loss = sum(train_losses) / len(train_losses)
    val_loss = sum(val_losses) / len(val_losses)
    val_dice = sum(val_dices) / len(val_dices)
    val_precision = sum(val_precisions) / len(val_precisions)
    val_recall = sum(val_recalls) / len(val_recalls)
    val_f1 = sum(val_f1s) / len(val_f1s)
    val_iou = sum(val_ious) / len(val_ious)

    if (epoch + 1) % SAVING_RATE == 0:
        ckpt_path = Path(MODEL_PARAMS).with_suffix("")
        save_checkpoint(model, optimizer, epoch+1, train_loss, val_loss, val_dice,
                        f"{ckpt_path}_epoch{epoch+1}.pth")

    if (epoch + 1) % 5 == 0:
        save_prediction_sample(model, val_dataloader, device, epoch,
                               base_dir="D:/code/grains/output/training")

    global best_val_dice
    if val_dice > best_val_dice + MIN_DELTA:
        best_val_dice = val_dice
        save_checkpoint(model, optimizer, epoch+1, train_loss, val_loss, val_dice,
                        "D:/code/grains/checkpoints/best.pth")
        print(f"✅ 新最佳模型已保存（epoch {epoch+1}, val_dice={val_dice:.4f}）")

    return train_loss, val_loss, val_dice, val_precision, val_recall, val_f1, val_iou
