# -*- coding: utf-8 -*-
"""
make_cnn_pipeline_assets.py

用途：
    从一张金相图像生成用于论文“图2-2 卷积神经网络基本结构示意图”的真实示意素材。
    这些素材不是随机彩色方框，而是由输入图经过典型卷积核、ReLU 和池化操作得到的中间结果。

运行方式：
    直接在 PyCharm 中右键运行本脚本，然后按提示输入：
        1）输入图像路径
        2）输出文件夹路径

依赖：
    pip install opencv-python numpy pillow

说明：
    本脚本用于第二章 CNN 原理图展示，不依赖训练好的 U-Net 权重。
    如果需要“真实 U-Net 某层激活图”，需要另外写 PyTorch forward hook 版本。
"""

import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


# -----------------------------
# 基础 IO：支持中文路径
# -----------------------------
def read_image_unicode(path: str, flags=cv2.IMREAD_GRAYSCALE):
    path = str(path).strip().strip('"').strip("'")
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        raise FileNotFoundError(f"无法读取文件：{path}")
    img = cv2.imdecode(data, flags)
    if img is None:
        raise RuntimeError(f"图像解码失败：{path}")
    return img


def save_image_unicode(path: str, img: np.ndarray):
    path = str(path)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    ext = Path(path).suffix.lower()
    if ext == "":
        ext = ".png"
        path = path + ext
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise RuntimeError(f"图像编码失败：{path}")
    buf.tofile(path)


# -----------------------------
# 图像处理工具
# -----------------------------
def to_float01(gray: np.ndarray) -> np.ndarray:
    gray = gray.astype(np.float32)
    if gray.max() > 1.0:
        gray = gray / 255.0
    return np.clip(gray, 0.0, 1.0)


def normalize_to_u8(x: np.ndarray, percentile=(1, 99)) -> np.ndarray:
    """将任意 float 图归一化为 0-255，用于显示。"""
    x = x.astype(np.float32)
    finite = np.isfinite(x)
    if not np.any(finite):
        return np.zeros_like(x, dtype=np.uint8)
    vals = x[finite]
    lo, hi = np.percentile(vals, percentile)
    if hi <= lo + 1e-8:
        return np.zeros_like(x, dtype=np.uint8)
    y = (x - lo) / (hi - lo)
    y = np.clip(y, 0.0, 1.0)
    return (y * 255).astype(np.uint8)


def normalize_signed_to_u8(x: np.ndarray, percentile=99) -> np.ndarray:
    """有正负的卷积响应：0 映射为中灰，正负响应分别映射到亮/暗。"""
    x = x.astype(np.float32)
    m = np.percentile(np.abs(x), percentile)
    if m < 1e-8:
        return np.full_like(x, 128, dtype=np.uint8)
    y = x / m
    y = np.clip(y, -1.0, 1.0)
    y = (y * 0.5 + 0.5) * 255
    return y.astype(np.uint8)


def square_resize_pad(gray_or_rgb: np.ndarray, size: int = 320, bg=255) -> np.ndarray:
    """
    保持原图比例，将内容放入正方形画布，再缩放到 size x size。
    这样不会把原本应该是正方形或接近正方形的内容拉伸成长方形。
    """
    img = gray_or_rgb
    if img.ndim == 2:
        h, w = img.shape
        canvas = np.full((max(h, w), max(h, w)), bg, dtype=img.dtype)
        y0 = (canvas.shape[0] - h) // 2
        x0 = (canvas.shape[1] - w) // 2
        canvas[y0:y0 + h, x0:x0 + w] = img
        return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)
    else:
        h, w = img.shape[:2]
        canvas = np.full((max(h, w), max(h, w), img.shape[2]), bg, dtype=img.dtype)
        y0 = (canvas.shape[0] - h) // 2
        x0 = (canvas.shape[1] - w) // 2
        canvas[y0:y0 + h, x0:x0 + w] = img
        return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)


def max_pool2d(x: np.ndarray, k: int = 2) -> np.ndarray:
    """简单 2D max pooling，输入 H x W，输出约 H/k x W/k。"""
    h, w = x.shape[:2]
    h2 = (h // k) * k
    w2 = (w // k) * k
    x = x[:h2, :w2]
    x = x.reshape(h2 // k, k, w2 // k, k)
    return x.max(axis=(1, 3))


def make_grid(images, cols=3, cell=150, gap=10, bg=255, border_color=(0, 56, 120)) -> np.ndarray:
    """把多张特征图拼成网格。每个 cell 都保持正方形显示。"""
    imgs = []
    for img in images:
        if img.ndim == 2:
            img3 = cv2.cvtColor(square_resize_pad(img, cell, bg=bg), cv2.COLOR_GRAY2BGR)
        else:
            img3 = square_resize_pad(img, cell, bg=bg)
        cv2.rectangle(img3, (0, 0), (cell - 1, cell - 1), border_color, 2)
        imgs.append(img3)

    rows = int(np.ceil(len(imgs) / cols))
    H = rows * cell + (rows - 1) * gap
    W = cols * cell + (cols - 1) * gap
    canvas = np.full((H, W, 3), bg, dtype=np.uint8)

    for idx, img in enumerate(imgs):
        r = idx // cols
        c = idx % cols
        y = r * (cell + gap)
        x = c * (cell + gap)
        canvas[y:y + cell, x:x + cell] = img

    return canvas


# -----------------------------
# 生成由输入图得到的 CNN 示意中间结果
# -----------------------------
def build_demo_features(gray: np.ndarray):
    """
    用典型卷积核生成示意性中间结果：
    Conv：高通、Sobel、Laplacian、黑帽等响应；
    ReLU：保留正响应；
    Pooling：最大池化降采样。
    """
    img = to_float01(gray)
    img_u8 = (img * 255).astype(np.uint8)

    blur = cv2.GaussianBlur(img, (0, 0), sigmaX=1.2)
    highpass = img - blur
    sobel_x = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    lap = cv2.Laplacian(img, cv2.CV_32F, ksize=3)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    blackhat = cv2.morphologyEx(img_u8, cv2.MORPH_BLACKHAT, kernel).astype(np.float32) / 255.0

    sharpen = np.clip(img + 0.8 * highpass, 0.0, 1.0)
    sharpen_res = sharpen - img

    conv1_raw = [highpass, sobel_x, sobel_y, lap, blackhat - blackhat.mean(), sharpen_res]
    conv1_display = [normalize_signed_to_u8(f) for f in conv1_raw]

    relu1 = [np.maximum(f, 0.0) for f in conv1_raw]
    relu1_display = [normalize_to_u8(f) for f in relu1]

    pool1 = [max_pool2d(f, k=2) for f in relu1]
    pool1_display = [normalize_to_u8(f) for f in pool1]

    # 第二层示意：把上一层池化后的平均响应继续做卷积。
    base2 = np.mean(np.stack(pool1, axis=0), axis=0).astype(np.float32)
    base2 = normalize_to_u8(base2).astype(np.float32) / 255.0
    blur2 = cv2.GaussianBlur(base2, (0, 0), sigmaX=1.0)
    highpass2 = base2 - blur2
    sobel2x = cv2.Sobel(base2, cv2.CV_32F, 1, 0, ksize=3)
    sobel2y = cv2.Sobel(base2, cv2.CV_32F, 0, 1, ksize=3)
    lap2 = cv2.Laplacian(base2, cv2.CV_32F, ksize=3)
    edge2 = np.sqrt(sobel2x ** 2 + sobel2y ** 2)
    conv2_raw = [highpass2, sobel2x, sobel2y, lap2, edge2 - edge2.mean(), base2 - base2.mean()]
    conv2_display = [normalize_signed_to_u8(f) for f in conv2_raw]

    relu2 = [np.maximum(f, 0.0) for f in conv2_raw]
    relu2_display = [normalize_to_u8(f) for f in relu2]

    pool2 = [max_pool2d(f, k=2) for f in relu2]
    pool2_display = [normalize_to_u8(f) for f in pool2]

    return {
        "input_square": square_resize_pad(img_u8, size=320, bg=255),
        "conv1_grid": make_grid(conv1_display, cols=3, cell=120, gap=8),
        "relu1_grid": make_grid(relu1_display, cols=3, cell=120, gap=8),
        "pool1_grid": make_grid(pool1_display, cols=3, cell=120, gap=8),
        "conv2_grid": make_grid(conv2_display, cols=3, cell=120, gap=8),
        "relu2_grid": make_grid(relu2_display, cols=3, cell=120, gap=8),
        "pool2_grid": make_grid(pool2_display, cols=3, cell=120, gap=8),
        "conv1_single": square_resize_pad(normalize_signed_to_u8(np.sqrt(sobel_x ** 2 + sobel_y ** 2)), 320, bg=255),
        "relu1_single": square_resize_pad(normalize_to_u8(np.maximum(lap, 0.0)), 320, bg=255),
        "pool1_single": square_resize_pad(normalize_to_u8(max_pool2d(np.maximum(lap, 0.0), k=2)), 320, bg=255),
        "conv2_single": square_resize_pad(normalize_signed_to_u8(edge2 - edge2.mean()), 320, bg=255),
        "relu2_single": square_resize_pad(normalize_to_u8(np.maximum(edge2 - edge2.mean(), 0.0)), 320, bg=255),
        "pool2_single": square_resize_pad(normalize_to_u8(max_pool2d(np.maximum(edge2 - edge2.mean(), 0.0), k=2)), 320, bg=255),
    }


# -----------------------------
# 画中文文字和最终图 2-2
# -----------------------------
def find_chinese_font(size: int):
    candidates = [
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\simsun.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for p in candidates:
        if os.path.exists(p):
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def draw_center_text(draw, xy, text, font, fill=(0, 35, 90), spacing=4):
    x, y, w, h = xy
    lines = str(text).split("\n")
    line_boxes = [draw.textbbox((0, 0), line, font=font) for line in lines]
    line_heights = [b[3] - b[1] for b in line_boxes]
    total_h = sum(line_heights) + spacing * (len(lines) - 1)
    yy = y + (h - total_h) / 2
    for line, box, lh in zip(lines, line_boxes, line_heights):
        tw = box[2] - box[0]
        draw.text((x + (w - tw) / 2, yy), line, font=font, fill=fill)
        yy += lh + spacing


def pil_paste_square(canvas: Image.Image, img_bgr_or_gray: np.ndarray, box):
    x, y, size = box
    if img_bgr_or_gray.ndim == 2:
        pil = Image.fromarray(img_bgr_or_gray).convert("RGB")
    else:
        pil = Image.fromarray(cv2.cvtColor(img_bgr_or_gray, cv2.COLOR_BGR2RGB)).convert("RGB")
    pil = pil.resize((size, size), Image.Resampling.LANCZOS)
    canvas.paste(pil, (int(x), int(y)))


def make_fc_image(width=110, height=210):
    img = Image.new("RGB", (width, height), "white")
    d = ImageDraw.Draw(img)
    blue = (0, 63, 135)
    light = (226, 238, 252)
    xs = width // 2
    ys = np.linspace(18, height - 18, 6).astype(int)
    for y in ys:
        d.ellipse((xs - 10, y - 10, xs + 10, y + 10), outline=blue, width=2, fill=light)
    # 简单连线，避免太乱
    for y in ys[::2]:
        d.line((xs + 10, y, width - 8, height // 2), fill=(120, 120, 120), width=1)
    return np.array(img)


def make_output_panel(width=145, height=210):
    img = Image.new("RGB", (width, height), "white")
    d = ImageDraw.Draw(img)
    blue = (0, 63, 135)
    font = find_chinese_font(24)
    d.rounded_rectangle((4, 4, width - 4, height - 4), radius=10, outline=blue, width=2)
    items = ["类别1", "类别2", "…", "类别N"]
    y_positions = [28, 78, 122, 166]
    for text, y in zip(items, y_positions):
        if text != "…":
            d.rounded_rectangle((18, y - 14, width - 18, y + 18), radius=4, outline=blue, width=1)
        bbox = d.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        d.text(((width - tw) / 2, y - th / 2), text, font=font, fill=(0, 0, 0))
    return np.array(img)


def create_figure_2_2(features: dict, out_path: str):
    W, H = 1900, 1180
    bg = (255, 255, 255)
    blue = (0, 55, 120)
    light_box = (235, 243, 252)
    canvas = Image.new("RGB", (W, H), bg)
    draw = ImageDraw.Draw(canvas)

    font_title = find_chinese_font(44)
    font_header = find_chinese_font(24)
    font_note = find_chinese_font(23)
    font_caption = find_chinese_font(28)

    # 标题
    title = "图2-2 卷积神经网络基本结构示意图"
    tb = draw.textbbox((0, 0), title, font=font_title)
    draw.text(((W - (tb[2] - tb[0])) / 2, 30), title, font=font_title, fill=blue)
    draw.line((40, 60, 420, 60), fill=blue, width=3)
    draw.ellipse((425, 55, 435, 65), fill=blue)
    draw.ellipse((W - 435, 55, W - 425, 65), fill=blue)
    draw.line((W - 420, 60, W - 40, 60), fill=blue, width=3)

    headers = [
        "输入图像", "卷积层\n(Conv)", "激活函数\n(ReLU)", "池化层\n(Pooling)",
        "卷积层\n(Conv)", "激活函数\n(ReLU)", "池化层\n(Pooling)", "全连接层\n(FC)", "输出结果"
    ]
    notes = [
        "", "提取局部特征", "引入非线性", "降维并保留\n主要特征",
        "提取局部特征", "引入非线性", "降维并保留\n主要特征", "整合特征", "分类/预测"
    ]
    imgs = [
        features["input_square"], features["conv1_grid"], features["relu1_grid"], features["pool1_grid"],
        features["conv2_grid"], features["relu2_grid"], features["pool2_grid"], make_fc_image(), make_output_panel()
    ]

    n = len(headers)
    margin = 35
    usable_w = W - 2 * margin
    col_w = usable_w / n
    header_y, header_h = 175, 78
    img_y, img_size = 330, 150
    note_y, note_h = 730, 78

    centers = []
    for i in range(n):
        cx = margin + col_w * (i + 0.5)
        centers.append(cx)
        box_w = min(150, col_w - 18)
        x0 = cx - box_w / 2
        # 顶部标签框
        draw.rounded_rectangle((x0, header_y, x0 + box_w, header_y + header_h), radius=6, fill=blue, outline=blue, width=2)
        draw_center_text(draw, (x0, header_y, box_w, header_h), headers[i], font_header, fill=(255, 255, 255), spacing=1)

        # 图片区域：除 FC 和输出外，全部用正方形缩略图，绝不拉伸
        if i <= 6:
            pil_paste_square(canvas, imgs[i], (cx - img_size / 2, img_y, img_size))
            draw.rectangle((cx - img_size / 2, img_y, cx + img_size / 2, img_y + img_size), outline=blue, width=2)
        elif i == 7:
            fc = Image.fromarray(imgs[i]).resize((115, 220), Image.Resampling.LANCZOS)
            canvas.paste(fc, (int(cx - 57), img_y - 20))
        else:
            op = Image.fromarray(imgs[i]).resize((150, 220), Image.Resampling.LANCZOS)
            canvas.paste(op, (int(cx - 75), img_y - 20))

        # 说明文字框
        if notes[i]:
            note_w = min(160, col_w - 12)
            nx = cx - note_w / 2
            draw.rounded_rectangle((nx, note_y, nx + note_w, note_y + note_h), radius=6, fill=light_box, outline=(160, 180, 205), width=1)
            draw_center_text(draw, (nx, note_y, note_w, note_h), notes[i], font_note, fill=(20, 35, 55), spacing=2)

    # 阶段箭头
    arrow_y = img_y + img_size / 2
    for i in range(n - 1):
        x1 = centers[i] + img_size / 2 + 8
        x2 = centers[i + 1] - img_size / 2 - 8
        if i >= 6:
            x1 = centers[i] + 75
            x2 = centers[i + 1] - 75
        draw.line((x1, arrow_y, x2, arrow_y), fill=blue, width=4)
        draw.polygon([(x2, arrow_y), (x2 - 14, arrow_y - 8), (x2 - 14, arrow_y + 8)], fill=blue)

    # 底部总说明
    cap_box = (330, 935, W - 330, 1015)
    draw.rounded_rectangle(cap_box, radius=8, outline=blue, width=2)
    caption = "卷积神经网络通过卷积、非线性激活和池化操作逐层提取图像特征。"
    draw_center_text(draw, (cap_box[0], cap_box[1], cap_box[2] - cap_box[0], cap_box[3] - cap_box[1]), caption, font_caption, fill=blue)

    out = cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)
    save_image_unicode(out_path, out)


# -----------------------------
# 主程序
# -----------------------------
def main():
    print("=" * 70)
    print("CNN 原理图真实中间结果生成工具")
    print("会生成：输入图、Conv、ReLU、Pooling 等真实中间图，以及一张组合版图2-2。")
    print("=" * 70)

    image_path = input("请输入输入图像路径：").strip().strip('"').strip("'")
    output_dir = input("请输入输出文件夹路径：").strip().strip('"').strip("'")

    if not image_path:
        raise ValueError("输入图像路径不能为空。")
    if not output_dir:
        raise ValueError("输出文件夹路径不能为空。")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    gray = read_image_unicode(image_path, cv2.IMREAD_GRAYSCALE)
    features = build_demo_features(gray)

    # 单独素材：可以直接替换图2-2中各个模块的小图
    file_map = {
        "00_input_square.png": features["input_square"],
        "01_conv1_grid.png": features["conv1_grid"],
        "02_relu1_grid.png": features["relu1_grid"],
        "03_pool1_grid.png": features["pool1_grid"],
        "04_conv2_grid.png": features["conv2_grid"],
        "05_relu2_grid.png": features["relu2_grid"],
        "06_pool2_grid.png": features["pool2_grid"],
        "01_conv1_single.png": features["conv1_single"],
        "02_relu1_single.png": features["relu1_single"],
        "03_pool1_single.png": features["pool1_single"],
        "04_conv2_single.png": features["conv2_single"],
        "05_relu2_single.png": features["relu2_single"],
        "06_pool2_single.png": features["pool2_single"],
        "07_fc_vector.png": make_fc_image(),
        "08_output_panel.png": make_output_panel(),
    }

    for name, img in file_map.items():
        save_image_unicode(str(output_dir / name), img)

    fig_path = output_dir / "figure_2_2_cnn_real_features.png"
    create_figure_2_2(features, str(fig_path))

    print("\n[DONE] 已生成以下素材：")
    for name in file_map:
        print("  -", output_dir / name)
    print("  -", fig_path)
    print("\n建议：")
    print("  1）如果你只想替换图2-2中间的模块小图，可以使用 01~06 的 grid 或 single 图。")
    print("  2）如果你想直接使用整张改进版图2-2，可以插入 figure_2_2_cnn_real_features.png。")
    print("  3）所有应为正方形的内容都采用了等比例缩放+补边，不会被拉伸成长方形。")


if __name__ == "__main__":
    main()
