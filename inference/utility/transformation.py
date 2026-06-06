from torchvision import transforms
import inference.utility.settings as globals


#训练增强方式

def inference_transforms(target_resolution:int=globals.TARGET_RESOLUTION)->transforms.Compose:
    image_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),# Convert image to grayscale
        transforms.Resize((target_resolution,target_resolution)),#Resize the image to 256x256 pixels
    ])
    return image_transform

def training_transforms(TARGET_RESOLUTION:int=256, prob_flip=0.5)->dict:
    # 调整大小
    transforms.Resize((TARGET_RESOLUTION, TARGET_RESOLUTION)),

    # 水平翻转
    horizontal_flip = transforms.Compose([
        transforms.Resize((TARGET_RESOLUTION, TARGET_RESOLUTION)),
        transforms.RandomHorizontalFlip(prob_flip),
    ])

    # 垂直翻转
    vertical_flip = transforms.Compose([
        transforms.Resize((TARGET_RESOLUTION, TARGET_RESOLUTION)),
        transforms.RandomVerticalFlip(prob_flip),
    ])

    # 随机旋转
    rotation = transforms.Compose([
        transforms.Resize((TARGET_RESOLUTION, TARGET_RESOLUTION)),
        transforms.RandomRotation(degrees=15),
    ])

    # 亮度/对比度扰动
    brightness_contrast = transforms.Compose([
        transforms.Resize((TARGET_RESOLUTION, TARGET_RESOLUTION)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
    ])

    # 随机裁剪 + resize 回目标大小
    random_crop = transforms.Compose([
        transforms.RandomResizedCrop(TARGET_RESOLUTION, scale=(0.8, 1.0)),
    ])

    no_transform = transforms.Compose([
        transforms.Resize((TARGET_RESOLUTION, TARGET_RESOLUTION)),
    ])

    return {
        "horizontal_flip": horizontal_flip,
        "vertical_flip": vertical_flip,
        "rotation": rotation,
        "brightness_contrast": brightness_contrast,
        "random_crop": random_crop,
        "no_transform": no_transform
    }
