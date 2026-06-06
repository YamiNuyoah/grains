import numpy as np
import torchvision
import cv2
import torchvision.transforms.functional
# for reading the config file
from inference.utility.settings import *
from inference import utility as fm

# Creating a custom dataset class

INVERT = False


class ImageDataset(torch.utils.data.Dataset):
    def __init__(self, image_dir: str, label_dir: str, vertical_flip=False, horizontal_flip=False,
                 other_transforms=False, **kwargs):
        self.image_dir = image_dir
        self.label_dir = label_dir

        self.image_files = sorted(os.listdir(self.image_dir))
        self.label_files = sorted(os.listdir(self.label_dir))

        if '.Ds_store' in self.label_files:
            self.label_files.remove('.Ds_Store')
        if '.Ds_store' in self.image_files:
            self.image_files.remove('.Ds_Store')

        self.vertical_flip = vertical_flip
        self.horizontal_flip = horizontal_flip
        self.other_transforms = other_transforms
        self.to_tensor = torchvision.transforms.functional.to_tensor
        self.resize = torchvision.transforms.functional.resize

    def __len__(self):
        if len(self.image_files) != len(self.label_files):
            print(len(self.image_files), len(self.label_files))
        return len(self.image_files)


    def __getitem__(self, index):
        image_path = os.path.join(self.image_dir, self.image_files[index])
        label_path = os.path.join(self.label_dir, self.label_files[index])

        # 读取图像并归一化到 [0,1]
        image_tensor = fm.load_image_tensor(image_path).float()
        # 读取标签并归一化到 [0,1]
        label = cv2.imread(label_path, cv2.IMREAD_GRAYSCALE)
        label = (label > 127).astype(np.float32) # 直接二值化成 0/1
        label_tensor = torch.from_numpy(label).unsqueeze(0)

        # 随机数据增强
        if (self.horizontal_flip and bool(AUGMENT_ACTIVE) and np.random.rand() > 0.5):
            image_tensor = torchvision.transforms.functional.hflip(image_tensor)
            label_tensor = torchvision.transforms.functional.hflip(label_tensor)
        if (self.vertical_flip and bool(AUGMENT_ACTIVE) and np.random.rand() > 0.5):
            image_tensor = torchvision.transforms.functional.vflip(image_tensor)
            label_tensor = torchvision.transforms.functional.vflip(label_tensor)

        if self.other_transforms:
            for other_transform in self.other_transforms:
                if isinstance(other_transform, torchvision.transforms.ColorJitter) or \
                        isinstance(other_transform, torchvision.transforms.GaussianBlur):
                    # 颜色增强只对 image
                    image_tensor = other_transform(image_tensor)
                else:
                    # 几何增强同步应用
                    image_tensor = other_transform(image_tensor)
                    label_tensor = other_transform(label_tensor)

        if INVERT:
            label_tensor = 1 - label_tensor

        return image_tensor, label_tensor, self.image_files[index]

    def check_labels(self, num_samples=5):
        """ 随机检查 num_samples 张标签，打印唯一值 """
        import random
        indices = random.sample(range(len(self.label_files)), min(num_samples, len(self.label_files)))
        for idx in indices:
            label_path = os.path.join(self.label_dir, self.label_files[idx])
            label = cv2.imread(label_path, cv2.IMREAD_GRAYSCALE)
            label = label.astype(np.float32) / 255.0
            unique_vals = np.unique(label)
            print(f"{self.label_files[idx]} 的唯一值: {unique_vals}")
