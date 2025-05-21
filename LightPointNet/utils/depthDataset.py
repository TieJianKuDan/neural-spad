import os
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF

class DepthDataset(Dataset):
    def __init__(self, data_dir, prefix, file_extension=".png", target_size=(120, 160)):
        # 从data_dir中获得所有文件名前缀为prefix的文件列表，存在datalist中
        self.data_dir = data_dir
        self.datalist = [
            f for f in os.listdir(data_dir)
            if f.startswith(prefix) and f.endswith(file_extension)
        ]
        self.datalist.sort()  # 确保顺序一致性
        if len(self.datalist) == 0:
            raise ValueError(f"No files found with prefix '{prefix}' in {data_dir}")

        self.target_size = target_size

    def __len__(self):
        return len(self.datalist)

    def __getitem__(self, idx):
        img_path = os.path.join(self.data_dir, self.datalist[idx])
        depth = self._load_depth(img_path)
        # 裁剪：上下各去60像素，左右各去80像素
        depth_cropped = depth[60:-60, 80:-80]  # shape: [H-120, W-160]

        # 转为 torch.tensor，并 resize 到 target_size
        depth_tensor = torch.tensor(depth_cropped.copy(), dtype=torch.float32).unsqueeze(0)  # [1, H, W]
        depth_resized = TF.resize(depth_tensor, self.target_size, interpolation=Image.BILINEAR, antialias=True)
        # 将小于 0.1 的值设为 0
        depth_resized[depth_resized < 0.5] = 0.0
        return depth_resized, depth_resized.clone()

    def _load_depth(self, path):
        """加载深度图并处理（支持PNG/EXR/NPY格式）"""
        if path.endswith('.png'):
            # 读取16位PNG深度图（常见于SUN RGB-D/NYU Depth）
            depth_pil = Image.open(path)
            depth = np.array(depth_pil, dtype=np.float32) / 1000.0  # 毫米转米
        else:
            raise ValueError(f"Unsupported file format: {path}")

        return depth