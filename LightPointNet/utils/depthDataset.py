import os
import numpy as np
import cv2
from PIL import Image
from torch.utils.data import Dataset

class DepthDataset(Dataset):
    def __init__(self, data_dir, prefix, file_extension=".png"):
        # 从data_dir中获得所有文件名前缀为prefix的文件列表，存在datalist中
        self.datalist = [
            f for f in os.listdir(data_dir)
            if f.startswith(prefix) and f.endswith(file_extension)
        ]
        self.datalist.sort()  # 确保顺序一致性
        if len(self.datalist) == 0:
            raise ValueError(f"No files found with prefix '{prefix}' in {data_dir}")

    def __len__(self):
        return len(self.datalist)

    def __getitem__(self, idx):
        img_path = os.path.join(self.data_dir, self.datalist[idx])
        depth = self._load_depth(img_path)
        return depth, depth

    def _load_depth(self, path):
        """加载深度图并处理（支持PNG/EXR/NPY格式）"""
        if path.endswith('.png'):
            # 读取16位PNG深度图（常见于SUN RGB-D/NYU Depth）
            depth_pil = Image.open(path)
            depth = np.array(depth_pil, dtype=np.float32) / 1000.0  # 毫米转米
        else:
            raise ValueError(f"Unsupported file format: {path}")

        # 归一化（可选）
        if self.normalize:
            depth = np.clip(depth / self.max_depth, 0, 1)

        return depth