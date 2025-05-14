import os
import glob
import torch
from torch.utils.data import Dataset

class PreprocessedSPCDataset(Dataset):
    def __init__(self, preproc_dir: str):
        # 把目录下所有 .pt 排序好
        self.files = sorted(glob.glob(os.path.join(preproc_dir, '*.pt')))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        data = torch.load(self.files[idx])  # 直接把 CPU 张量读进来
        ewh   = data['ewh']                 # [1024, H, W]
        label = data['label']
        return ewh, label