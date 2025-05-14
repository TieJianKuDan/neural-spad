import os
import torch
from tqdm import tqdm
from MNISTSPCDataset import MNISTSPCDataset
# 默认情况下 MNISTSPCDataset 不把 tensor .to(device)，返回 CPU tensor

def preprocess_split(split: str, out_dir: str):
    """
    split: 'train' 或 'test'
    out_dir: e.g. './preprocessed/train'
    """
    ds = MNISTSPCDataset(root='./data', train=(split=='train'), download=True)
    os.makedirs(out_dir, exist_ok=True)

    for idx in tqdm(range(len(ds)), desc=f"Preprocess {split}"):
        ewh, label = ds[idx]                     # ewh: [1024,H,W] CPU tensor
        path = os.path.join(out_dir, f"{idx:05d}.pt")
        # 存成一个 dict，这样以后 load 就能拿到 ewh 和 label
        torch.save({'ewh': ewh, 'label': label}, path)

if __name__ == '__main__':
    preprocess_split('train', './preprocessed/train')
    # preprocess_split('test',  './preprocessed/test')
