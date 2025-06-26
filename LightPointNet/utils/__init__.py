from .spadEncoder import SpadEncoder
from .config import load_config
from torchvision import datasets, transforms
from .depthDataset import DepthDataset
from torch.utils.data import Subset
from torch.utils.data import DataLoader

def get_dataloader(config, subset_idx=None, train=True):
    data_cfg = config['data']
    name = data_cfg['name']

    if name == "mnist":
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        dataset = datasets.MNIST(
            root=data_cfg['data_dir'],
            train=train,
            download=True,
            transform=transform
        )
    elif name == "sund":
        prefix = "train" if train else "test"
        dataset = DepthDataset(data_dir=data_cfg['data_dir'], prefix=prefix)
        if subset_idx is not None:
            dataset = Subset(dataset, subset_idx)
        print(1)
    else:
        raise ValueError(f"Unknown dataset: {name}")
    return DataLoader(
        dataset,
        batch_size=config['train']['batch_size'],
        shuffle=train,
        pin_memory = True,
        num_workers=config['train']['num_workers']
        )


__all__ = ['SpadEncoder', 'load_config', 'get_dataloader']
