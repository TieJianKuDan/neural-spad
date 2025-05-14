import torch
from torch.utils.data import Dataset
from torchvision.datasets import MNIST
from torchvision import transforms
from SPCSim.data_loaders.transient_loaders import TransientGenerator
from SPCSim.sensors import BaseEWHSPC

class MNISTSPCDataset(Dataset):
    def __init__(self,
                 root: str = './data',
                 train: bool = True,
                 download: bool = True,
                 shape: tuple = (28, 28),
                 N_tbins: int = 1024,
                 tmax: float = 100.0,
                 FWHM: float = 0.317925,
                 N_pulses: int = 5000,
                 N_ewhbins: int = 1024,
                 alpha_sig: float = 0.5,
                 alpha_bkg: float = 1.0,
                 device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        # 原 MNIST 数据
        self.mnist = MNIST(root=root,
                           train=train,
                           download=download,
                           transform=transforms.ToTensor())  # ToTensor: [0,255] -> [0,1]
        # SPAD 仿真参数
        self.Nr, self.Nc    = shape
        self.N_tbins        = N_tbins
        self.tmax           = tmax
        self.FWHM           = FWHM
        self.N_pulses       = N_pulses
        self.N_ewhbins      = N_ewhbins
        self.alpha_sig      = alpha_sig
        self.alpha_bkg      = alpha_bkg
        self.device         = device

        # 初始化 spcsim
        self.tr_gen = TransientGenerator(Nr=self.Nr,
                                         Nc=self.Nc,
                                         N_tbins=self.N_tbins,
                                         tmax=self.tmax,
                                         FWHM=self.FWHM)
        self.spc1   = BaseEWHSPC(self.Nr,
                                  self.Nc,
                                  self.N_pulses,
                                  self.device,
                                  self.N_tbins,
                                  self.N_ewhbins)

    def __len__(self):
        return len(self.mnist)

    def __getitem__(self, idx):
        # 读取 MNIST：img 形状 [1,28,28], label 是数字
        img, label = self.mnist[idx]
        # 转成深度图 [28,28]，0最远、1最近
        depth = img.squeeze(0)

        depth_scaled = self.tmax * 0.15 * (0.75 - 0.5 * depth)

        albedo = torch.sigmoid(depth - 0.3)
        
        # 生成 time-resolved transient
        phi_bar = self.tr_gen.get_transient(
            depth_scaled,
            albedo,
            albedo,
            torch.tensor(self.alpha_sig),
            torch.tensor(self.alpha_bkg)
        )
        # 处理 NaN
        phi_bar[torch.isnan(phi_bar)] = 0

        # 模拟 SPAD 捕获，得到等宽直方图
        captured = self.spc1.capture(phi_bar)
        # ewh 是形状 [Nr, Nc, N_ewhbins]
        ewh = captured['ewh']

        # 将直方图通道放到前面：变成 [N_ewhbins, Nr, Nc]
        # permute 后：ewh.shape == [C, H, W]
        ewh = ewh.permute(2, 0, 1)

        eps = 1e-6
        # 1) 计算每个像素跨通道的总和，shape == [1, H, W]
        pixel_sums = ewh.sum(dim=0, keepdim=True) + eps

        # 2) 计算缩放因子，使得每个像素跨所有通道的和 == N_pulses
        #    shape == [1, H, W]
        scale = self.N_pulses / pixel_sums

        # 3) 对所有通道、所有像素一起缩放
        #    这里会把 scale 在 C 维度上自动 broadcast
        ewh = ewh * scale

        ewh = ewh / float(self.N_pulses)
        
        return ewh, label

