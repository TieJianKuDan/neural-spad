# dtof.py
import torch
import math

class BaseEWHSPC(nn.Module):
    def __init__(self, N_pulses=5000, device="cuda", N_tbins=1024, N_ewhbins=32, seed=0):
        super().__init__()
        self.N_pulses = N_pulses
        self.device = device
        self.N_tbins = N_tbins
        self.N_ewhbins = N_ewhbins
        self.factor = N_tbins // N_ewhbins
        
        assert N_tbins % N_ewhbins == 0, "N_tbins must be divisible by N_ewhbins"
        
        if seed is not None:
            torch.manual_seed(seed)
            
    def forward(self, phi_bar):
        # phi_bar: [B, N_tbins, H, W]
        B, _, H, W = phi_bar.shape
        
        # 多脉冲快速模拟
        rate = phi_bar * self.N_pulses  # [B, N_tbins, H, W]
        hist = torch.poisson(rate)  # 直接向量化采样
        
        # 等宽直方图聚合
        ewh = hist.view(B, self.N_ewhbins, self.factor, H, W).sum(dim=2)
        return ewh  # [B, N_ewhbins, H, W]