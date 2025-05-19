import torch
import torch.nn as nn
import torch.nn.functional as F
from transient_loaders import TransientGenerator
from dtof import BaseEWHSPC

class SpadEncoder(nn.Module):
    def __init__(self, 
                 shape = [256,256],  # 图像大小
                 N_tbins = 1024,     # 总Bin数量
                 tmax = 20,          # 扫描的最长时间 ns
                 FWHM = 0.317925,    # 半波峰宽度
                 N_pulses = 5000,    # 扫描次数
                 N_ewhbins = 32,     # N_tbins平均分成的（更大的）等宽bin数量
                 seed_val = 43,      # 随机种子
                 alpha_sig = 0.1,    # signal alpha，越高越强
                 alpha_bkg = 0.9,    # background alpha，越高越强
                 device="cuda"):
        
        self.Nr, self.Nc = shape
        self.N_tbins = N_tbins
        self.tmax = tmax
        self.FWHM = FWHM
        self.N_pulses = N_pulses      
        self.N_ewhbins = N_ewhbins    
        self.seed_val = seed_val      
        self.alpha_sig = alpha_sig    
        self.alpha_bkg = alpha_bkg

        self.tr_gen = TransientGenerator(Nr = self.Nr, Nc = self.Nc, N_tbins = N_tbins, tmax = tmax, FWHM = FWHM)
        self.spc1 = BaseEWHSPC(self.Nr, self.Nc, N_pulses, device, N_tbins, N_ewhbins, seed=seed_val)

    def forward(self, gt_dist):
        # 输入形状:
        # gt_dist: [B, 1, H, W]
        # albedo: [B, 1, H, W]
        
        # 生成瞬态响应 [B, N_tbins, H, W]
        albedo = torch.ones_like(gt_dist)
        phi_bar = self.tr_gen.get_transient(gt_dist, albedo, albedo, 
                                          self.alpha_sig, self.alpha_bkg)
        
        # 生成等宽直方图 [B, N_ewhbins, H, W]
        ewh = self.spc.capture(phi_bar)
        
        # 归一化处理
        sum_ewh = ewh.sum(dim=1, keepdim=True)
        mask = sum_ewh > self.N_pulses
        ewh = torch.where(mask, ewh * (self.N_pulses / sum_ewh), ewh)
        
        return ewh.float() / self.N_pulses

