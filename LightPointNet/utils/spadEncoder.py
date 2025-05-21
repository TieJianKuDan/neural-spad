import torch
from .transient_loaders import TransientGenerator
from .dtof import BaseEWHSPC

class SpadEncoder():
    def __init__(self,
                 parameters,
                 device="cuda"):

        self.N_tbins = parameters['N_tbins']
        self.tmax = parameters['tmax']
        self.FWHM = parameters['FWHM']
        self.N_pulses = parameters['N_pulses']
        self.N_ewhbins = parameters['N_ewhbins']
        self.seed_val = parameters['seed_val']
        self.alpha_sig = parameters['alpha_sig']
        self.alpha_bkg = parameters['alpha_bkg']
        self.topCountNormal = self.N_pulses * self.alpha_sig

        self.tr_gen = TransientGenerator(N_tbins=parameters['N_tbins'], tmax=parameters['tmax'], FWHM=parameters['FWHM'])
        self.spc = BaseEWHSPC(parameters['N_pulses'], device, parameters['N_tbins'], parameters['N_ewhbins'], seed=parameters['seed_val'])

    def encode(self, gt_dist):
        # 输入形状:
        # gt_dist: [B, 1, H, W]
        # albedo: [B, 1, H, W]
        assert gt_dist.max() < self.tmax * 0.15, f"gt_dist.max() = {gt_dist.max().item()}, threshold = {self.tmax * 0.15}"
        assert gt_dist.ndim == 4, f"Expected gt_dist shape [B, 1, H, W], got {gt_dist.shape}"

        # 生成瞬态响应 [B, N_tbins, H, W]
        albedo = torch.ones_like(gt_dist)
        phi_bar = self.tr_gen.get_transient(gt_dist, albedo, albedo, 
                                          self.alpha_sig, self.alpha_bkg)
        
        # 生成等宽直方图 [B, N_ewhbins, H, W]
        ewh = self.spc.histogram(phi_bar)
        
        # 归一化处理
        sum_ewh = ewh.sum(dim=1, keepdim=True)
        mask = sum_ewh > self.N_pulses
        ewh = torch.where(mask, ewh * (self.N_pulses / sum_ewh), ewh)
        
        return ewh.float() / self.topCountNormal

