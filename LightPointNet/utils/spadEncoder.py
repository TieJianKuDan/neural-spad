import torch
from .transient_loaders import TransientGenerator
from .dtof import BaseEWHSPC, PEDHBaseClass

class SpadEncoder():
    def __init__(self,
                 parameters,
                 batch_size = 1,
                 device="cuda"):

        self.N_tbins = parameters['N_tbins']
        self.tmax = parameters['tmax']
        self.FWHM = parameters['FWHM']
        self.N_pulses = parameters['N_pulses']
        self.seed_val = parameters['seed_val']
        self.alpha_sig = parameters['alpha_sig']
        self.alpha_bkg = parameters['alpha_bkg']
        self.topCountNormal = self.N_pulses * self.alpha_sig

        self.multiBatch = False
        self.tr_gen = TransientGenerator(N_tbins=parameters['N_tbins'], tmax=parameters['tmax'], FWHM=parameters['FWHM'], device=device)
        if 'method' not in parameters or parameters['method'] == 'ewh':
            self.multiBatch = True
            self.spc = BaseEWHSPC(parameters['N_pulses'], device, parameters['N_tbins'], parameters['N_ewhbins'], seed=parameters['seed_val'])
        else:
            self.multiBatch = False
            self.spc = PEDHBaseClass(120, 160, parameters['N_pulses'], device, parameters['N_tbins'], parameters['N_edhbins'], batch_size=batch_size, step_params = {"k":2, "step_vals":[1],})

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
        if self.multiBatch:
            # 生成等宽直方图 [B, N_ewhbins, H, W]
            ewh = self.spc.histogram(phi_bar, self.topCountNormal)
            return ewh
        else:
            edh = self.spc.histogram(phi_bar.permute(0, 2, 3, 1))
            return edh # [B, H, W, 32]

