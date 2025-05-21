import torch
import numpy as np
import math

class TransientGenerator:
  def __init__(self, N_tbins = 1024, tmax = 20, FWHM=0.317925, device="cuda"):
    r"""Class to generate true transients without considering multi-path

    Args:
        Nr (int): Number of pixel rows in resized frame
        Nc (int): Number of pixel columns in resized frame
        N_tbins (int, optional): Number of discrete time bins dividing the laser time period. Defaults to 1000.
        tmax (int, optional): Laser time period in nano seconds. Defaults to 100.
        FWHM (int, optional): Laser full wave half maximum to decide the laser pulse width. Defaults to 1.
        device (str, optional): Choice of compute device. Defaults to 'cpu'.
    """

    self.N_tbins = N_tbins
    self.device = device
    self.dmax = 3e8 * tmax * 1e-9 / 2
    self.bin_size = tmax*1.0 / N_tbins
    self.tmax = tmax
    self.FWHM = FWHM
    self.smooth_sigma = FWHM / (2.355 * self.bin_size)
    self.pi2 = math.sqrt(2 * np.pi)
    # 预先生成时间坐标网格
    self.x = torch.linspace(0, N_tbins-1, N_tbins, device=device)

  def get_signal_attenuation(self, albedo, dist):
    r"""Method to calculate attenuation factor from albedo information and dist information.

    Args:
        albedo (torch.tensor): Scene albedo image of dimension (Nr, Nc)
        dist (torch.tensor): Scene ground truth distance image of dimension (Nr, Nc)

    Returns:
        signal_attn (torch.tensor) : Attenuated signal
    """
    return torch.where(dist > 0, albedo / (dist ** 2), torch.zeros_like(dist))

  def gt_shift_idx(self, gt_dist):
    r"""Method to compute the peak location in bins unit for given scene distance

    Args:
        gt_dist (torch.tensor): Scene ground truth distance image of dimension (Nr, Nc)

    Returns:
        shift_idx (torch.tensor) : Tensor consisting of integer values corresponding to the peak location.
    """
    return (gt_dist / self.dmax * self.N_tbins).long()

  def get_shifted_laser_pulse_mesh(self, gt_dist):
    r"""Method to compute the time shifted gaussian pulse based on the true distance

    Args:
        gt_dist (torch.tensor): Scene ground truth distance image of dimension (Nr, Nc)

    Returns:
        tr (torch.tensor): Tensor of time shifted laser pulse for each pixel based on the true distance
    """
    mu = (gt_dist.squeeze(1) / self.dmax * self.N_tbins).long()

    # 广播计算高斯脉冲
    pulse = torch.exp(-(self.x - mu.unsqueeze(-1))**2 / (2 * self.smooth_sigma**2))
    pulse = pulse / (self.smooth_sigma * self.pi2)
    pulse = pulse.permute(0, 3, 1, 2)
    # 沿时间轴归一化 (dim=1)
    return pulse / pulse.sum(dim=1, keepdim=True)


  def get_transient(self, gt_dist, albedo, intensity, alpha_sig, alpha_bkg):
    r"""Method to add noise and attenuation to ideal transient

    Args:
        gt_dist (torch.tensor): Scene ground truth distance image of dimension [B, 1, H ,W]
        albedo (torch.tensor): Scene albedo image of dimension [B, 1, H, W]
        intensity (torch.tensor): Scene intensity image of dimension [B, 1, H, W]
        alpha_sig (float): Average signal photons per laser cycle
        alpha_bkg (float): Average background photons per laser cycle (not per bin)

    .. note:: Signal attenuation only depends on scene albedo and background flux depends on 
              the total scene intensity.
    

    Returns:
        r_t1 (torch.tensor): Time shifted attenuated laser pulse representing the photon density incident on the SPAD camera.
    """
    r_t = self.get_shifted_laser_pulse_mesh(gt_dist)
    # print("r_t:", r_t.shape)

    signal_attn = self.get_signal_attenuation(albedo/albedo.mean(dim=(2, 3), keepdim=True), gt_dist)
    # print("signal_attn:", signal_attn.shape)

    bkg_attn = (intensity / intensity.mean(dim=(2, 3), keepdim=True))
    # print("bkg_attn:", bkg_attn.shape)

    k_signal = signal_attn * alpha_sig / signal_attn.mean(dim=(2, 3), keepdim=True)
    # print("k_signal:", k_signal.shape)

    k_bkg = bkg_attn * alpha_bkg / self.N_tbins  # [B, 1, H, W]
    # print("k_bkg:", k_bkg.shape)

    # 组合信号和背景
    r_t_signal = r_t * k_signal  # 自动广播 [B, N_tbins, H, W] * [B, 1, H, W] = [B, N_tbins, H, W]
    # print("r_t_signal:", r_t_signal.shape)

    return torch.nan_to_num(r_t_signal + k_bkg, nan=0.0)