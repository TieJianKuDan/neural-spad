import torch
import numpy as np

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
    self.bin_size = tmax / N_tbins
    self.tmax = tmax
    self.FWHM = FWHM
    self.smooth_sigma = FWHM / (2.355 * self.bin_size)
        
    # 预先生成时间坐标网格
    self.x = torch.linspace(0, N_tbins-1, N_tbins, device=device).view(1, 1, 1, -1)

  def get_signal_attenuation(self, albedo, dist):
    r"""Method to calculate attenuation factor from albedo information and dist information.

    Args:
        albedo (torch.tensor): Scene albedo image of dimension (Nr, Nc)
        dist (torch.tensor): Scene ground truth distance image of dimension (Nr, Nc)

    Returns:
        signal_attn (torch.tensor) : Attenuated signal
    """

    return albedo / (dist**2 + 1e-8)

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
    mu = (gt_dist / self.dmax * self.N_tbins).float()
        
    # 广播计算高斯脉冲
    pulse = torch.exp(-(self.x - mu)**2 / (2 * self.smooth_sigma**2))
    pulse = pulse / (self.smooth_sigma * np.sqrt(2 * np.pi))
        
    # 沿时间轴归一化 (dim=1)
    return pulse / pulse.sum(dim=1, keepdim=True)


  def get_transient(self, gt_dist, albedo, intensity, alpha_sig, alpha_bkg):
    r"""Method to add noise and attenuation to ideal transient

    Args:
        gt_dist (torch.tensor): Scene ground truth distance image of dimension (Nr, Nc)
        albedo (torch.tensor): Scene albedo image of dimension (Nr, Nc)
        intensity (torch.tensor): Scene intensity image of dimension (Nr, Nc)
        alpha_sig (float): Average signal photons per laser cycle
        alpha_bkg (float): Average background photons per laser cycle (not per bin)

    .. note:: Signal attenuation only depends on scene albedo and background flux depends on 
              the total scene intensity.
    

    Returns:
        r_t1 (torch.tensor): Time shifted attenuated laser pulse representing the photon density incident on the SPAD camera.
    """

    assert (gt_dist.shape[0] == self.Nr) and (gt_dist.shape[0] == self.Nr), \
      "Incorrect initialization of Nr and Nc for TransientGenerator \n must be %d, %d"%(gt_dist.shape[0], gt_dist.shape[1])

    r_t = self.get_shifted_laser_pulse(gt_dist)
        
    # 信号衰减系数 [B, 1, H, W]
    signal_attn = albedo / (gt_dist**2 + 1e-8)
    norm_factor = signal_attn.mean(dim=(2,3), keepdim=True)
    k_signal = (signal_attn * alpha_sig) / (norm_factor + 1e-8)
        
    # 背景衰减系数 [B, 1, H, W]
    bkg_attn = intensity / (intensity.mean(dim=(2,3), keepdim=True) + 1e-8)
    k_bkg = bkg_attn * alpha_bkg
        
    # 组合信号和背景
    r_t_signal = r_t * k_signal  # 自动广播 [B, N_tbins, H, W] * [B, 1, H, W]
    r_t_bkg = (k_bkg / self.N_tbins).unsqueeze(1)  # [B, 1, H, W] -> [B, N_tbins, H, W]
        
    return torch.nan_to_num(r_t_signal + r_t_bkg, nan=0.0)