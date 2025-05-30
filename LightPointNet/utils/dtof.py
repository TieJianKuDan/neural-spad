# dtof.py
import torch
import math
import numpy as np
from tqdm import tqdm

class BaseEWHSPC():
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
            
    def histogram(self, phi_bar, normal: float):
        # phi_bar: [B, N_tbins, H, W]
        B, _, H, W = phi_bar.shape
        
        # 多脉冲快速模拟
        rate = phi_bar * self.N_pulses  # [B, N_tbins, H, W]
        hist = torch.poisson(rate)  # 直接向量化采样
        
        # 等宽直方图聚合
        ewh = hist.view(B, self.N_ewhbins, self.factor, H, W).sum(dim=2)

        # 归一化处理
        sum_ewh = ewh.sum(dim=1, keepdim=True)
        mask = sum_ewh > self.N_pulses
        ewh = torch.where(mask, ewh * (self.N_pulses / sum_ewh), ewh)

        return ewh.float() / normal # [B, N_ewhbins, H, W]


class BaseDtofSPC:
  r"""Base class for direct time-of-flight single-photon cameras.
  
  The capture method needs to be written for each of the inheriting classes.

  """
  def __init__(self, Nr, Nc, N_pulses, device, N_tbins, batch_size= 1, seed=0):
    r"""
    Args:
        Nr (int): Number of rows
        Nc (int): Number of columns
        N_pulses (int): Number of laser pulses
        device (str): Device `cpu` or `gpu`
        N_tbins (int): Number of time bins (frame)
    """
    self.batch_size = batch_size
    self.Nr = Nr
    self.Nc = Nc
    self.N_pulses = N_pulses
    self.device = device
    self.N_tbins = N_tbins
    self.seed = seed
    if self.seed:
        torch.manual_seed(self.seed)
        # torch.use_deterministic_algorithms(True)
    self.ts_vec = torch.zeros((batch_size, Nr,Nc,2*N_tbins),device=self.device)
    self.rr,self.cc  = torch.meshgrid(torch.linspace(0,self.Nr-1,self.Nr),
                                      torch.linspace(0,self.Nc-1,self.Nc), indexing='ij')
    self.rr = self.rr.to(device = self.device,
                                        dtype = torch.long)
    self.cc = self.cc.to(device = self.device,
                                        dtype = torch.long)
    
  def sim_poisson_process(self, phi_bar):    
    r""" Method to simulate arriving photons from average incident photon flux.

    .. note:: The sim_poisson_process method of BaseDtofSPC takes input as phi_bar (the average probability of incident photons in each bin) and 
          applies the following operation ``hist = torch.poisson(phi_bar).to(device = self.device, dtype = torch.bool)*1``. It is important to note that the 
          once the per bin probability of detecting a photon increases above 1 or 1.3, almost all bins detect a photon hence the output vector `hist` is
          always a vector of all ones. Hence increasing the total photon flux above 1.3 photons per bin results in the same values of `hist` no mater how
          high the flux is. This is important to note when performing experiments for high-photon flux scenarios. It is also important to note that the current
          version of this method does not consider the effect of dead time hence you do not see the distortions you may expect to see in high-photon flux regime 
          (as you deviate away from the 5% flux rule [1] the simulated data will not match with the real sensor data as the dead time distortion is not modeled)
    
          
    **Reference**

    [1] O’Connor, D.V.O., Phillips, D., “Time-correlated Single Photon Counting”, Academic Press, London, 1984
    
    """
    hist = torch.poisson(phi_bar) # This line does not perform sum normalization before passing phi_bar to torch.poisson sampling.
      # Performing a sum normalization ensures the total probability = 1 but we deal with per bin probabilities. [batch, Nr, Nc, N_tbins]
    
    self.ts_vec[:, :,:,:self.N_tbins] = 0
    self.ts_vec[:, :,:,self.N_tbins:] = hist
    
    return (self.ts_vec[:, :, :,self.N_tbins:]*1).to(device = self.device,
                    dtype = torch.bool)*1
  
  def sim_poisson_process_multicycle(self, phi_bar):    
    r""" Method to simulate arriving photons from average incident photon flux.

    .. note:: The sim_poisson_process method of BaseDtofSPC takes input as phi_bar (the average probability of incident photons in each bin) and 
          applies the following operation ``hist = torch.poisson(phi_bar).to(device = self.device, dtype = torch.bool)*1``. It is important to note that the 
          once the per bin probability of detecting a photon increases above 1 or 1.3, almost all bins detect a photon hence the output vector `hist` is
          always a vector of all ones. Hence increasing the total photon flux above 1.3 photons per bin results in the same values of `hist` no mater how
          high the flux is. This is important to note when performing experiments for high-photon flux scenarios. It is also important to note that the current
          version of this method does not consider the effect of dead time hence you do not see the distortions you may expect to see in high-photon flux regime 
          (as you deviate away from the 5% flux rule [1] the simulated data will not match with the real sensor data as the dead time distortion is not modeled)
    
          
    **Reference**

    [1] O’Connor, D.V.O., Phillips, D., “Time-correlated Single Photon Counting”, Academic Press, London, 1984
    
    """
    hist = torch.poisson(phi_bar) # This line does not perform sum normalization before passing phi_bar to torch.poisson sampling.
      # Performing a sum normalization ensures the total probability = 1 but we deal with per bin probabilities.

    hist = hist.to(device = self.device)*1
    
    return hist
  

class BaseEDHSPC(BaseDtofSPC):
  r""" This SPC class simulates photon measurements and captures them in form of equi-depth (ED) histograms.
  
  Unlike EWHSPCs the EDHSPCs divide the laser time period such that the (depth) total counts per bin is equal hence ED histogram bins 
  are mostly unequal in width. 

  .. note:: The term `depth` in equi-depth histograms refers to the count/height of the bin indicating that ED histogram bins have equal height. The term
            `depth` is not supposed to be confused with the scene depth. Hence in the code `distance` is used instead of `depth` to indicate how far objects are in the scene.
  """
  def __init__(self,Nr, Nc, N_pulses, device, N_tbins, N_edhbins, batch_size = 1, fast_sim = True, seed=0):
    r"""
    Args:
        Nr (int): Number of rows
        Nc (int): Number of columns
        N_pulses (int): Number of laser pulses
        device (int): Device `cpu` or `gpu`
        N_tbins (int): Number of time bins (frame)
        N_edhbins (int): Number of equi-depth histogram bins.
        fast_sim (int): Avoid simulating on a per cycle basis (default true)
    """

    BaseDtofSPC.__init__(self,Nr, Nc, N_pulses, device, N_tbins, batch_size, seed=seed)
    self.N_edhbins = N_edhbins
    self.fast_sim = fast_sim
  
  def get_ts_from_hist(self, hist):
    r"""Method to convert one-hot encoded photon detection vectors to photon time stamp vectors

    Args:
        hist (torch.tensor): Input one-hot encoded photon detection cube where hist[n,m,k] = 1 if a photon is detected in the 
        kth time bin for pixel in the nth row and mth column

    Returns:
        ts (torch.tensor): Time stamp tensor of the same size as hist. ts[n,m,k] = k if hist[n,m,k] = 1 else =0
        hist (torch.tensor): Input one-hot encoded photon detection cube.
    """
    time_idx = (torch.arange(self.N_tbins, device=self.device) + 1).view(1, 1, 1, -1)
    hist = hist.to(torch.long)
    ts = ((hist>0)*1)*time_idx
    return ts, hist

  def ewh2edh(self, ewh_data):
    r""" Method to compute equi-depth histogram from equi-width histogram.

    Args:
        ewh_data (torch.tensor): Equi-width histogram tensor of shape (Nr, Nc, N_tbins)

    Returns:
        edh_bins (torch.tensor): Oracle equi-depth histogram tensor of shape (Nr, Nc, N_tbins)
    """

    assert ewh_data.shape[-1] == self.N_tbins,"For this code version the number of EW histogram bins must be equal to N_tbins"

    tr_img = ewh_data + torch.max(ewh_data)*0.0000000001/self.N_tbins
    n_edh = self.N_edhbins
    r,c,bins = tr_img.shape
    tr_cs = torch.cumsum(tr_img, axis=2)
    tr_sum = torch.sum(tr_img, axis=2).reshape(r,c,1)
    edh_bins = torch.zeros((r,c, n_edh-1))

    for idx in range(edh_bins.shape[2]):
      e1_ori = tr_cs - tr_sum*(idx+1.0)/n_edh
      e1 = e1_ori*1.0
      e2 = e1_ori*1.0
      e1[e1_ori > 0] = -1000000000000.0
      e2[e1_ori < 0] = 1000000000000.0

      neg_max_val_, neg_max_idx_ = torch.max(e1, axis=-1)
      pos_min_val_, pos_min_idx_ = torch.min(e2, axis=-1)
      k1 = 1# pos_min_idx_ - neg_max_idx_
      a1 = torch.abs(neg_max_val_)
      b1 = pos_min_val_
      edh_bins[:,:,idx] = (neg_max_idx_ + a1*k1*1.0/(a1+b1+0.00000000000001))

    return edh_bins+1
  
  def add_extreme_boundaries(self, edh):
    zeros = torch.zeros_like(edh[..., :1])
    full_bins = torch.full_like(edh[..., :1], self.N_tbins)
    return torch.cat([zeros, edh, full_bins], dim=-1).to(self.device)

class PEDHBaseClass(BaseEDHSPC):
  def __init__(self, 
               Nr, 
               Nc,  
               N_pulses, 
               device, 
               N_tbins,
               N_edhbins,
               batch_size = 1,
               seed = 0, 
               save_traj = True, 
               pix_r = 0, 
               pix_c = 0, 
               step_params = {}):
    r"""Initialize SPC parameters

    Args:
        Nr (int): Number of rows
        Nc (int): Number of columns
        N_pulses (int): Number of laser pulses
        device (str): Device `cpu` or `gpu`
        N_tbins (int): Number of time bins (frame)
        N_edhbins (int): Number of EDH bins
        seed (int, optional): Choose the random seed. Defaults to 0.
        save_traj (bool, optional): Set the flag to save binner trajectories. Defaults to True.
        pix_r (int, optional): Choose row number of the pixel to save trajectory. Defaults to 0.
        pix_c (int, optional): Choose column number of the pixel to save trajectory. Defaults to 0.
        step_params (dict, optional): Dictionary to pass different stepping parameters. Defaults to {}.
    """ 
    BaseEDHSPC.__init__(self,Nr, Nc, N_pulses, device, N_tbins, N_edhbins, batch_size, seed=seed)
    if not(step_params):
      # Set the default stepping params
      self.k = 1
    else:
      self.k = step_params["k"]
      
    self.save_traj = save_traj
    self.init_edh_params()
    self.pix_r = pix_r
    self.pix_c = pix_c

  
  def init_edh_params(self):
    r"""This method is called in the constructor and ensures initializing all the necessary common tensors that will be updated later.
    Initializing the tensors in the constructor eliminates the need to construct them at each laser cycle hence reduces simulation time.
    """
    self.e1 = torch.zeros((self.batch_size, self.Nr, self.Nc, self.N_edhbins-1)).to(torch.float).to(self.device)
    self.pl = torch.zeros_like(self.e1).to(self.device)
    self.pe = torch.zeros_like(self.e1).to(self.device)
    self.prev_step = torch.zeros_like(self.e1)
    self.prev_err = torch.zeros_like(self.e1)
    self.delu = torch.zeros_like(self.e1)
    self.e = self.e1.to(torch.long)
    self.cy_cnt = 0
    self.kp = 0
    self.delta = 0
    self.eps = self.N_tbins*1e-8

    ch = torch.arange(1, self.N_edhbins).view(1, 1, 1, -1)
    self.a = ch.float() / self.N_edhbins
    self.b = (self.N_edhbins - ch).float()/self.N_edhbins
    self.a = self.a.to(self.device)
    self.b = self.b.to(self.device)

    # Note: index values are starting from 1 till n_tbins
    self.time_idx = (torch.arange(self.N_tbins) + 1).to(self.device)

    self.rr,self.cc  = torch.meshgrid(torch.linspace(0,self.Nr-1,self.Nr),
                                          torch.linspace(0,self.Nc-1,self.Nc), indexing='ij')
    
    self.reset_edh()
    self.set_decay_schedule() 

  def reset_edh(self):
    r"""This method is called once in the constructor to decide the initialization scheme of the binners at the first laser cycle. 
    """
    temp = (torch.arange(1, self.N_edhbins).float() / self.N_edhbins) * self.N_tbins
    self.e1 = temp.view(1, 1, 1, -1).repeat(self.batch_size, self.Nr, self.Nc, 1).to(self.device)
    self.e = self.e1.long()
    self.cy_cnt = 0

  def update_pa_pb_kp(self, hist, ts):
    r"""Method to compute the early and late photon streams for current control value of each binner in a vectorized form.

    Refer HEDHBaseClass for more details about early and late photons

    Args:
        hist (torch.tensor): Input one-hot encoded photon detection cube.
        ts (torch.tensor): Time stamp tensor of the same size as hist. ts[:, n,m,k] = k if hist[:, n,m,k] = 1 else =0
    """
    # time stamps

    # Vectorized operations with batch dimension
    kp = hist.sum(dim=-1, keepdim=True)  # [batch, Nr, Nc, 1]
        
    # Create comparison tensors with proper dimensions
    e1_expanded = self.e1.unsqueeze(-1)  # [batch, Nr, Nc, N_edhbins-1, 1]
    ts_expanded = ts.unsqueeze(3)         # [batch, Nr, Nc, 1, N_tbins]
    hist_expanded = hist.unsqueeze(3)     # [batch, Nr, Nc, 1, N_tbins]
        
    # Vectorized comparisons
    pa_mask = ts_expanded > e1_expanded
    pb_mask = (ts_expanded < e1_expanded) & (ts_expanded > 0)
        
    # Compute counts
    self.pl = torch.masked_select(hist_expanded, pa_mask).sum(dim=-1)
    self.pe = torch.masked_select(hist_expanded, pb_mask).sum(dim=-1)
    self.kp = kp  # Store for delta calculation


  def update_delta(self):
    r"""Method to update the difference between early photons (``pe``) and late photons (``pl``). 
    The `delta` value is used to compute the binner update step. For proportional binners early and 
    late photons are multiplied by respective quantile fractions for proportional stepping explained in 
    [3].
    
    For a basic proportional binner delta is used to compute the binner update step as ``step[n+1] = delta[n]``. 

    **References**


    [3] Sadekar, K., Maier, D., & Ingle, A. (2025). Single-Photon 3D Imaging with Equi-Depth Photon Histograms. In European Conference on Computer Vision (pp. 381-398). Springer, Cham.


    """
    self.delta = (self.a * self.pl - self.b * self.pe) / (self.kp + self.eps)

  def apply_edh_step(self):
    r"""Method to apply the computed step size to update the control values of respective binners.
    """

    decay_factor = self.decay_schedule[self.cy_cnt]
    self.prev_step = self.delta * self.k * decay_factor
    self.e1 = torch.clamp(self.e1 + self.prev_step, 0, self.N_tbins)
    self.e = self.e1.long()
  
  def set_decay_schedule(self):
    r""" Method to set the stepping schedule for the binners. 
    
    The ```decay_schedule``` contains a list of decay values for each laser cycle. Hence its length is equal to the number of laser cycles. 
    A simple example of could be to overwrite this method with the following definition

    .. code:: python

        def set_decay_schedule(self):
          self.decay_schedule = np.ones(self.N_pulses).tolist()
    """
    self.decay_schedule = [1.0] * self.N_pulses  # Constant decay

  def update_edh(self, hist):
    r"""Method to compute and apply the update step to the binners

    This method obtains the decay value for the specific cycle (cy_cnt), updates the delta_mask to choose valid binners to update at (cy_cnt),
    generates timestamp vectors from photon detection vectors, uses the timestamp vectors to compute before and after photons for each binner, 
    compute the delta (late photons - early photons)/total photons, computer the update step for each binner and apply the update step to corresponding binners.
    """

    ts, hist = self.get_ts_from_hist(hist)
    self.update_pa_pb_kp(hist, ts)
    self.update_delta()
    self.apply_edh_step()
    self.cy_cnt += 1
    return self.e1
  

  def histogram(self, phi_bar):
    r"""Method to generate SPC data for average incident photon flux (phi_bar) for 
    given number of laser cycles and other SPC intrinsic parameters.

    Args:
        phi_bar (torch.tensor): Average incident photon flux tensor of shape (Nr, Nc, N_tbins)

    Returns:
        captured_data (dictionary): Dictionary containing ED histogram for detected photons, the oracle and ground truth ED histograms, corresponding EW histogram tensor and 
        list of binner control values tracked by binner at each laser cycle for a pixel at ``(self.pix_r, self.pix_c)``. 
    """

    # print(phi_bar[0,0,:])
    self.reset_edh()
    ewh_img = torch.zeros_like(phi_bar)
    for i in tqdm(range(self.N_pulses)):
      hist = self.sim_poisson_process(phi_bar)
      ewh_img+=hist
      self.update_edh(hist)

    edh_bins = self.add_extreme_boundaries(self.e1)

    return edh_bins