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
    time_idx = (torch.arange(self.N_tbins, device=self.device) + 1)
    time_idx = time_idx.view(1, 1, 1, -1)
    ts = (hist > 0).long() * time_idx
    return ts, hist

  def ewh2edh(self, ewh_data):
    r""" Method to compute equi-depth histogram from equi-width histogram.

    Args:
        ewh_data (torch.tensor): Equi-width histogram tensor of shape (Nr, Nc, N_tbins)

    Returns:
        edh_bins (torch.tensor): Oracle equi-depth histogram tensor of shape (Nr, Nc, N_tbins)
    """

    assert ewh_data.shape[-1] == self.N_tbins,"For this code version the number of EW histogram bins must be equal to N_tbins"
    
    B, Nr, Nc, _ = ewh_data.shape
    tr_img = ewh_data + torch.max(ewh_data, dim=-1, keepdim=True)[0] * 1e-10 / self.N_tbins

    tr_cs = torch.cumsum(tr_img, dim=3)
    tr_sum = torch.sum(tr_img, dim=3, keepdim=True)
    n_edh = self.N_edhbins

    edh_bins = torch.zeros(B, Nr, Nc, n_edh-1, device=self.device)
    target = tr_sum * torch.arange(1, n_edh, device=self.device).view(1,1,1,-1) / n_edh

    for idx in range(n_edh-1):
      diff = tr_cs - target[..., idx:idx+1]
      neg = diff.clone(); neg[diff > 0] = -1e12
      pos = diff.clone(); pos[diff < 0] = 1e12
      neg_max, neg_idx = neg.max(dim=3)
      pos_min, pos_idx = pos.min(dim=3)
      a1 = neg_max.abs()
      b1 = pos_min
      edh_bins[..., idx] = neg_idx + a1 * 1.0 / (a1 + b1 + 1e-12)

    return edh_bins+1
  
  def add_extreme_boundaries(self, edh):
    zeros = torch.zeros_like(edh[..., :1])
    full = torch.full_like(edh[..., :1], self.N_tbins)
    return torch.cat([zeros, edh, full], dim=-1)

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
  
class HEDHBaseClass(BaseEDHSPC):
  r"""Base class for hierarchical EDH
  """
  def __init__(self, 
               Nr, 
               Nc,  
               N_pulses, 
               device, 
               N_tbins,
               N_edhbins,
               batch_size,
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
        N_edhbins (unt): Number of EDH bins
        seed (int, optional): Choose the random seed. Defaults to 0.
        save_traj (bool, optional): Set the flag to save binner trajectories. Defaults to True.
        pix_r (int, optional): Choose row number of the pixel to save trajectory. Defaults to 0.
        pix_c (int, optional): Choose column number of the pixel to save trajectory. Defaults to 0.
        step_params (dict, optional): Dictionary to pass different stepping parameters. Defaults to {}.
    """    
    BaseEDHSPC.__init__(self,Nr, Nc, N_pulses, device, N_tbins, N_edhbins, batch_size=batch_size, seed=seed)
    
    if not(step_params):
      # Set the default stepping params
      self.k = 1
      self.step_vals = [1]
    else:
      self.k = step_params["k"]
      self.step_vals = step_params["step_vals"]
    
    self.save_traj = save_traj
    self.N_levels = int(math.log2(self.N_edhbins))
    self.temp_delta = 0
    self.pix_r = pix_r
    self.pix_c = pix_c
    self.set_idx_lists()
    self.init_edh_params()    
    self.set_decay_schedule()

  def set_idx_lists(self):
    r"""Method to set the binner indices for further operations.
    Reference image for 16-bin EDH

    .. image:: media/SPCSim_bins.png

    .. note:: For 16-bin HEDH, we track 15 boundaries and two extra boundaries on index 0 and -1 are the extreme boundaries.
              Since we do not perform any updates to the boundaries we do not pass the extreme boundaries for any edh update step.
    """
    if self.N_edhbins == 2:
      self.idx_list = [1]
      self.clip_left = [0]
      self.clip_right = [-1]
      self.level_order_list = [[1]]

    elif self.N_edhbins == 4:
      self.idx_list = [1,2,3]
      self.clip_left = [0,0,2]
      self.clip_right = [2,-1,-1]
      self.level_order_list = [[2],[1,3]]
    
    elif self.N_edhbins == 8:
      self.idx_list = [1,2,3,4,5,6,7]
      self.clip_left = [0,0,2,0,4,4,6]
      self.clip_right = [2,4,4,-1,6,-1,-1]
      self.level_order_list = [[4],[2,6],[1,3,5,7]]
    
    elif self.N_edhbins == 16:
      self.idx_list = [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]
      self.clip_left = [0,0,2,0,4,4,6,0,8,8,10,8,12,12,14]
      self.clip_right = [2,4,4,8,6,8,8,-1,10,12,12,-1,14,-1,-1]
      self.level_order_list = [[8],[4,12],[2,6,10,14],[1,3,5,7,9,11,13,15]]
    
    elif self.N_edhbins == 32:
      self.idx_list = [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31]
      self.clip_left = [0,0,2,0,4,4,6,0,8,8,10,8,12,12,14,0,16,16,18,16,20,20,22,16,24,24,26,24,28,28,30]
      self.clip_right = [2,4,4,8,6,8,8,16,10,12,12,16,14,16,16,-1, 18,20,20,24,22,24,24,-1,26,28,28,-1,30,-1,-1]
      self.level_order_list = [[16],[8,24],[4,12,20,28],[2,6,10,14,18,22,26,30],[1,3,5,7,9,11,13,15,17,19,21,23,25,27,29,31]]
    
    else:
      sys.exit("HEDHBaseClass and inheriting classes only supports one of the following N_edhbins [2, 4, 8, 16, 32]")
    

    assert (len(self.idx_list) == len(self.clip_left) == len(self.clip_right)), [len(self.idx_list), len(self.clip_left), len(self.clip_right)]


  def init_edh_params(self):
    r"""This method is called in the constructor and ensures initializing all the necessary common tensors that will be updated later.
    Initializing the tensors in the constructor eliminates the need to construct them at each laser cycle hence reduces simulation time.
    """
    B = self.batch_size
    Nr, Nc, E = self.Nr, self.Nc, self.N_edhbins
    # e1: (B,Nr,Nc,E-1)
    self.e1 = torch.zeros(B, Nr, Nc, E-1, device=self.device)
    # edh_bins: (B,Nr,Nc,E+1)
    self.edh_bins = torch.zeros(B, Nr, Nc, E+1, device=self.device)
    self.edh_bins[..., -1] = self.N_tbins
    # counters
    self.pl = torch.zeros_like(self.e1)
    self.pe = torch.zeros_like(self.e1)
    self.prev_step = torch.zeros_like(self.e1)
    self.prev_err = torch.zeros_like(self.e1)
    self.delu = torch.zeros_like(self.e1)
    self.e = self.e1.long()
    self.cy_cnt = 0
    self.delta = 0
    self.eps = self.N_tbins * 1e-7
    # masks
    self.delta_mask = torch.zeros_like(self.e1)
    # helper indices
    self.time_idx = (torch.arange(self.N_tbins, device=self.device)+1).view(1,1,1,-1)
    self.i = torch.arange(E-1, device=self.device).view(1,1,1,-1).expand(B,Nr,Nc,E-1)
    self.rr2 = self.rr.unsqueeze(-1)
    self.cc2 = self.cc.unsqueeze(-1)
    # reset and decay
    self.reset_edh()

  def reset_edh(self):
    # initialize e boundary positions
    B,Nr,Nc = self.batch_size,self.Nr,self.Nc
    E = self.N_edhbins
    temp = (((torch.arange(E-1, device=self.device)+1)/E)*self.N_tbins).long() - 1
    temp = temp.view(1,1,1,E-1).expand(B,Nr,Nc,E-1)
    self.e = temp
    self.e1 = temp.float()

  def update_pa_pb_kp(self, hist, ts):
    r"""Method to compute the early and late photon streams for current control value of each binner in a vectorized form.

    Refer the following figure from [2] to understand how the binner hardware splits the photon stream into early and late photons.

    .. image:: https://static.wixstatic.com/media/bcd6ad_c4fbe0e7d57b47beafac0b091f502e97~mv2.png/v1/fill/w_600,h_491,al_c,q_85,usm_0.66_1.00_0.01,enc_avif,quality_auto/bcd6ad_c4fbe0e7d57b47beafac0b091f502e97~mv2.png
    

    Args:
        hist (torch.tensor): Input one-hot encoded photon detection cube.
        ts (torch.tensor): Time stamp tensor of the same size as hist. ts[n,m,k] = k if hist[n,m,k] = 1 else =0

    **References**
    
    [2] A. Ingle and D. Maier, "Count-Free Single-Photon 3D Imaging with Race Logic," in IEEE Transactions on Pattern Analysis and Machine Intelligence, doi: 10.1109/TPAMI.2023.3302822.

    """

    # time stamps
    self.pl.zero_(); self.pe.zero_(); self.kp = hist.sum(dim=3, keepdim=True)
    for k in range(self.N_edhbins-1):
      aidx, bidx = self.clip_right[k], self.clip_left[k]
      e1k = self.e1[..., k].unsqueeze(-1)
      edh_a = self.edh_bins[..., aidx].unsqueeze(-1)
      edh_b = self.edh_bins[..., bidx].unsqueeze(-1)
      pa = ((ts>e1k) & (ts<edh_a)).long()
      pb = ((ts>edh_b) & (ts<e1k)).long()
      self.pl[..., k] = (pa * hist).sum(dim=3)
      self.pe[..., k] = (pb * hist).sum(dim=3)

  def update_delta(self):
    r"""Method to update the difference between early photons (``pe``) and late photons (``pl``). The `delta` value is used to compute the binner update step.
    
    For a basic binner, the sign of delta is used to compute the binner update step as ``step[k+1] = sign(delta[k])``. 
    """
    self.delta = (self.pl - self.pe).to(self.device)*self.delta_mask

  def apply_edh_step(self):
    r"""Method to apply the computed step size to update the control values of respective binners.

    For the HEDHSPCs it also ensures that the child boundaries do not cross over the parent boundaries.
    """
    # hierarchical update
    for level in self.level_order_list:
      for i in level:
        idx = i-1
        new = self.e1[..., idx] + self.prev_step[..., idx]
        mask = (new > self.edh_bins[..., self.clip_left[idx]]) & (new < self.edh_bins[..., self.clip_right[idx]])
        self.e1[..., idx] = self.e1[..., idx] + self.prev_step[..., idx] * mask.float()
    self.e = self.e1.long()
  
  def set_decay_schedule(self):
    r""" Method to set the stepping schedule for the binners. 
    
    The ```decay_schedule``` contains a list of decay values for each laser cycle. Hence its length is equal to the number of laser cycles. 
    A simple example of could be to overwrite this method with the following definition

    .. code:: python

        def set_decay_schedule(self):
          self.decay_schedule = np.ones(self.N_pulses).tolist()

    """
    self.decay_schedule = []

    for i in range(self.N_levels):
      for step_size in self.step_vals:
        for k in range(int(self.N_pulses/(self.N_levels*len(self.step_vals)))):
          self.decay_schedule.append(step_size)
    
    assert len(self.decay_schedule) == self.N_pulses, "Ensure N_pulses is a multiple of %d to distribute the exposure time equally between all binners"%(self.N_levels*len(self.step_vals))
  
  def update_delta_mask(self):
    r""" Method to apply custom temporal masks to activate or deactivate
    specific binners.

    Example to ensure all boundaries are activated for all the laser cycles
    
    .. code-block:: python

      def update_delta_mask(self):
        self.delta_mask = self.delta_mask*0 + 1
    """
    
    level = self.cy_cnt // (self.N_pulses // self.N_levels)
    self.delta_mask.zero_()
    for i in self.level_order_list[level]:
      self.delta_mask[..., i-1] = 1
      if level and (self.cy_cnt % (self.N_pulses//self.N_levels)==0):
        aidx, bidx = self.clip_left[i-1], self.clip_right[i-1]
        mid = (self.edh_bins[..., aidx] + self.edh_bins[..., bidx]) * 0.5
        self.e1[..., i-1] = mid.float()

  def update_edh(self, hist):
    r"""Method to compute and apply the update step to the binners

    This method obtains the decay value for the specific cycle (cy_cnt), updates the delta_mask to choose valid binners to update at (cy_cnt),
    generates timestamp vectors from photon detection vectors, uses the timestamp vectors to compute before and after photons for each binner, 
    compute the delta (late photons - early photons)/total photons, computer the update step for each binner and apply the update step to corresponding binners.
    """

    ts, hist = self.get_ts_from_hist(hist)
    self.update_delta_mask()
    self.update_pa_pb_kp(hist, ts)
    self.update_delta()
    self.prev_step = (torch.sign(self.delta) * self.k) * self.decay_schedule[self.cy_cnt]
    self.apply_edh_step()
    self.edh_bins[...,1:-1] = self.e1
    self.cy_cnt += 1
    return self.e1
  

  def capture(self, phi_bar):
    r"""Method to generate SPC data for average incident photon flux (phi_bar) for 
    given number of laser cycles and other SPC intrinsic parameters.

    Args:
        phi_bar (torch.tensor): Average incident photon flux tensor of shape (Nr, Nc, N_tbins)

    Returns:
        captured_data (dictionary): Dictionary containing ED histogram for detected photons, the oracle and ground truth ED histograms, corresponding EW histogram tensor and 
        list of binner control values tracked by binner at each laser cycle for a pixel at ``(self.pix_r, self.pix_c)``. 
    """
    self.init_edh_params()
    phi_bar = phi_bar.permute(0, 2, 3, 1)
    edh_out=None
    for i in tqdm(range(self.N_pulses)):
      hist = self.sim_poisson_process(phi_bar)
      e1 = self.update_edh(hist)

    edh_out = self.edh_bins
    return {'edh': edh_out}
