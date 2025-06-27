import torch


class PostProcEDH:
    r"""Class for post processing the EDH data for distance estimation.
    """
    def __init__(self, Nr, Nc, N_tbins, tmax, device):
        r"""Set up the indexing arrays and common tensors for the class

        Args:
            Nr (int): Number of rows
            Nc (int): Number of columns
            device (str): Device `cpu` or `gpu`
            N_tbins (int): Number of time bins (frame)
        """
        
        self.Nr = Nr
        self.Nc = Nc
        self.N_tbins = N_tbins
        self.device = device
        self.rr, self.cc = torch.meshgrid(
            torch.arange(Nr, device=device),
            torch.arange(Nc, device=device),
            indexing='ij'
        )
        self.tmax = tmax
        

    def interp_nonuni_t(self, x1_,y1_,N, mode=1):
        r"""This function takes the x and y data values as 3D tensors and interpolates the y values along ``N`` equally spaced x values

        Args:
            x1_ (torch.tensor): Location of the mid-points of ED histogram bins. Tensor shape (B, Nr, Nc, <Num EDH bins>)
            y1_ (torch.tensor): Photon density estimate for each ED histogram bins (Inverse values of the ED histogram bin widths). Tensor shape (B, Nr, Nc, <Num EDH bins>)
            N (int): Number of equally spaced time bins to interpolate the photon density estimates
            mode (int, optional): Choose mode=0 for NN interpolation and mode = 1 for linear interpolation. Defaults to 1.

        Returns:
            x2 (torch.tensor): Location of the equally spaced interpolated mid-points of ED histogram bins. Tensor shape (B, Nr, Nc, N)
            y2 (torch.tensor): Value of the the interpolated photon density estimates of ED histogram bins. Tensor shape (B, Nr, Nc, N)
        """
        squeeze = False
        if x1_.dim() == 3:
            x1_ = x1_.unsqueeze(0)
            y1_ = y1_.unsqueeze(0)
            squeeze = True
        B, Nr, Nc, K = x1_.shape

        x2 = torch.linspace(0, self.N_tbins-1, N, device=self.device) \
            .view(1,1,1,N).expand(B, Nr, Nc, N)
        y2 = torch.zeros_like(x2)
        y2[..., -1] = y1_[..., -1]

        if mode==0:

            for i in range(K-1):
                lower = x1_[..., i].unsqueeze(-1)
                upper = x1_[..., i+1].unsqueeze(-1)
                mask = (x2 >= lower) & (x2 < upper)
                b_idx, r_idx, c_idx, z_idx = mask.nonzero(as_tuple=True)
                y2[b_idx, r_idx, c_idx, z_idx] = y1_[b_idx, r_idx, c_idx, i+1].float()

        elif mode==1:

            eps = 1e-11
            for i in range(K-1):
                lower = x1_[..., i].unsqueeze(-1)
                upper = x1_[..., i+1].unsqueeze(-1)
                mask = (x2 >= lower) & (x2 < upper)
                delta_y = y1_[..., i+1] - y1_[..., i]
                delta_x = x1_[..., i+1] - x1_[..., i] + eps
                slope = delta_y / delta_x
                intercept = y1_[..., i+1]
                b_idx, r_idx, c_idx, z_idx = mask.nonzero(as_tuple=True)
                x_sel = x2[b_idx, r_idx, c_idx, z_idx]
                x0 = x1_[b_idx, r_idx, c_idx, i+1]
                y2[b_idx, r_idx, c_idx, z_idx] = (
                    slope[b_idx, r_idx, c_idx] * (x_sel - x0) + intercept[b_idx, r_idx, c_idx]
                ).float()
        else:
            print("Choose mode=0 for NN interpolation and mode = 1 for linear interpolation")
            exit(-1)
        if squeeze:
            x2 = x2.squeeze(0)
            y2 = y2.squeeze(0)

        return x2,y2

    def edh2depth_t(self, eqbins_t, mode=0):
        r""" This is the latest depth estimation method that includes three different depth estimation methods.

        mode = 0: Rho_0 distance estimation after resampling to ``N_tbins`` number of equally spaced EDH values obtained using nearest neighbor interpolation.
        mode = 1: Rho_1 distance estimation after resampling to ``N_tbins`` number of equally spaced EDH values obtained using  linear interpolation.
        mode = 2: Naive distance estimation using narrowest bin of the EDH without any interpolation
        """

        # In case of using just a median tracking binner the median value is returned as the distance estimate for all the modes
        if eqbins_t.shape[-1] == 1:
            depth_idx = eqbins_t[..., 0]
            tof = (depth_idx.float() / self.N_tbins) * self.tmax
            depth = tof * 3e8 * 0.5 * 1e-9
            return 0, 0, depth_idx, depth

        squeeze = False
        if eqbins_t.dim() == 3:
            eqbins_t = eqbins_t.unsqueeze(0)
            squeeze = True

        e = eqbins_t.double()
        # compute widths and inverse weights
        bin_w = torch.abs(e[...,1:] - e[...,:-1])
        bin_w_inv = 1.0 / (bin_w + 1e-10)
        bin_idx = e[...,:-1] + 0.5*bin_w - 0.5

        # print("torch.zeros((self.Nr, self.Nc,1), device=self.device)",torch.zeros((self.Nr, self.Nc,1), device=self.device))
        # print("bin_idx_", bin_idx_)
        # print("torch.ones((self.Nr, self.Nc,1), device=self.device)*self.N_tbins)", torch.ones((self.Nr, self.Nc,1), device=self.device)*self.N_tbins)
        
        zeros = torch.zeros(e.shape[0], self.Nr, self.Nc, 1, device=self.device, dtype=bin_idx.dtype)
        onesN = torch.full((e.shape[0], self.Nr, self.Nc, 1), self.N_tbins, device=self.device, dtype=bin_idx.dtype)
        bin_idx = torch.cat((zeros, bin_idx, onesN), dim=3)
        first_inv = bin_w_inv[..., :1]
        last_inv = bin_w_inv[..., -1:].clone()
        bin_w_inv = torch.cat((first_inv, bin_w_inv, last_inv), dim=3)

        if mode in (0, 1):
            # interpolate to uniform grid
            bin_idx_interp, bin_w_inv_interp = self.interp_nonuni_t(
                bin_idx, bin_w_inv, self.N_tbins, mode
            )
            # find best bin per pixel
            idx_temp = torch.argmax(bin_w_inv_interp, dim=3)
            depth_idx = torch.gather(bin_idx_interp, 3, idx_temp.unsqueeze(-1)).squeeze(-1)
            tof = depth_idx.float() / self.N_tbins * self.tmax
            depth = tof * 3e8 * 0.5 * 1e-9
            out_inv, out_idx = bin_w_inv_interp, bin_idx_interp
        
        elif mode == 2:
            idx_temp = torch.argmax(bin_w_inv, dim=3)
            depth_idx = torch.gather(bin_idx, 3, idx_temp.unsqueeze(-1)).squeeze(-1)
            tof = depth_idx.float() / self.N_tbins * self.tmax * 1e-9
            depth = tof * 3e8 * 0.5
            out_inv, out_idx = bin_w_inv, bin_idx

        else:
            print("Incorrect mode selected!! choose 0 or 1")
            exit(-1)
        if squeeze:
            out_inv = out_inv.squeeze(0)
            out_idx = out_idx.squeeze(0)
            depth_idx = depth_idx.squeeze(0)
            depth = depth.squeeze(0)

        return out_inv, out_idx, depth_idx, depth