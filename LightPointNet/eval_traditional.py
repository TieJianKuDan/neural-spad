import argparse
import torch
import os
import sys
import shutil
from datetime import datetime
import re
from tqdm import tqdm
from utils import SpadEncoder, load_config
from utils import get_dataloader
from train import get_loss, get_task_handler

device = "cuda" if torch.cuda.is_available() else "cpu"
# device = "cpu"

def parse_args():
    parser = argparse.ArgumentParser(description='Eval tradition method on SPAD data')
    parser.add_argument('--config', type=str, required=True, help='Path to config YAML file')
    parser.add_argument('--device', type=int, default=0, help='gpu divice number')
    parser.add_argument('--alpha_sig', type=float, default=0.1, help='alpha_sig number')
    return parser.parse_args()

class EWH():
    def __init__(self, config):
        self.distPerBin = config['tmax']*0.15/config['N_ewhbins']
        
    def compute(self, histogram: torch.Tensor, window_size = 5) -> torch.Tensor:
        # input:
        #   histogram: [B, 1024, H, W]
        # output:
        #   depth: [B, 1, H, W]
        B, N_bins, H, W = histogram.shape
        half_window = window_size // 2

        # Step 1: 找到主峰位置 [B, 1, H, W]
        peak_idx = histogram.argmax(dim=1, keepdim=True)    # [B, 1, H, W]

        # Step 2: 构造每个像素的bin索引 [1, N_bins, 1, 1]
        bins = torch.arange(N_bins, device=histogram.device).view(1, N_bins, 1, 1)

        # Step 3: 生成窗口mask
        # window_mask: [B, N_bins, H, W]
        window_mask = (
            (bins >= (peak_idx - half_window)) &
            (bins <= (peak_idx + half_window))
        )

        # Step 4: 局部质心计算
        hist_window = histogram * window_mask.float()           # [B, N_bins, H, W]
        bins_float = bins.expand(B, N_bins, H, W).float()

        weighted_sum = (hist_window * bins_float).sum(dim=1, keepdim=True)  # [B, 1, H, W]
        total_sum = hist_window.sum(dim=1, keepdim=True) + 1e-6

        center_bin = weighted_sum / total_sum   # [B, 1, H, W]
        # 如果需要和原来一样加0.5
        center_bin = center_bin + 0.5

        depth = center_bin * self.distPerBin    # [B, 1, H, W]
        return depth

class EDH:
    r"""Class for post processing the EDH data for distance estimation.
    """
    def __init__(self, config, device):
        r"""Set up the indexing arrays and common tensors for the class

        Args:
            Nr (int): Number of rows
            Nc (int): Number of columns
            device (str): Device `cpu` or `gpu`
            N_tbins (int): Number of time bins (frame)
        """
        
        self.Nr = 120
        self.Nc = 160
        self.N_tbins = config['N_tbins']
        self.device = device
        self.rr,self.cc  = torch.meshgrid(torch.linspace(0,self.Nr-1,self.Nr), 
                                          torch.linspace(0,self.Nc-1,self.Nc), indexing='ij')
        self.rr = self.rr.to(device = self.device,
                                            dtype = torch.long)
        self.cc = self.cc.to(device = self.device,
                                            dtype = torch.long)
        self.tmax = config['tmax']
        

    def interp_nonuni_t(self, x1_,y1_,N, mode=1):
        r"""This function takes the x and y data values as 3D tensors and interpolates the y values along ``N`` equally spaced x values

        Args:
            x1_ (torch.tensor): Location of the mid-points of ED histogram bins. Tensor shape (Nr, Nc, <Num EDH bins>)
            y1_ (torch.tensor): Photon density estimate for each ED histogram bins (Inverse values of the ED histogram bin widths). Tensor shape (Nr, Nc, <Num EDH bins>)
            N (int): Number of equally spaced time bins to interpolate the photon density estimates
            mode (int, optional): Choose mode=0 for NN interpolation and mode = 1 for linear interpolation. Defaults to 1.

        Returns:
            x2 (torch.tensor): Location of the equally spaced interpolated mid-points of ED histogram bins. Tensor shape (Nr, Nc, N)
            y2 (torch.tensor): Value of the the interpolated photon density estimates of ED histogram bins. Tensor shape (Nr, Nc, N)
        """
        
        Nr, Nc = x1_.shape[:2]
        x2 = torch.linspace(0,self.N_tbins-1,N).repeat((Nr,Nc,1)).to(self.device)
        
        y2 = x2*0.0
        y2[:,:,-1] = y1_[:,:,-1]


        if mode==0:

            for i in range(x1_.shape[-1]-1):
                mask1_ = x2>= x1_[:,:,i].reshape(x1_.shape[0],x1_.shape[1],1)
                mask3_ = x2<x1_[:,:,i+1].reshape(x1_.shape[0],x1_.shape[1],1)
                mask_ = mask1_*mask3_
                x_,y_,z_ = torch.nonzero(mask_, as_tuple=True)
                y2[x_,y_,z_] = y1_[x_,y_,i+1].to(torch.float)

        elif mode==1:

            for i in range(x1_.shape[-1]-1):
                mask1_ = x2>= x1_[:,:,i].reshape(x1_.shape[0],x1_.shape[1],1)
                mask3_ = x2<x1_[:,:,i+1].reshape(x1_.shape[0],x1_.shape[1],1)
                mask_ = mask1_*mask3_
                x_,y_,z_ = torch.nonzero(mask_, as_tuple=True)
                m_ = (y1_[x_,y_,i+1] - y1_[x_,y_,i])/(x1_[x_,y_,i+1] - x1_[x_,y_,i] + 0.00000000000001)
                y2[x_,y_,z_] = (m_*(x2[x_,y_,z_] - x1_[x_,y_,i+1]) + y1_[x_,y_,i+1]).to(torch.float)
        else:
            print("Choose mode=0 for NN interpolation and mode = 1 for linear interpolation")
            exit(-1)

        return x2,y2

    def compute(self, eqbins):
        # input: eqbins: [B, H, W, Bins]
        # output: depths: [B, 1, H, W]

        depth_batches = []
        for eqbin in eqbins: 

            depth = self.edh2depth_t(eqbin, mode=0)  # 期望输出 [1, H, W]
    
            depth_batches.append(depth)

        # 堆叠所有 batch，形成 [B, 1024, H, W] 的输出
        return torch.stack(depth_batches, dim=0).unsqueeze(1)   # PyTorch

    def edh2depth_t(self, eqbins_t, mode=0):
        r""" This is the latest depth estimation method that includes three different depth estimation methods.

        mode = 0: Rho_0 distance estimation after resampling to ``N_tbins`` number of equally spaced EDH values obtained using nearest neighbor interpolation.
        mode = 1: Rho_1 distance estimation after resampling to ``N_tbins`` number of equally spaced EDH values obtained using  linear interpolation.
        mode = 2: Naive distance estimation using narrowest bin of the EDH without any interpolation
        """

        # In case of using just a median tracking binner the median value is returned as the distance estimate for all the modes
        if eqbins_t.shape[-1] == 1:
            depth_idx_ = eqbins_t[:,:,0]
            tof_ = (depth_idx_*1.0/self.N_tbins)*self.tmax
            depth_ = tof_*3e8*0.5*1e-9
            return 0, 0, depth_idx_, depth_  

        
        e_= (eqbins_t*1.0).to(torch.double)
        
        bin_w_ = torch.abs(torch.diff(e_, axis=-1))
        bin_w_inv_ = 1.0/(bin_w_+0.0000000001)
        bin_idx_ = (e_[:,:,:-1] + 0.5*bin_w_ -0.5)

        # print("torch.zeros((self.Nr, self.Nc,1), device=self.device)",torch.zeros((self.Nr, self.Nc,1), device=self.device))
        # print("bin_idx_", bin_idx_)
        # print("torch.ones((self.Nr, self.Nc,1), device=self.device)*self.N_tbins)", torch.ones((self.Nr, self.Nc,1), device=self.device)*self.N_tbins)
        
        bin_idx_ = torch.concat((torch.zeros((self.Nr, self.Nc,1), device=self.device), bin_idx_, torch.ones((self.Nr, self.Nc,1), device=self.device)*self.N_tbins), -1)
        bin_w_inv_ = torch.cat((bin_w_inv_[:,:,0].view(self.Nr,self.Nc,1), bin_w_inv_, bin_w_inv_[:,:,-1].view(self.Nr,self.Nc,1)), -1)

        if mode == 0:
            bin_idx_, bin_w_inv_ = self.interp_nonuni_t(bin_idx_,bin_w_inv_,self.N_tbins, mode=0)
            
            idx_temp_ = torch.argmax(bin_w_inv_, axis=2).cpu().numpy()
            depth_idx_ = torch.tensor(bin_idx_.cpu().numpy()[self.rr.cpu().numpy(),self.cc.cpu().numpy(),idx_temp_[self.rr.cpu().numpy(),self.cc.cpu().numpy()]])
            
            tof_ = (depth_idx_*1.0/self.N_tbins)*self.tmax

            depth_ = tof_*3e8*0.5*1e-9
            
        elif mode == 1:
            bin_idx_, bin_w_inv_ = self.interp_nonuni_t(bin_idx_,bin_w_inv_,self.N_tbins, mode=1)
            
            idx_temp_ = torch.argmax(bin_w_inv_, axis=2).cpu().numpy()
            depth_idx_ = torch.tensor(bin_idx_.cpu().numpy()[self.rr.cpu().numpy(),self.cc.cpu().numpy(),idx_temp_[self.rr.cpu().numpy(),self.cc.cpu().numpy()]])
            
            tof_ = (depth_idx_*1.0/self.N_tbins)*self.tmax

            depth_ = tof_*3e8*0.5*1e-9
        
        elif mode ==2:
            idx_temp_ = torch.argmax(bin_w_inv_, axis=2)
            depth_idx_ = bin_idx_[self.rr.cpu().numpy(),
                                  self.cc.cpu().numpy(),
                                  idx_temp_[self.rr.cpu().numpy(),
                                            self.cc.cpu().numpy()].cpu().numpy()]
            tof_ = (depth_idx_.clone().to(torch.float)/self.N_tbins)*self.tmax*1e-9
            depth_ = tof_*3e8*0.5
            
        else:
            print("Incorrect mode selected!! choose 0 or 1")
            exit(-1)


        return depth_
    

def get_traditional_method(method, config):
    assert method in ['argmax', 'edh', 'ssc']
    if method == 'argmax':
        return EWH(config)
    elif method == 'edh':
        return EDH(config, device)
    



def main():
    args = parse_args()
    config = load_config(args.config)
    config['spcsim']['alpha_sig'] = args.alpha_sig
    config['spcsim']['alpha_bkg'] = 1 - args.alpha_sig
    print(config)

    torch.cuda.set_device(args.device)
    current_time = datetime.now().strftime("%Y-%m-%d-%H_%M")
    log_dir = os.path.join(config['train']['log_dir'], current_time)

    os.makedirs(log_dir, exist_ok=True)

    config_dst = os.path.join(log_dir, 'config.yaml')
    shutil.copy2(args.config, config_dst)

    spad_encoder = SpadEncoder(config['spcsim'], config['train']['batch_size'], device) if config['spcsim']['enable'] else None
    acc_computer = get_task_handler(config['task'])
    test_loader = get_dataloader(config, train=False)
    loss_computer = get_loss(config['train'])

    method = get_traditional_method(config['method'], config['spcsim'])

    test_loss, test_acc = evaluate(method, spad_encoder, test_loader, loss_computer, acc_computer)
    print(f'>> Eval Result - Loss: {test_loss:.4f}, Acc: {test_acc:.4f}')


def evaluate(method, spad_encoder, dataloader, loss_computer, acc_computer):
    running_loss = 0.0
    correct = total = 0
    desc = "Testing"
    pbar = tqdm(dataloader, desc=desc, leave=False)

    with torch.no_grad():
        for inputs, groundTrues in pbar:
            inputs, groundTrues = inputs.to(device), groundTrues.to(device)
            encoded_inputs = spad_encoder.encode(inputs) if spad_encoder else inputs

            outputs = method.compute(encoded_inputs).to(device)
            loss = loss_computer(outputs, groundTrues)

            running_loss += loss.item() * inputs.size(0)
            correct += acc_computer.compute_metrics(outputs, groundTrues)

            total += groundTrues.size(0)

            avg_loss = running_loss / total
            acc = correct / total

            pbar.set_postfix(loss=f"{avg_loss:.4f}", acc=f"{acc:.4f}")
    
        pbar.close()
    return running_loss/total, correct/total

if __name__ == '__main__':
    full_command = "python " + " ".join(sys.argv)
    print(full_command)
    main()