import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.transient_loaders import TransientGenerator
from SPCSim.sensors.dtof import HEDH
from SPCSim.postproc.edh_postproc import PostProcEDH
from utils import get_dataloader
from tqdm import tqdm
import torch
import numpy as np
from PIL import Image

import argparse

# Set correct path to NYUv2 dataset folder
dataset_config = {
    'data':{
        'name':'sund',
        'data_dir': '/login_home1/hanmeng1/Documents/neural-spad//LightPointNet/data/SUNRGBD/Depth',
    },
    'train':{
        'batch_size':40,
        'num_workers':16
    }
}

parser = argparse.ArgumentParser()
parser.add_argument('--alpha_sig', type=float, default=0.1, help='Set the alpha_sig parameter')
parser.add_argument('--N_pulses', type=int, default=5000, help='Set the N_pulses parameter')
parser.add_argument('--device', type=int, default=0, help='gpu divice number')
parser.add_argument('--stages', type=int, default=8, help='stages number')
args = parser.parse_args()

full_command = "python " + " ".join(sys.argv)
print(full_command)

# 使用
print("alpha_sig:", args.alpha_sig)
print("N_pulses:", args.N_pulses)
print("device:", args.device)
print("edh_bins:", args.stages)

torch.cuda.set_device(args.device)

# range每1000为一组，一共5050分为5组（第5组1050条）
dataloader = get_dataloader(dataset_config, train=False)

Nr, Nc = [120,160]
device = "cuda"
N_tbins=1024
tmax=80
FWHM=0.317925
N_pulses=args.N_pulses
seed_val=43
alpha_sig=args.alpha_sig
alpha_bkg=1 - alpha_sig
edh_bins=args.stages

pbar = tqdm(dataloader, leave=False)

correct = 0.0
total = 0

def compute_metrics(outputs, targets):
    if outputs.ndim == 3:
        outputs = outputs.unsqueeze(1)
    valid_mask = (targets > 0)
    num_valid = valid_mask.sum(dim=[1, 2, 3])  # 每张图的有效像素数
    mse = ((outputs - targets) ** 2)
    mse = mse * valid_mask  # 只计算有效区域
    mse_sum = mse.sum(dim=[1, 2, 3])
    per_image_mse = mse_sum / num_valid
    per_image_rmse = torch.sqrt(per_image_mse)

    return per_image_rmse.sum().item()

def save_png(tensor, filePath):
    arr = tensor.cpu().numpy()
    # 推荐先把无效值（如负值或极大值）处理为0或某个合适的无效码
    arr[arr < 0] = 0

    # 归一化到 [0, 65535]
    arr_max = arr.max() if arr.max() > 0 else 1.0
    arr_norm = (arr / arr_max * 65535).astype(np.uint16)

    Image.fromarray(arr_norm).save(f"{filePath}.png")

batch_size = dataset_config['train']['batch_size']

with torch.no_grad():

    spc1 = HEDH(Nr, Nc, N_pulses, device, N_tbins, edh_bins, seed = seed_val, tmax=tmax)
    tr_gen = TransientGenerator(N_tbins = N_tbins, tmax = tmax, FWHM = FWHM)
    postproc = PostProcEDH(Nr, Nc, N_tbins, tmax, device)

    for inputs, groundTrues in pbar:
        # print("groundTrues.shape =", groundTrues.shape)

        # print(f"  GroundTrues sampled_indices[59:62, 79:82]:\n", (inputs[0, 0, 59:62, 79:82] / (tmax * 0.15 / 1024)).int())

        inputs, groundTrues = inputs.to(device), groundTrues.to(device)
        albedo = torch.ones_like(inputs)

        phi_bar = tr_gen.get_transient(inputs, albedo,albedo,torch.tensor(alpha_sig),torch.tensor(alpha_bkg))

        phi_bar = torch.where(torch.logical_or(phi_bar <= 0, torch.isnan(phi_bar)), torch.tensor(0), phi_bar)
        
        phi_bar = phi_bar.to(device)

        # Capture method runs the HEDH binners for N_pulses based on the input true transient (phi_bar)
        captured_data1 = spc1.capture(phi_bar)

        depth_data = captured_data1["depth_image"]

        # save the depth_data and groundTrues
        # save_png(depth_data, "depth_data")
        # save_png(groundTrues, "grountTrue")
        
        rmse_val = compute_metrics(depth_data, groundTrues)
        
        correct += rmse_val
        total+=groundTrues.shape[0]

        pbar.set_postfix({'RMSE_sum': correct, 'count': total, 'avg_RMSE': correct/total if total > 0 else float('nan')})
        

acc = correct / total
print(f'N_pulses:{N_pulses}, alpha_sig:{alpha_sig}, acc:{acc}, edh_bins:{edh_bins}, correctCnt: {correct}, total: {total}')
