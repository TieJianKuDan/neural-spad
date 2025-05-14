import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from SPCSim.data_loaders.rgbd_loaders import NYULoader1
from SPCSim.data_loaders.transient_loaders import TransientGenerator
from SPCSim.sensors import BaseEWHSPC

colormap = [[0, 0, 0],
            [1, 1, 1],
            [2, 2, 2],
            [3, 3, 3],
            [4, 4, 4],
            [5, 5, 5],
            [6, 6, 6],
            [7, 7, 7],
            [8, 8, 8],
            [9, 9, 9],
            [10, 10, 10],
            [11, 11, 11],
            [12, 12, 12],
            [13, 13, 13],
            [14, 14, 14],
            [15, 15, 15],
            [16, 16, 16],
            [17, 17, 17],
            [18, 18, 18],
            [19, 19, 19],
            [20, 20, 20],
            [21, 21, 21],
            [22, 22, 22],
            [23, 23, 23],
            [24, 24, 24],
            [25, 25, 25],
            [26, 26, 26],
            [27, 27, 27],
            [28, 28, 28],
            [29, 29, 29],
            [30, 30, 30],
            [31, 31, 31],
            [32, 32, 32],
            [33, 33, 33],
            [34, 34, 34],
            [35, 35, 35],
            [36, 36, 36],
            [37, 37, 37],
            [38, 38, 38],
            [39, 39, 39],
            [40, 40, 40]]

def image2label(image, colormap):
    # 将标签转化为每个像素值为一类数据
    cm2lbl = np.zeros(256**3)
    for i,cm in enumerate(colormap):
        cm2lbl[(cm[0]*256+cm[1]*256+cm[2])] = i
    # 对一张图像转换
    image = np.array(image, dtype="int64")
    ix = (image[:,:,0]*256+image[:,:,1]*256+image[:,:,2])
    image2 = cm2lbl[ix]
    return image2

class NYUv2Dataset(Dataset):
    def __init__(self,
                 csv_file_pth="/root/shared-nvme/nyuv2-python-toolkit/NYUv2/train.csv",
                 root_pth="/root/shared-nvme/nyuv2-python-toolkit/",
                 # 以下为扫描参数
                 shape = [256,256],  # 图像大小
                 N_tbins = 1024,     # 总Bin数量
                 tmax = 20,          # 扫描的最长时间 ns
                 FWHM = 0.317925,    # 半波峰宽度
                 N_pulses = 5000,    # 扫描次数
                 N_ewhbins = 32,     # N_tbins平均分成的（更大的）等宽bin数量
                 seed_val = 43,      # 随机种子
                 alpha_sig = 0.5,    # signal alpha，越高越强
                 alpha_bkg = 5.0,    # background alpha，越高越强
                 device="cuda"):

        self.root_pth = root_pth
        self.df = pd.read_csv(csv_file_pth, header=0)
        # Set the image resolution for the RGB-D frames
        self.nyu_data = NYULoader1(256,256)

        self.Nr, self.Nc = shape
        self.N_tbins = N_tbins
        self.tmax = tmax
        self.FWHM = FWHM
        self.N_pulses = N_pulses      
        self.N_ewhbins = N_ewhbins    
        self.seed_val = seed_val      
        self.alpha_sig = alpha_sig    
        self.alpha_bkg = alpha_bkg

        self.device = device

        self.tr_gen = TransientGenerator(Nr = self.Nr, Nc = self.Nc, N_tbins = N_tbins, tmax = tmax, FWHM = FWHM)
        self.spc1 = BaseEWHSPC(self.Nr, self.Nc, N_pulses, device, N_tbins, N_ewhbins, seed=seed_val)
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        rgb_pth = self.root_pth+self.df['image'][idx]
        dist_pth = self.root_pth+self.df['depth'][idx]
        # Access an RGB-D frame using the get_data method
        data = self.nyu_data.get_data(rgb_pth, dist_pth, rgb_pth, rgb_pth)
        print("albedo:", data["albedo"]*1.0/255.0)
        # Using the get function to generate the transient
        # for a given distance, albedo, intensity, and illumination condition
        phi_bar = self.tr_gen.get_transient(data["gt_dist"]/100, # NOTE: the true distance is in meters and depends on tmax
                                       data["albedo"]*1.0/255.0,  # 反照率（取值参考等深模型）
                                       data["albedo"]*1.0/255.0,  # 强度（取值参考等深模型）
                                       torch.tensor(self.alpha_sig),
                                       torch.tensor(self.alpha_bkg))
        
        loc = torch.where(phi_bar != phi_bar)
        phi_bar[ loc ] = 0
        captured_data = self.spc1.capture(phi_bar)
        ewh_data = captured_data["ewh"].to(self.device)

        seg13_pth = self.root_pth + self.df['seg13'][idx]
        seg13_data = self.nyu_data.load_rgb(seg13_pth)
        seg13_label = torch.from_numpy(image2label(seg13_data, colormap)) # 把数组转换成张量，且二者共享内存，对张量进行修改比如重新赋值，那么原始数组也会相应发生改变
        return (ewh_data, seg13_label, data['gt_dist'])

if __name__ == "__main__":
    # 使用DataLoader加载自定义数据集my_dataset
    nyuv2_train = NYUv2Dataset(csv_file_pth=r"/root/shared-nvme/nyuv2-python-toolkit/NYUv2/train.csv")
    nyuv2_val = NYUv2Dataset(csv_file_pth=r"/root/shared-nvme/nyuv2-python-toolkit/NYUv2/test.csv")
                        
    train_loader = DataLoader(nyuv2_train, batch_size=2, shuffle=True, num_workers=0)
    val_loader = DataLoader(nyuv2_val, batch_size=2, shuffle=True, num_workers=0)
    # 检查训练数据集的一个batch的样本的维度是否正确
    for step,(b_x,b_y, b_dist) in enumerate(train_loader):
        if step > 0:
            break

    from matplotlib import pyplot as plt
    # 输出训练图像的尺寸和标签的尺寸，以及接受类型
    # print("Train数据：",b_x)
    # print("Train标签：",b_y)
    #
    print("b_x.shape:",b_x.shape)
    print("b_y.shape:",b_y.shape)
    
    # 可视化一个batch的图像，检查数据预处理是否正确
    b_x_numpy = b_x.cpu().data.numpy()
    # plt.imshow(b_x_numpy)
    # plt.show()

    print(b_x_numpy.shape)

    b_y_numpy = b_y.data.numpy()
    plt.imshow(b_y_numpy[0])
    plt.show()

    print(np.max(b_y_numpy))

    b_dist_numpy = b_dist.cpu().data.numpy()
    plt.imshow(b_dist_numpy[0])
    plt.show()


