import torch.nn as nn
import torch.nn.functional as F
from .UNet_base import DoubleConv
from .diffconv import build_neighbor_operator

class DiffDepth(nn.Module):
    def __init__(
        self,
        spad_in_channels=1024,
        spad_out_channels=8,
        base_ch=32,
        fc_mid_ch=16,
        mode='diff',
        aggregation='max',
        combine='add'
    ):
        super().__init__()
        # 构造邻域算子，得到 inc_out_ch
        if mode in ('diff', 'neigh', 'plus') and combine == 'concat':
            inc_out_ch = spad_out_channels*2
        else:
            inc_out_ch = spad_out_channels
        self.inc = nn.Sequential(
            build_neighbor_operator(
                mode,
                spad_in_channels,
                mid_channels=spad_out_channels,
                aggregation=aggregation,
                combine=combine
            ),
            nn.BatchNorm2d(inc_out_ch),
            nn.ReLU(inplace=True),
            DoubleConv(inc_out_ch, base_ch)
        )
        # 两层逐像素的 1×1 卷积模拟两层全连接
        self.fc_head = nn.Sequential(
            nn.Conv2d(base_ch, fc_mid_ch, kernel_size=1),  # 相当于像素通道间的第一层FC
            nn.ReLU(inplace=True),
            nn.Conv2d(fc_mid_ch, 1, kernel_size=1)  # 第二层FC输出深度
        )

    def forward(self, x):
        x = self.inc(x)
        x = self.fc_head(x)
        return F.relu(x)

