import torch
import torch.nn as nn
from .diffconv import build_neighbor_operator
from .UNet_base import DoubleConv


class UNet_SPAD(nn.Module):
    def __init__(
        self,
        original_model,
        spad_in_channels=1024,
        base_ch=32,
        spad_out_channels=8,
        mode='diff',
        aggregation='max',
        combine='add'
    ):
        super().__init__()
        # 构造邻域算子，得到 inc_out_ch
        inc_out_ch = spad_out_channels if combine=='add' else spad_out_channels*2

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
        # 保留原始模型的其他部分
        self.down1 = original_model.down1
        self.down2 = original_model.down2
        self.down3 = original_model.down3
        self.down4 = original_model.down4
        self.up1 = original_model.up1
        self.up2 = original_model.up2
        self.up3 = original_model.up3
        self.up4 = original_model.up4
        self.global_pool = original_model.global_pool
        self.classifier = original_model.classifier

    def forward(self, x):
        # 保持原始的前向传播逻辑
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        x = self.global_pool(x)
        x = torch.flatten(x, 1)
        logits = self.classifier(x)
        return logits

