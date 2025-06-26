import torch
import torch.nn as nn
import torch.nn.functional as F
from .UNet_base import DoubleConv
from .Quantdiffconv import build_quantizable_operator
import torch.quantization as quant

class QuantDiffDepth(nn.Module):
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
        
        # 构造量化算子
        if mode in ('diff', 'neigh', 'plus') and combine == 'concat':
            inc_out_ch = spad_out_channels*2
        else:
            inc_out_ch = spad_out_channels
            
        self.inc = nn.Sequential(
            build_quantizable_operator(
                mode,
                spad_in_channels,
                spad_out_channels,
                aggregation,
                combine
            ),
            nn.BatchNorm2d(inc_out_ch),
            nn.ReLU(inplace=True),
            DoubleConv(inc_out_ch, base_ch)
        )
        
        # 后续层（保持浮点）
        self.fc_head = nn.Sequential(
            nn.Conv2d(base_ch, fc_mid_ch, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(fc_mid_ch, 1, kernel_size=1)
        )

    def forward(self, x):
        x = self.inc(x)
        x = self.fc_head(x)
        return F.relu(x)

    # 添加PTQ专用方法
    def prepare_quantization(self):
        """准备量化: 插入Observer"""
        quant_config = quant.QConfig(
            activation=quant.default_observer.with_args(dtype=torch.quint8),
            weight=quant.default_observer.with_args(dtype=torch.qint8)
        )
        
        self.qconfig = quant_config
        torch.quantization.prepare(self, inplace=True)
    
    def calibrate(self, calibration_data):
        """校准模型: 确定激活值范围"""
        with torch.no_grad():
            for data in calibration_data:
                _ = self(data)
    
    def convert_to_quantized(self):
        """转换为量化模型"""
        torch.quantization.convert(self, inplace=True)