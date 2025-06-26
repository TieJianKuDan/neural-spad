import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.quantization
from torch.quantization import QuantStub, DeQuantStub

class QuantDiffNeighborConv(nn.Module):
    """
    支持量化的通用邻域特征算子
    """
    def __init__(
        self,
        in_channels: int,
        mid_channels: int,
        mode: str = 'diff',
        aggregation: str = 'max',
        combine: str = 'add'
    ):
        super().__init__()
        assert mode in ('diff', 'neigh', 'plus')
        assert aggregation in ('max', 'sum')
        assert combine in ('add', 'concat')

        self.in_channels = in_channels
        self.mid_channels = mid_channels
        # 量化存根
        self.quant = QuantStub()
        self.dequant = DeQuantStub()
        self.quant_feat = QuantStub()  # 用于卷积输入的量化
        self.quant_x = QuantStub()      # 用于自身卷积的量化
        
        # 自身卷积
        self.conv_self = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=True)

        # 邻域卷积（8组）
        self.conv_neigh = nn.Conv2d(
            in_channels * 8,
            mid_channels * 8,
            kernel_size=1,
            groups=8,
            bias=True
        )

        # 邻域处理方式提前绑定（避免 runtime if）
        if mode == 'diff':
            self.compute_input_feat = self._diff_feat
        elif mode == 'plus':
            self.compute_input_feat = self._plus_feat
        elif mode == 'neigh':
            self.compute_input_feat = self._neigh_feat
        else:
            raise ValueError(f"Unknown mode: {mode}")

        # 聚合函数绑定
        self.aggregate = (
            (lambda e8: e8.max(dim=2)[0]) if aggregation == 'max'
            else (lambda e8: e8.sum(dim=2))
        )

        # 融合函数绑定
        self.combine_op = (
            (lambda f, s: f + s) if combine == 'add'
            else (lambda f, s: torch.cat((f, s), dim=1))
        )

        # 邻域索引
        self.register_buffer('nbh_idx', torch.tensor([0,1,2,3,5,6,7,8], dtype=torch.long))

    def _diff_feat(self, x, neigh):
        return x.repeat_interleave(8, dim=1) - neigh

    def _plus_feat(self, x, neigh):
        return x.repeat_interleave(8, dim=1) + neigh

    def _neigh_feat(self, x, neigh):
        return neigh

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 量化输入激活值
        x = self.quant(x)
        
        N, C, H, W = x.size()
        # 提取邻域像素
        patches = F.unfold(x, kernel_size=3, padding=1)       # [N, C*9, H*W]
        patches = patches.view(N, C, 9, H, W)                  # [N, C, 9, H, W]
        neigh = patches[:, :, self.nbh_idx, :, :].contiguous().view(N, C * 8, H, W)
        
        # 构建输入特征并量化
        input_feat = self.compute_input_feat(x, neigh)
        input_feat = self.quant_feat(input_feat)
        
        # 卷积 + 聚合
        e8 = self.conv_neigh(input_feat).view(N, self.mid_channels, 8, H, W)
        e8 = self.dequant(e8)  # 反量化用于聚合
        f = self.aggregate(e8)
        
        # 自身特征 + 融合
        x_quant = self.quant_x(x)
        s = self.conv_self(x_quant)
        s = self.dequant(s)
        
        # 融合操作
        result = self.combine_op(f, s)
        return result

    
# 工厂函数（返回可量化算子）
def build_quantizable_operator(
    mode: str,
    in_channels: int,
    mid_channels: int,
    aggregation: str = 'max',
    combine: str = 'add'
) -> nn.Module:
    if mode in ('diff', 'neigh', 'plus'):
        op = QuantDiffNeighborConv(in_channels, mid_channels, mode, aggregation, combine)
    elif mode == 'conv3x3':
        op = Conv3x3(in_channels, mid_channels)
    elif mode == 'conv1x1':
        op = Conv1x1(in_channels, mid_channels)
    else:
        raise ValueError(f"Unknown mode: {mode}")
    
    return op
