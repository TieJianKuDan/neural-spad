import torch
import torch.nn as nn
import torch.nn.functional as F

class DiffNeighborConv(nn.Module):
    """
    通用邻域特征算子：
      mode:
        - 'diff': 差值 x - neigh
        - 'neigh': 仅使用邻域
        - 'plus': 和值 x + neigh
      聚合方式:
        - 'max' / 'sum'
      特征融合:
        - 'add' / 'concat'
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

        # 自身卷积
        self.conv_self = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=True)

        # 邻域卷积（8组）
        self.conv_neigh = nn.Conv2d(
            in_channels,
            mid_channels,
            kernel_size=1,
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
        # 返回形状 [N, 8, C, H, W]
        return (x.unsqueeze(1) - neigh.view(x.size(0), 8, self.in_channels, x.size(2), x.size(3)))

    def _plus_feat(self, x, neigh):
        # 返回形状 [N, 8, C, H, W]
        return (x.unsqueeze(1) + neigh.view(x.size(0), 8, self.in_channels, x.size(2), x.size(3)))

    def _neigh_feat(self, x, neigh):
        # 返回形状 [N, 8, C, H, W]
        return neigh.view(x.size(0), 8, self.in_channels, x.size(2), x.size(3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.size()

        # 提取邻域像素
        patches = F.unfold(x, kernel_size=3, padding=1)       # [N, C*9, H*W]
        patches = patches.view(N, C, 9, H, W)                  # [N, C, 9, H, W]
        neigh = patches[:, :, self.nbh_idx, :, :].contiguous()

        # 输入特征构建（提前绑定的方式）
        input_feat = self.compute_input_feat(x, neigh)

        # 将邻域特征展平为 [N*8, C, H, W]
        input_feat_flat = input_feat.view(N * 8, C, H, W)
        # 卷积 + 聚合
        # 使用共享卷积处理所有邻域位置
        e8_flat = self.conv_neigh(input_feat_flat)  # [N*8, mid_channels, H, W]
        
        # 恢复形状为 [N, 8, mid_channels, H, W]
        e8 = e8_flat.view(N, 8, self.mid_channels, H, W)

        # 转置维度为 [N, mid_channels, 8, H, W] 以便聚合
        e8 = e8.permute(0, 2, 1, 3, 4).contiguous()

        f = self.aggregate(e8)

        # 自身特征 + 融合
        s = self.conv_self(x)
        return self.combine_op(f, s)

class Conv3x3(nn.Module):
    """纯3×3卷积无分支"""
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=True)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)

class Conv1x1(nn.Module):
    """纯1×1卷积无分支"""
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=True)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)

# 工厂函数：根据模式返回对应算子实例
def build_neighbor_operator(
    mode: str,
    in_channels: int,
    mid_channels: int,
    aggregation: str = 'max',
    combine: str = 'add'
) -> nn.Module:
    assert mode in ('diff', 'neigh', 'plus', 'conv3x3', 'conv1x1'), f"Unsupported mode: {mode}"
    if mode in ('diff', 'neigh', 'plus'):
        return DiffNeighborConv(in_channels, mid_channels, mode, aggregation, combine)
    elif mode == 'conv3x3':
        return Conv3x3(in_channels, mid_channels)
    elif mode == 'conv1x1':
        return Conv1x1(in_channels, mid_channels)
    else: 
        raise ValueError(f"Unknown mode: {mode}")
