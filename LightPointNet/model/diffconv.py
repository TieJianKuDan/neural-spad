import torch
import torch.nn as nn
import torch.nn.functional as F

class DiffNeighborConv(nn.Module):
    """
    邻域差值算子：
      1) unfold + 差值
      2) grouped 1×1 卷积
      3) 聚合（max 或 sum）
      4) 自身像素 1×1 卷积
      5) 特征融合（add 或 concat）
    无额外运行时分支：所有逻辑在 __init__ 时绑定。
    """
    def __init__(
        self,
        in_channels: int,
        mid_channels: int,
        aggregation: str = 'max',
        combine: str = 'add'
    ):
        super().__init__()
        assert aggregation in ('max', 'sum')
        assert combine in ('add', 'concat')
        self.in_channels = in_channels
        self.mid_channels = mid_channels

        # 1×1 自身分支
        self.conv_self = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=True)
        # 1×1 差值分支(8组)
        self.conv_diff = nn.Conv2d(
            in_channels * 8,
            mid_channels * 8,
            kernel_size=1,
            groups=8,
            bias=True
        )
        # 聚合函数和融合函数在 __init__ 绑定，运行时无分支
        if aggregation == 'max':
            self.aggregate = lambda e8: e8.max(dim=2)[0]
        else:
            self.aggregate = lambda e8: e8.sum(dim=2)

        if combine == 'add':
            self.combine_op = lambda f, s: f + s
        else:
            self.combine_op = lambda f, s: torch.cat((f, s), dim=1)

        # 索引用于挑选8个邻域
        self.register_buffer('nbh_idx', torch.tensor([0,1,2,3,5,6,7,8], dtype=torch.long))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, C, H, W)
        N, C, H, W = x.size()
        # extract 3×3 patches: (N, C*9, H*W)
        patches = F.unfold(x, kernel_size=3, padding=1)
        patches = patches.view(N, C, 9, H, W)
        # select 8 neighbors and reshape
        neigh = patches[:, :, self.nbh_idx, :, :].contiguous().view(N, C * 8, H, W)
        # compute diff and conv
        diff = x.repeat_interleave(8, dim=1) - neigh
        e8 = self.conv_diff(diff).view(N, self.mid_channels, 8, H, W)
        # aggregate and combine
        f = self.aggregate(e8)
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
    assert mode in ('diff', 'conv3x3', 'conv1x1'), f"Unsupported mode: {mode}"
    if mode == 'diff':
        return DiffNeighborConv(in_channels, mid_channels, aggregation, combine)
    if mode == 'conv3x3':
        return Conv3x3(in_channels, mid_channels)
    # mode == 'conv1x1'
    return Conv1x1(in_channels, mid_channels)
