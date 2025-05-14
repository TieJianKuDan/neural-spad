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

# ---- UNet with Neighbor Operator Integration ----
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.net(x)

class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.pool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_ch, out_ch)
        )
    def forward(self, x):
        return self.pool_conv(x)

class Up(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_ch, out_ch)
    def forward(self, x1, x2):
        x1 = self.up(x1)
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)

class UNetClassifier(nn.Module):
    def __init__(
        self,
        n_classes=10,
        in_channels=1024,
        base_ch=32,
        spad_channels=8,
        mode='diff',
        aggregation='max',
        combine='add'
    ):
        super().__init__()
        # 构造邻域算子，得到 inc_out_ch
        self.neighbor_op = build_neighbor_operator(
            mode,
            in_channels,
            mid_channels=spad_channels,
            aggregation=aggregation,
            combine=combine
        )
        inc_out_ch = spad_channels if combine=='add' else spad_channels*2

        self.inc = nn.Sequential(
            self.neighbor_op,
            nn.BatchNorm2d(inc_out_ch),
            nn.ReLU(inplace=True),
            DoubleConv(inc_out_ch, base_ch)
        )
        self.down1 = Down(base_ch, base_ch*2)
        self.down2 = Down(base_ch*2, base_ch*4)
        self.down3 = Down(base_ch*4, base_ch*8)
        self.down4 = Down(base_ch*8, base_ch*16)
        self.up1 = Up(base_ch*16, base_ch*8)
        self.up2 = Up(base_ch*8, base_ch*4)
        self.up3 = Up(base_ch*4, base_ch*2)
        self.up4 = Up(base_ch*2, base_ch)
        self.global_pool = nn.AdaptiveAvgPool2d((1,1))
        self.classifier = nn.Linear(base_ch, n_classes)

    def forward(self, x):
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

