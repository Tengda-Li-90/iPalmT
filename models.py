import torch
import torch.nn as nn
import torch.nn.functional as F

class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super(SEBlock, self).__init__()
        self.fc1 = nn.Linear(channels, channels // reduction)
        self.fc2 = nn.Linear(channels // reduction, channels)

    def forward(self, x):
        # x: [B, C, H, W]
        b, c, _, _ = x.size()
        y = x.view(b, c, -1).mean(dim=2)          # global average pooling
        y = F.relu(self.fc1(y))
        y = torch.sigmoid(self.fc2(y)).view(b, c, 1, 1)
        return x * y

class ConvBranch(nn.Module):
    def __init__(self, in_channels, layer_info, out_channels):
        super(ConvBranch, self).__init__()
        layers = []
        prev = in_channels
        # layer_info: list of (kh, kw) tuples
        for kernel in layer_info:
            # 支持两种写法：int 或 (kh, kw)
            if isinstance(kernel, int):
                kh, kw = kernel, kernel
            else:
                kh, kw = kernel

            ph, pw = kh // 2, kw // 2
            layers += [
                nn.Conv2d(prev, out_channels,
                          kernel_size=(kh, kw),
                          padding=(ph, pw)),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            ]
            prev = out_channels

        self.conv = nn.Sequential(*layers)
        self.se   = SEBlock(out_channels)
        self.pool = nn.AdaptiveMaxPool2d((1, 1))

    def forward(self, x):
        x = self.conv(x)
        x = self.se(x)
        x = self.pool(x)
        return x.view(x.size(0), -1)


class iPalmT(nn.Module):
    def __init__(self, in_channels=1, out_features=1):
        super(iPalmT, self).__init__()

        self.branches = nn.ModuleList([
            # 第一条支路：3×21 → 3×1 → 3×1
            ConvBranch(in_channels,
                       layer_info=[(3,21), (3,1), (3,1)],
                       out_channels=64),
            # 第二条支路：5×21 → 5×1 → 5×1
            ConvBranch(in_channels,
                       layer_info=[(5,21), (5,1), (5,1)],
                       out_channels=64),
        ])
        # …后面不用改…

        total_c = 64 * len(self.branches)  # = 64 * 2 = 128

        # --- 全连接隐藏层维度固定为512 和 128 ---
        self.fc1  = nn.Linear(total_c, 512)
        self.bn1  = nn.BatchNorm1d(512)
        self.dropout1 = nn.Dropout(p=0.5)

        self.fc2  = nn.Linear(512, 128)
        self.bn2  = nn.BatchNorm1d(128)
        self.dropout2 = nn.Dropout(p=0.5)

        self.fc3  = nn.Linear(128, out_features)
        # no activation here (logits output)

    def forward(self, x):
        # x: [B, 1, H, W]
        feats = [branch(x) for branch in self.branches]  
        x0 = torch.cat(feats, dim=1)       # [B, total_c]
        res = x0                           # residual

        x = F.relu(self.bn1(self.fc1(x0)))
        x = self.dropout1(x)

        x = F.relu(self.bn2(self.fc2(x)))
        x = self.dropout2(x)

        x = self.fc3(x)
        # 如果残差维度不匹配，则做一次线性映射
        if res.size(1) != x.size(1):
            proj = nn.Linear(res.size(1), x.size(1)).to(x.device)
            res = proj(res)
        x = x + res
        return x.squeeze(-1)               # [B], 二分类 logits
