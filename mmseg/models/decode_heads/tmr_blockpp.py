import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNAct(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1, d=1, groups=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(
            in_ch, out_ch, kernel_size=k, stride=s, padding=p,
            dilation=d, groups=groups, bias=False
        )
        self.bn = nn.GroupNorm(32, out_ch)
        self.act = nn.ReLU(inplace=True) if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class SpatialAttn(nn.Module):
    def __init__(self, k=7):
        super().__init__()
        p = k // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=k, padding=p, bias=False)

    def forward(self, x):
        avg = torch.mean(x, dim=1, keepdim=True)
        mx, _ = torch.max(x, dim=1, keepdim=True)
        a = torch.cat([avg, mx], dim=1)
        a = torch.sigmoid(self.conv(a))
        return x * a


class TMRBlockPP(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int = None,
        upsample: bool = False,
        scale_factor: int = 2,
        dilations=(1, 4, 8),
        se_r: int = 16,
        kernels=(3, 3, 3),
        **kwargs
    ):
        super().__init__()
        out_ch = out_ch or in_ch
        self.upsample = upsample
        self.scale_factor = scale_factor

        k1, k2, k3 = kernels

        if upsample:
            self.up_conv = ConvBNAct(in_ch, out_ch, k=3, p=1)

        self.pre = ConvBNAct(out_ch if upsample else in_ch, out_ch, k=1, p=0)

        self.b1 = ConvBNAct(out_ch, out_ch, k=k1, p=k1 // 2)
        self.b2 = ConvBNAct(out_ch, out_ch, k=k2, p=k2 // 2)
        self.b3 = ConvBNAct(out_ch, out_ch, k=k3, p=k3 // 2)

        self.fuse = ConvBNAct(out_ch * 3, out_ch, k=1, p=0, act=True)
        self.sa = SpatialAttn(k=7)

    def forward(self, x):
        if self.upsample:
            x = F.interpolate(x, scale_factor=self.scale_factor, mode='bilinear', align_corners=False)
            x = self.up_conv(x)

        x = self.pre(x)

        f1 = self.b1(x)
        f2 = self.b2(x)
        f3 = self.b3(x)

        x = torch.cat([f1, f2, f3], dim=1)
        x = self.fuse(x)
        x = self.sa(x)
        return x