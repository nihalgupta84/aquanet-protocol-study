"""AquaNet-V3 and its two neck modules, plus the parameter-matched control.

MSRB and CSAB are the two proposed contributions. Both are null-to-negative in the
factorial reported in the paper; the code is kept because a negative result that cannot be
re-run is not a result.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class MSRB(nn.Module):
    """Multi-scale residual block: 1x1, 3x3, dilated 3x3 and pooled-context branches.

    At (1024 -> 512) this block holds 3,407,872 convolution weights and 3,072 batch-norm
    affine parameters. Those counts are what `MatchedNeck` reproduces.
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()
        branch = out_channels // 4
        self.b1 = nn.Sequential(
            nn.Conv2d(in_channels, branch, 1, bias=False),
            nn.BatchNorm2d(branch), nn.ReLU(inplace=True))
        self.b2 = nn.Sequential(
            nn.Conv2d(in_channels, branch, 3, padding=1, bias=False),
            nn.BatchNorm2d(branch), nn.ReLU(inplace=True))
        self.b3 = nn.Sequential(
            nn.Conv2d(in_channels, branch, 3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(branch), nn.ReLU(inplace=True))
        self.b4 = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(in_channels, branch, 1, bias=False),
            nn.BatchNorm2d(branch), nn.ReLU(inplace=True))
        self.fuse = nn.Sequential(
            nn.Conv2d(branch * 4, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels))
        self.shortcut = nn.Sequential()
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, bias=False),
                nn.BatchNorm2d(out_channels))
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        h, w = x.shape[2:]
        b4 = F.interpolate(self.b4(x), size=(h, w), mode='nearest')
        cat = torch.cat([self.b1(x), self.b2(x), self.b3(x), b4], dim=1)
        return self.relu(self.fuse(cat) + self.shortcut(x))


class CSAB(nn.Module):
    """Channel-then-spatial attention, following the CBAM formulation."""

    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        reduced = max(channels // reduction, 8)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, reduced, 1, bias=False), nn.ReLU(inplace=True),
            nn.Conv2d(reduced, channels, 1, bias=False))
        self.sigmoid_channel = nn.Sigmoid()
        self.spatial_conv = nn.Sequential(
            nn.Conv2d(2, 1, 7, padding=3, bias=False), nn.Sigmoid())

    def forward(self, x):
        c_att = self.sigmoid_channel(self.mlp(self.avg_pool(x)) + self.mlp(self.max_pool(x)))
        x_c = x * c_att
        spatial = torch.cat([x_c.mean(dim=1, keepdim=True),
                             x_c.max(dim=1, keepdim=True).values], dim=1)
        return x_c * self.spatial_conv(spatial)


class MatchedNeck(nn.Module):
    """Parameter-matched control for MSRB.

    MSRB(1024->512) holds 3,407,872 conv weights and 3,072 BN affine parameters:
        1x1 branches b1+b4   2 * 1024*128        =   262,144
        3x3 branches b2+b3   2 * 1024*128*9      = 2,359,296
        fuse 1x1             512*512             =   262,144
        shortcut 1x1         1024*512            =   524,288

    This control holds exactly the same:
        1x1 stem             1024*512            =   524,288
        3x3 body             512*512*9           = 2,359,296
        shortcut 1x1         1024*512            =   524,288

    Same parameter count, same BN count, same depth, same receptive-field cost -- but
    single-scale and undilated. So "MSRB helps" can be separated from "3.4M extra
    parameters help", which deleting the block cannot do: that removes 2.9M parameters
    along with the multi-scale structure, confounding capacity with design.

    This control is why the paper's negative ablation result is reportable at all.
    """

    def __init__(self, in_channels=1024, out_channels=512):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True))
        self.body = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels))
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels))
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.body(self.stem(x)) + self.shortcut(x))


class AquaNetV3(nn.Module):
    """Pretrained DenseNet-121 trunk, MSRB + CSAB neck, flat and hierarchical heads.

    `forward` always returns all three logit sets. Which one is used for the loss and for
    inference is decided by the `--head` flag in train.py, so head and neck stay
    independent axes and the Stage B factorial is constructible.
    """

    def __init__(self, num_classes=7, pretrained=True, use_msrb=True, use_csab=True):
        super().__init__()
        self.backbone = timm.create_model('densenet121', pretrained=pretrained, num_classes=0)
        in_features = 1024
        self.msrb = (MSRB(in_features, 512) if use_msrb else nn.Sequential(
            nn.Conv2d(in_features, 512, 1, bias=False),
            nn.BatchNorm2d(512), nn.ReLU(inplace=True)))
        self.csab = CSAB(512) if use_csab else nn.Identity()
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.shared_fc = nn.Sequential(
            nn.Linear(512, 256), nn.BatchNorm1d(256),
            nn.ReLU(inplace=True), nn.Dropout(0.3))
        self.binary_head = nn.Linear(256, 1)      # clean vs contaminated
        self.type_head = nn.Linear(256, 6)        # contaminant type
        self.flat_head = nn.Linear(256, num_classes)

    def forward(self, x):
        features = self.backbone.forward_features(x)
        h = self.shared_fc(self.gap(self.csab(self.msrb(features))).flatten(1))
        return {'binary_logits': self.binary_head(h),
                'type_logits': self.type_head(h),
                'flat_logits': self.flat_head(h)}


def build_aquanet(msrb='on', csab='on', pretrained=True, num_classes=7):
    """`msrb` is a three-level axis: 'on' (MSRB), 'matched' (the control), 'off'."""
    m = AquaNetV3(num_classes, pretrained=pretrained,
                  use_msrb=(msrb == 'on'), use_csab=(csab == 'on'))
    if msrb == 'matched':
        m.msrb = MatchedNeck(1024, 512)
    return m
