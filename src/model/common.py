# src/model/common.py  (clean ResNet-only)

import torch
import torch.nn as nn

# ---------------- BASIC LAYERS ---------------- #

def default_conv(in_channels, out_channels, kernel_size, bias=True, groups=1):
    return nn.Conv2d(
        in_channels, out_channels, kernel_size,
        padding=kernel_size // 2, bias=bias, groups=groups
    )

def default_act():
    return nn.ReLU(inplace=True)

# ---------------- RESIDUAL BLOCK ---------------- #

class ResBlock(nn.Module):
    def __init__(self, n_feats, kernel_size, bias=True):
        super().__init__()
        self.conv1 = default_conv(n_feats, n_feats, kernel_size, bias=bias)
        self.act = default_act()
        self.conv2 = default_conv(n_feats, n_feats, kernel_size, bias=bias)

    def forward(self, x):
        res = self.conv1(x)
        res = self.act(res)
        res = self.conv2(res)
        return res + x
