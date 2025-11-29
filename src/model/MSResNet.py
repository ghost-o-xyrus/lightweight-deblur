# import torch
# import torch.nn as nn

# from . import common
# from .ResNet import ResNet


# def build_model(args):
#     return MSResNet(args)

# class conv_end(nn.Module):
#     def __init__(self, in_channels=3, out_channels=3, kernel_size=5, ratio=2):
#         super(conv_end, self).__init__()

#         modules = [
#             common.default_conv(in_channels, out_channels, kernel_size),
#             nn.PixelShuffle(ratio)
#         ]

#         self.uppath = nn.Sequential(*modules)

#     def forward(self, x):
#         return self.uppath(x)

# class MSResNet(nn.Module):
#     def __init__(self, args):
#         super(MSResNet, self).__init__()

#         self.rgb_range = args.rgb_range
#         self.mean = self.rgb_range / 2

#         self.n_resblocks = args.n_resblocks
#         self.n_feats = args.n_feats
#         self.kernel_size = args.kernel_size

#         self.n_scales = args.n_scales

#         self.body_models = nn.ModuleList([
#             ResNet(args, 3, 3, mean_shift=False),
#         ])
#         for _ in range(1, self.n_scales):
#             self.body_models.insert(0, ResNet(args, 6, 3, mean_shift=False))

#         self.conv_end_models = nn.ModuleList([None])
#         for _ in range(1, self.n_scales):
#             self.conv_end_models += [conv_end(3, 12)]

#     def forward(self, input_pyramid):

#         scales = range(self.n_scales-1, -1, -1)    # 0: fine, 2: coarse

#         for s in scales:
#             input_pyramid[s] = input_pyramid[s] - self.mean

#         output_pyramid = [None] * self.n_scales

#         input_s = input_pyramid[-1]
#         for s in scales:    # [2, 1, 0]
#             output_pyramid[s] = self.body_models[s](input_s)
#             if s > 0:
#                 up_feat = self.conv_end_models[s](output_pyramid[s])
#                 input_s = torch.cat((input_pyramid[s-1], up_feat), 1)

#         for s in scales:
#             output_pyramid[s] = output_pyramid[s] + self.mean

#         return output_pyramid
# src/model/MSResNet.py

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import common

def build_model(args):
    """
    Entry point used by src/model/__init__.py
    """
    return MSResNet(args)


class SmallResNet(nn.Module):
    """
    Small ResNet used at a single scale.
    head -> residual body -> tail
    """

    def __init__(self, in_channels=3, out_channels=3,
                 n_feats=64, n_resblocks=8, kernel_size=5):
        super().__init__()

        k = kernel_size
        self.head = common.default_conv(in_channels, n_feats, k)

        body = [common.ResBlock(n_feats, 3) for _ in range(n_resblocks)]
        self.body = nn.Sequential(*body)

        self.tail = common.default_conv(n_feats, out_channels, k)

    def forward(self, x):
        x = self.head(x)
        res = self.body(x)
        x = x + res
        x = self.tail(x)
        return x


class MSResNet(nn.Module):
    """
    3-scale coarse→fine multi-scale ResNet for image deblurring.

    - Builds an image pyramid:
        level 3: 1/4 resolution (coarsest)
        level 2: 1/2 resolution
        level 1: full resolution (finest)
    - Each level has its own SmallResNet.
    - Coarse output is upsampled and concatenated with the next finer input.
    - Input / output interface:
        x:  [B, 3, H, W]  (blurry image)
        y:  [B, 3, H, W]  (deblurred image)
    """

    def __init__(self, args):
        super().__init__()

        n_feats = args.n_feats
        n_resblocks = args.n_resblocks
        kernel_size = args.kernel_size

        # For numeric stability we follow your ResNet and keep a mean shift
        self.register_buffer(
            "pixel_mean",
            torch.tensor(args.rgb_range / 2.0, dtype=torch.float32)
        )

        # level 3: coarsest, input = blurry (3 channels)
        self.net3 = SmallResNet(
            in_channels=3,
            out_channels=3,
            n_feats=n_feats,
            n_resblocks=n_resblocks,
            kernel_size=kernel_size,
        )

        # level 2: input = concat(blur_2x, upsampled_3x_output) → 6 channels
        self.net2 = SmallResNet(
            in_channels=6,
            out_channels=3,
            n_feats=n_feats,
            n_resblocks=n_resblocks,
            kernel_size=kernel_size,
        )

        # level 1: input = concat(blur_full, upsampled_2x_output) → 6 channels
        self.net1 = SmallResNet(
            in_channels=6,
            out_channels=3,
            n_feats=n_feats,
            n_resblocks=n_resblocks,
            kernel_size=kernel_size,
        )

    def forward(self, x):
        """
        x: [B,3,H,W] blurry image
        returns: [B,3,H,W] deblurred image
        """

        # Mean normalization around midpoint (same idea as your ResNet)
        x = x - self.pixel_mean

        # Build image pyramid from the normalized blurry input
        x1 = x                                            # full-res
        x2 = F.interpolate(x1, scale_factor=0.5, mode='bilinear',
                           align_corners=False, recompute_scale_factor=False)
        x3 = F.interpolate(x1, scale_factor=0.25, mode='bilinear',
                           align_corners=False, recompute_scale_factor=False)

        # ----- Level 3 (coarsest) -----
        y3 = self.net3(x3)                                # [B,3,H/4,W/4]

        # ----- Level 2 -----
        y3_up = F.interpolate(y3, size=x2.shape[-2:], mode='bilinear',
                              align_corners=False)
        inp2 = torch.cat([x2, y3_up], dim=1)              # [B,6,H/2,W/2]
        y2 = self.net2(inp2)                              # [B,3,H/2,W/2]

        # ----- Level 1 (finest) -----
        y2_up = F.interpolate(y2, size=x1.shape[-2:], mode='bilinear',
                              align_corners=False)
        inp1 = torch.cat([x1, y2_up], dim=1)              # [B,6,H,W]
        y1 = self.net1(inp1)                              # [B,3,H,W]

        # Add mean back
        y1 = y1 + self.pixel_mean

        return y1
