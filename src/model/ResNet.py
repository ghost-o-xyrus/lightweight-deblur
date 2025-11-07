# src/model/ResNet.py

import torch
import torch.nn as nn
from . import common


class ResNet(nn.Module):
    """
    Lightweight Deblurring ResNet (single-scale, CPU-friendly)
    """

    def __init__(self, args, in_channels=3, out_channels=3):
        super().__init__()

        n_feats = args.n_feats
        kernel_size = args.kernel_size
        n_resblocks = args.n_resblocks

        # core model
        layers = [common.default_conv(in_channels, n_feats, kernel_size)]
        layers += [common.ResBlock(n_feats, kernel_size) for _ in range(n_resblocks)]
        layers += [common.default_conv(n_feats, out_channels, kernel_size)]

        self.body = nn.Sequential(*layers)

        # Mean-shift replaced with fixed normalization (no pixel bias shifting)
        self.register_buffer("pixel_mean", torch.tensor(args.rgb_range / 2.0, dtype=torch.float32))


    def forward(self, x):
        # Normalize around midpoint (helps training stability)
        x = x - self.pixel_mean
        x = self.body(x)
        x = x + self.pixel_mean
        return x

    # ---------------- SAVE / LOAD ---------------- #

    def save(self, epoch, save_dir="models"):
        import os
        os.makedirs(save_dir, exist_ok=True)
        torch.save(self.state_dict(), f"{save_dir}/model-{epoch}.pt")

    def load(self, epoch, save_dir="models", strict=True):
        import os
        path = f"{save_dir}/model-{epoch}.pt"
        if os.path.exists(path):
            self.load_state_dict(torch.load(path, map_location="cpu"), strict=strict)
        else:
            print(f"[WARN] Model checkpoint not found: {path}")


def build_model(args):
    return ResNet(args)
