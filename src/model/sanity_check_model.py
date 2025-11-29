# src/model/sanity_check_model.py

import torch
from .MSResNet import build_model


# Dummy args class matching what MSResNet expects
class DummyArgs:
    n_feats = 64
    n_resblocks = 8
    kernel_size = 5
    rgb_range = 255.0
    device = "cpu"
    dtype = torch.float32
    save_dir = "./debug"
    model_save = False
    load_epoch = 0
    pretrained = None
    device_type = "cpu"
    distributed = False
    n_GPUs = 1
    rank = 0

args = DummyArgs()

print("Building MSResNet...")
net = build_model(args)
print(net)

x = torch.randn(1, 3, 256, 256)
print("Running forward pass...")
y = net(x)

print("Input shape :", x.shape)
print("Output shape:", y.shape)
print("Sanity check passed ")
