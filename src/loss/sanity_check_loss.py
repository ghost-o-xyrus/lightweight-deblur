# src/loss/sanity_check_vgg.py

import torch
from .vgg import VGG

class DummyArgs:
    device = "cpu"
    rgb_range = 255.0

args = DummyArgs()
loss_fn = VGG(args)

x = torch.randn(1, 3, 256, 256) * 20 + 128  # fake "image-ish" data
y = x.clone() + torch.randn_like(x) * 5      # slightly different

print("Computing VGG loss...")
v = loss_fn(x, y)
print("VGG loss:", v.item())
print("Sanity check passed.")