# src/model/__init__.py

import os
from importlib import import_module

import torch
import torch.nn as nn
from torch.nn.parallel import DataParallel, DistributedDataParallel


class Model(nn.Module):
    def __init__(self, args):
        super().__init__()

        self.args = args
        self.device = args.device
        #args.model = "MSResNet"  # Force using MSResNet for this wrapper
        # self.save_dir = os.path.join(args.save_dir, "models")
        # os.makedirs(self.save_dir, exist_ok=True)
        # Prevent writing during inference
        if hasattr(args, "model_save") and args.model_save is False:
            self.save_dir = None
        else:
            self.save_dir = os.path.join(args.save_dir, "models")
            os.makedirs(self.save_dir, exist_ok=True)
        # Load model class dynamically (e.g., ResNet)
        module = import_module(f"model.{args.model}")
        self.G = module.build_model(args)

        # Move to device
        self.to(self.device, dtype=args.dtype, non_blocking=True)

        # Load weights if available
        self.load(args.load_epoch, path=args.pretrained)

    def parallelize(self):
        """Enable DataParallel or DDP if using GPUs."""
        if self.args.device_type == "cuda":
            if self.args.distributed:
                self.G = DistributedDataParallel(
                    self.G,
                    device_ids=[self.args.rank],
                    output_device=self.args.rank
                )
            elif self.args.n_GPUs > 1:
                self.G = DataParallel(self.G)

    def forward(self, x):
        return self.G(x)

    # ---------------- SAVE / LOAD ---------------- #

    def _save_path(self, epoch):
        return os.path.join(self.save_dir, f"model-{epoch}.pt")

    def save(self, epoch):
        torch.save(self.G.state_dict(), self._save_path(epoch))

    def load(self, epoch=None, path=None):
        if path:
            model_file = os.path.join("experiment", path, f"models/model-{epoch}.pt")
        elif isinstance(epoch, int) and epoch > 0:
            model_file = self._save_path(epoch)
        else:
            return  # training from scratch

        if os.path.exists(model_file):
            print(f"Loading model: {model_file}")
            state_dict = torch.load(model_file, map_location=self.device)
            self.G.load_state_dict(state_dict, strict=True)
        else:
            print(f"[WARN] No model file found at {model_file}")

    def get_last_epoch(self):
        if not os.path.exists(self.save_dir):
            return 0
        files = sorted(os.listdir(self.save_dir))
        if len(files) == 0:
            return 0
        return int(files[-1].split("-")[-1].split(".")[0])

    def print(self):
        print(self.G)
