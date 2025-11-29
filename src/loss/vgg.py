# src/loss/vgg.py

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torchvision import models
except ImportError:
    models = None


class VGG(nn.Module):
    """
    Perceptual loss using a pretrained VGG19 network.

    - Expects images in range [0, rgb_range] (like the rest of your code).
    - Internally rescales to [0,1] and applies ImageNet normalization.
    - Computes L1 distance between features of input and target at
      several intermediate layers.
    """

    def __init__(self, args):
        super().__init__()

        if models is None:
            raise ImportError(
                "torchvision is required for VGG perceptual loss. "
                "Please install it with `pip install torchvision`."
            )

        self.device = args.device
        self.rgb_range = float(args.rgb_range)

        # ---- Load pretrained VGG19 backbone ---- #
        # We only need the feature extractor part.
        #vgg = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_FEATURES).features
        try:
            # Try the FEATURES enum (some versions have this)
            weights = getattr(models.VGG19_Weights, "IMAGENET1K_FEATURES")
        except AttributeError:
            try:
                # Common name in many torchvision versions
                weights = models.VGG19_Weights.IMAGENET1K_V1
            except AttributeError:
                # Very generic fallback
                weights = models.VGG19_Weights.DEFAULT

        try:
            vgg = models.vgg19(weights=weights).features
        except TypeError:
            # Very old torchvision: uses pretrained=True instead of weights=
            vgg = models.vgg19(pretrained=True).features

        # Freeze parameters
        for p in vgg.parameters():
            p.requires_grad = False

        self.vgg = vgg.to(self.device, dtype=torch.float32).eval()

        # Choose some intermediate layers to compute perceptual loss on.
        # These indices correspond roughly to:
        #   relu1_2, relu2_2, relu3_4, relu4_4
        self.layer_ids = [3, 8, 17, 26]
        self.layer_weights = [1.0, 1.0, 1.0, 1.0]  # can be tuned

        # Register mean/std for ImageNet normalization
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def _preprocess(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B,3,H,W], in [0, rgb_range].
        Convert to [0,1], then normalize with ImageNet stats.
        Always processed in float32 for numerical stability.
        """
        x = x.float() / self.rgb_range
        x = (x - self.mean) / self.std
        return x

    @torch.no_grad()
    def _extract_features(self, x: torch.Tensor):
        """
        Run x through VGG and collect feature maps at selected layers.
        """
        feats = []
        h = x
        for i, layer in enumerate(self.vgg):
            h = layer(h)
            if i in self.layer_ids:
                feats.append(h)
            if len(feats) == len(self.layer_ids):
                break
        return feats

    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute perceptual loss between input and target.
        This returns a scalar tensor (L1 distance over VGG feature maps).
        """

        # Ensure both tensors are on the same device
        input = input.to(self.device)
        target = target.to(self.device)

        input_p = self._preprocess(input)
        target_p = self._preprocess(target)

        # Extract VGG features (no grad on VGG)
        with torch.no_grad():
            feats_input = self._extract_features(input_p)
            feats_target = self._extract_features(target_p)

        loss = 0.0
        for f_in, f_tg, w in zip(feats_input, feats_target, self.layer_weights):
            loss = loss + w * F.l1_loss(f_in, f_tg)

        return loss
