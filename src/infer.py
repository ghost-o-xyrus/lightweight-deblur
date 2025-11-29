# src/infer.py

import os
import argparse
import torch
import imageio.v2 as imageio
import numpy as np

from model import Model
from data.common import np2tensor, tensor2np

# ------------------ Overlap-Add Tiling ------------------ #

def tile_forward(model, img, tile=512, overlap=32):
    """
    Seam-free tiling inference.
    img: numpy (H, W, 3)
    returns: numpy result (H, W, 3)
    """
    H, W, C = img.shape
    out = np.zeros_like(img, dtype=np.float32)
    weight = np.zeros_like(img, dtype=np.float32)

    # sliding window
    for y in range(0, H, tile - overlap):
        for x in range(0, W, tile - overlap):

            y1, x1 = y, x
            y2, x2 = min(y + tile, H), min(x + tile, W)

            patch = img[y1:y2, x1:x2]
            inp = np2tensor(patch).unsqueeze(0).to(model.device)

            with torch.no_grad():
                out_patch = model(inp).clamp(0, 255)
                out_patch = tensor2np(out_patch[0])

            # accumulate
            out[y1:y2, x1:x2] += out_patch
            weight[y1:y2, x1:x2] += 1.0

    return (out / weight).astype(np.uint8)

# ------------------ Main Runner ------------------ #

def run(args):
    # Load model
    args.model = "ResNet"  # Force single-scale ResNet
    
    train_args_path = os.path.join(os.path.dirname(args.model_path), "..", "args.pt")
    train_args_path = os.path.abspath(train_args_path)

    print("Loading train args from:", train_args_path)
    train_args = torch.load(train_args_path)

    # Copy necessary properties from training args
    args.model = train_args.model
    args.n_resblocks = train_args.n_resblocks
    args.n_feats = train_args.n_feats
    args.kernel_size = train_args.kernel_size
    args.rgb_range = getattr(train_args, "rgb_range", 255)

    print("Model hyperparameters restored:")
    print("n_resblocks =", args.n_resblocks)
    print("n_feats     =", args.n_feats)
    print("kernel_size =", args.kernel_size)
    model = Model(args)
    model.load(epoch=args.load_epoch, path=args.model_path)
    model.eval()
    print("Loaded model:", args.model_path)

    # Single image mode
    if os.path.isfile(args.input):
        imgs = [args.input]
        single = True
        out_dir = None
    else:
        imgs = [os.path.join(args.input, f) for f in os.listdir(args.input)]
        imgs = sorted([f for f in imgs if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        single = False
        out_dir = args.output
        os.makedirs(out_dir, exist_ok=True)

    for img_path in imgs:
        img = imageio.imread(img_path)
        if img.ndim == 2:
            img = np.stack([img] * 3, 2)

        print("Processing:", img_path)
        output = tile_forward(model, img, tile=args.tile, overlap=args.overlap)

        if single:
            save_path = args.output
        else:
            save_path = os.path.join(out_dir, os.path.basename(img_path))

        imageio.imwrite(save_path, output)
        print("Saved:", save_path)

# ------------------ CLI ------------------ #

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)

    parser.add_argument("--tile", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=32)

    parser.add_argument("--load_epoch", type=int, default=0)
    parser.add_argument("--device_type", type=str, default="cpu")  # CPU first
    parser.add_argument("--n_GPUs", type=int, default=0)

    args = parser.parse_args()
    args.device = torch.device("cpu")

    # ---------- PATCH for inference ----------
    args.save_dir = "."      # dummy path so Model() stops complaining
    args.data_root = "."     # also required by some versions
# ----------------------------------------
# Make model read-only for inference
    args.save_dir = "/kaggle/working/tmp"     # safe writeable dir
    os.makedirs(args.save_dir, exist_ok=True)
    args.model_save = False                  # custom flag (we will ensure Model ignores saving)


    run(args)
