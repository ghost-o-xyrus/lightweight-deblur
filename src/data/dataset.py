import os
import random
import imageio.v2 as imageio
import numpy as np
import torch.utils.data as data

from data import common

class Dataset(data.Dataset):
    """GOPRO dataset base loader (train / val / test / demo)."""

    def __init__(self, args, mode='train'):
        super(Dataset, self).__init__()
        self.args = args
        self.mode = mode

        self.modes = ()
        self.set_modes()
        self._check_mode()

        self.set_keys()

        if self.mode == 'train':
            dataset = args.data_train
        elif self.mode == 'val':
            dataset = args.data_val
        elif self.mode == 'test':
            dataset = args.data_test
        elif self.mode == 'demo':
            pass
        else:
            raise NotImplementedError(f"Invalid mode: {self.mode}")

        if self.mode == 'demo':
            self.subset_root = args.demo_input_dir
        else:
            self.subset_root = os.path.join(args.data_root, dataset, self.mode)

        self.blur_list = []
        self.sharp_list = []

        self._scan()
                # Limit dataset size for training if specified
        if self.mode == 'train' and getattr(self.args, 'max_train_samples', 0) > 0:
            k = min(self.args.max_train_samples, len(self.blur_list))
            idxs = random.sample(range(len(self.blur_list)), k)
            self.blur_list = [self.blur_list[i] for i in idxs]
            if len(self.sharp_list) > 0:
                self.sharp_list = [self.sharp_list[i] for i in idxs]

    def set_modes(self):
        self.modes = ('train', 'val', 'test', 'demo')

    def _check_mode(self):
        if self.mode not in self.modes:
            raise NotImplementedError(f"mode error: not for {self.mode}")

    def set_keys(self):
        self.blur_key = 'blur'
        self.sharp_key = 'sharp'
        self.non_blur_keys = []
        self.non_sharp_keys = []

    def _scan(self, root=None):
        if root is None:
            root = self.subset_root

        def _rectify_keys():
            self.blur_key = os.path.join(self.blur_key, '')
            self.sharp_key = os.path.join(self.sharp_key, '')
            self.non_blur_keys[:] = [os.path.join(k, '') for k in self.non_blur_keys]
            self.non_sharp_keys[:] = [os.path.join(k, '') for k in self.non_sharp_keys]

        _rectify_keys()

        def is_valid_dir(path, true_key, invalid_keys):
            path = os.path.join(path, '')
            if true_key in path:
                return not any(k in path for k in invalid_keys)
            return False

        def collect_files(root, key, invalid_keys):
            collected = []
            for sub, dirs, files in os.walk(root):
                if not dirs:
                    files = [os.path.join(sub, f) for f in files]
                    if is_valid_dir(sub, key, invalid_keys):
                        collected += files
            return sorted(collected)

        self.blur_list = collect_files(root, self.blur_key, self.non_blur_keys)
        self.sharp_list = collect_files(root, self.sharp_key, self.non_sharp_keys)

        if len(self.sharp_list) > 0:
            assert len(self.blur_list) == len(self.sharp_list)

    def __getitem__(self, idx):
        blur = imageio.imread(self.blur_list[idx])
        if len(self.sharp_list) > 0:
            sharp = imageio.imread(self.sharp_list[idx])
            imgs = [blur, sharp]
        else:
            imgs = [blur]

        pad_width = 0

        if self.mode == 'train':
            imgs = common.crop(*imgs, ps=self.args.patch_size)
            if self.args.augment:
                imgs = common.augment(*imgs, hflip=True, rot=True)

        elif self.mode == 'demo':
            imgs[0], pad_width = common.pad(imgs[0], divisor=1)  # Single-scale model

        # # Multi-scale pyramid
        # if self.args.gaussian_pyramid:
        #     imgs = common.generate_pyramid(*imgs, n_scales=self.args.n_scales)

        imgs = common.np2tensor(*imgs)
        relpath = os.path.relpath(self.blur_list[idx], self.subset_root)

        blur = imgs[0]
        sharp = imgs[1] if len(imgs) > 1 else False

        return blur, sharp, pad_width, relpath

    def __len__(self):
        return len(self.blur_list)
