from data.dataset import Dataset

class GOPRO_Large(Dataset):
    """GOPRO_Large dataset loader (train/test)."""

    def __init__(self, args, mode='train'):
        super(GOPRO_Large, self).__init__(args, mode)

    def set_modes(self):
        # GOPRO only has train and test splits
        self.modes = ('train', 'test')

    def set_keys(self):
        # blur folder name for GOPRO dataset
        super(GOPRO_Large, self).set_keys()
        self.blur_key = 'blur_gamma'

    def __getitem__(self, idx):
        # parent Dataset gives: blur, sharp, pad_width, idx, relpath
        blur, sharp, pad_width, _, relpath = super(GOPRO_Large, self).__getitem__(idx)

        # remove blur_gamma/ prefix to get clean file name
        relpath = relpath.replace(f'{self.blur_key}/', '')

        return blur, sharp, pad_width, relpath
