# data/dataset_sr.py

import os
import random
import cv2
import torch

from torch.utils.data import Dataset


class SRDataset(Dataset):

    def __init__(
        self,
        hr_dir,
        lr_dir,
        patch_size=64,
        scale=4,
        is_train=True
    ):

        self.hr_dir = hr_dir
        self.lr_dir = lr_dir

        self.patch_size = patch_size
        self.scale = scale
        self.is_train = is_train

        self.hr_images = sorted(os.listdir(hr_dir))

    def __len__(self):

        return len(self.hr_images)

    def __getitem__(self, idx):

        # ---------------- IMAGE PATHS ---------------- #

        hr_name = self.hr_images[idx]

        hr_path = os.path.join(
            self.hr_dir,
            hr_name
        )

        name, ext = os.path.splitext(hr_name)

        lr_name = f"{name}x{self.scale}{ext}"

        lr_path = os.path.join(
            self.lr_dir,
            lr_name
        )

        # ---------------- READ IMAGES ---------------- #

        hr = cv2.imread(hr_path)
        lr = cv2.imread(lr_path)

        if hr is None:
            raise ValueError(f"HR image not found: {hr_path}")

        if lr is None:
            raise ValueError(f"LR image not found: {lr_path}")

        # ---------------- BGR -> RGB ---------------- #

        hr = cv2.cvtColor(hr, cv2.COLOR_BGR2RGB)
        lr = cv2.cvtColor(lr, cv2.COLOR_BGR2RGB)

        # ---------------- NORMALIZE ---------------- #

        hr = hr.astype("float32") / 255.0
        lr = lr.astype("float32") / 255.0

        # ---------------- IMAGE SIZE ---------------- #

        h, w = lr.shape[:2]

        lr_patch = self.patch_size
        hr_patch = lr_patch * self.scale

        # =====================================================
        # TRAINING -> RANDOM CROP
        # =====================================================

        if self.is_train:

            # skip too-small images safely
            if h < lr_patch or w < lr_patch:

                lr = cv2.resize(
                    lr,
                    (lr_patch, lr_patch),
                    interpolation=cv2.INTER_CUBIC
                )

                hr = cv2.resize(
                    hr,
                    (hr_patch, hr_patch),
                    interpolation=cv2.INTER_CUBIC
                )

                h, w = lr.shape[:2]

            x = random.randint(0, w - lr_patch)
            y = random.randint(0, h - lr_patch)

            lr = lr[
                y:y + lr_patch,
                x:x + lr_patch
            ]

            hr = hr[
                y * self.scale:y * self.scale + hr_patch,
                x * self.scale:x * self.scale + hr_patch
            ]

        # =====================================================
        # VALIDATION -> FULL IMAGE (benchmark protocol)
        # =====================================================
        #
        # Evaluate on the WHOLE image, not a center patch, so the
        # number matches main_test_swinir.py. The model reflection-pads
        # internally to a multiple of window_size and crops back, so any
        # input size is fine. We only trim HR to exactly LR*scale so the
        # SR output and HR shapes line up.

        else:

            hr = hr[
                :h * self.scale,
                :w * self.scale
            ]

        # ---------------- AUGMENTATION ---------------- #

        if self.is_train:

            if random.random() < 0.5:

                lr = cv2.flip(lr, 1)
                hr = cv2.flip(hr, 1)

            if random.random() < 0.5:

                lr = cv2.flip(lr, 0)
                hr = cv2.flip(hr, 0)

        # ---------------- HWC -> CHW ---------------- #

        lr = torch.from_numpy(
            lr.transpose(2, 0, 1)
        ).float()

        hr = torch.from_numpy(
            hr.transpose(2, 0, 1)
        ).float()

        return lr, hr