import os
import json
import numpy as np
import nibabel as nib

from __future__ import annotations

import torch
from torch.utils.data import Dataset

from monai.transforms import (
    Compose,
    RandFlipd,
    RandRotate90d,
    RandGaussianNoised,
    NormalizeIntensityd,
    EnsureTyped,
    RandShiftIntensityd
)

from skimage.segmentation import find_boundaries
from skimage.morphology import skeletonize

__all__ = ["VSNet"]

SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)

class VSNetDataset(Dataset):

    def __init__(
        self,
        dataset_json,
        split='train',
        patch_size=(96,96,96),
        samples_per_volume=4, #decide how many patches learned in 1 epoch
    ):

        with open(dataset_json, 'r') as f:
            data = json.load(f)

        self.root_dir = os.path.dirname(dataset_json)

        self.patch_size = patch_size
        self.samples_per_volume = samples_per_volume
        self.split = split

        if split == 'train':
            self.samples = data['training']
            valid_samples = []

            for sample in self.samples:

                image_path = os.path.join(
                    self.root_dir,
                    sample['image'].replace('./dataset/', '')
                )

                label_path = os.path.join(
                    self.root_dir,
                    sample['label'].replace('./dataset/', '')
                )

                image_shape = nib.load(image_path).shape
                label_shape = nib.load(label_path).shape

                if image_shape == label_shape:
                    valid_samples.append(sample)

                else:
                    print(
                        f'[SKIP] Shape mismatch:\n'
                        f'Image: {image_shape}\n'
                        f'Label: {label_shape}\n'
                        f'{image_path}\n'
                    )

            self.samples = valid_samples

        elif split == 'test':

            self.samples = data['test']

        else:
            raise ValueError('split must be train or test')

        """
        Preprocessing: Four patches with a size of 96x96×96 are randomly cropped from the original
        volume.
        Data augmentation methods, such as random flips on three axes, random rotation,
        and random intensity shift, are adopted to enrich the training data for overfitting elimination.
        """
        self.transforms = Compose([
            NormalizeIntensityd(keys=['image']), ## normalize HU
            RandFlipd(keys=['image', 'label'], prob=0.5, spatial_axis=0), ## random flips on 3 axes
            RandFlipd(keys=['image', 'label'], prob=0.5, spatial_axis=1),
            RandFlipd(keys=['image', 'label'], prob=0.5, spatial_axis=2),
            RandRotate90d(keys=['image', 'label'], prob=0.5), ## random rotate images with 0.5 prob
            # RandGaussianNoised(keys=['image'], prob=0.15),
            EnsureTyped(keys=['image', 'label']), ## convert from numpy to pytorch tensors
            RandShiftIntensityd(keys=['image'], offsets=0.1, prob=0.5) ## intensity shift
            ])

    def __len__(self):

        if self.split == 'train':
            return len(self.samples) * self.samples_per_volume ##total number of patches in 1 epoch

        return len(self.samples)

    def crop_patch(self, image, label):
        pd, ph, pw = self.patch_size
        d, h, w = image.shape

        # --- PAD to minimum size ---
        """
        Example: if pd = 96, d=512 --> the rest will be patch (512-96)
        Mode:constant, default set to 0
        """
        pad_d = max(0, pd - d)
        pad_h = max(0, ph - h)
        pad_w = max(0, pw - w)

        if pad_d or pad_h or pad_w:
            image = np.pad(image, ((0, pad_d), (0, pad_h), (0, pad_w)), mode='constant')
            label = np.pad(label, ((0, pad_d), (0, pad_h), (0, pad_w)), mode='constant')

        d, h, w = image.shape

        # --- safe center selection ---
        """
        Logic to crop patch (avoid error): the crops are random and can be overlapped
        - Determine the center of the patch (prioritize where there're vessels); if the label does not contain any vessel --> choose center of the image
        - Clip the center to the acceptable range
        Example:
        center[0] = 10 (center of patch near border), pd = 96 --> center[0] - pd // 2 = -38
        --> out of range
        --> clip to min_d = 0
        """

        coords = np.argwhere(label > 0) #ensure the patch always have the vessels

        if len(coords) > 0:
            center = coords[np.random.randint(len(coords))] #determine center of the patch
        else:
            center = np.array([d // 2, h // 2, w // 2])

        # --- FIX: compute valid range properly ---
        d0_min = 0
        d0_max = d - pd
        h0_min = 0
        h0_max = h - ph
        w0_min = 0
        w0_max = w - pw

        d0 = int(np.clip(center[0] - pd // 2, d0_min, d0_max)) #np.clip(a, a_min, a_max)
        h0 = int(np.clip(center[1] - ph // 2, h0_min, h0_max))
        w0 = int(np.clip(center[2] - pw // 2, w0_min, w0_max))

        image_patch = image[d0:d0 + pd, h0:h0 + ph, w0:w0 + pw]
        label_patch = label[d0:d0 + pd, h0:h0 + ph, w0:w0 + pw]

        # HARD CHECK (now valid)
        assert image_patch.shape == (pd, ph, pw)
        assert label_patch.shape == (pd, ph, pw)

        return image_patch, label_patch

    """
    Create edge and centerline from label:
    - For edge: choose mode "":
    - For centerline:
    """
    def create_edge(self, label):

        edge = find_boundaries(label > 0)
        edge = edge.astype(np.int64)

        return edge

    def create_centerline(self, label):

        binary = (label > 0).astype(np.uint8)

        centerline = np.zeros_like(binary)

        for z in range(binary.shape[2]):
            centerline[:,:,z] = skeletonize(binary[:,:,z])

        return centerline.astype(np.float32)

    def load_train_case(self, idx):

        sample = self.samples[idx]

        image_path = os.path.join(
            self.root_dir,
            sample['image'].replace('./dataset/', '')
        )

        label_path = os.path.join(
            self.root_dir,
            sample['label'].replace('./dataset/', '')
        )

        image = nib.load(image_path).get_fdata()
        label = nib.load(label_path).get_fdata()

        return image, label

    def load_test_case(self, idx):

        image_path = os.path.join(
            self.root_dir,
            self.samples[idx].replace('./dataset/', '')
        )

        img = nib.load(image_path)
        image = img.get_fdata()
        affine = img.affine
        filename = os.path.basename(image_path)

        return image, affine, filename

    def __getitem__(self, idx):

        if self.split == 'train':

            idx = idx % len(self.samples)

            image, label = self.load_train_case(idx)

            image = image.astype(np.float32)
            label = label.astype(np.int64)

            image, label = self.crop_patch(image, label)

            edge = self.create_edge(label)
            centerline = self.create_centerline(label)

            image = np.expand_dims(image, axis=0)
            label = np.expand_dims(label, axis=0)

            sample = {
                'image': image,
                'label': label,
            }

            sample = self.transforms(sample)

            image = sample['image']
            label = sample['label'].squeeze(0).long()

            edge = torch.tensor(edge).long()
            centerline = torch.tensor(centerline).float().unsqueeze(0)

            return image, label, edge, centerline

        else:

            image, affine, filename = self.load_test_case(idx)

            image = image.astype(np.float32)

            image = (image - image.mean()) / (image.std() + 1e-5)

            image = torch.tensor(image).float().unsqueeze(0)

            return {
                'image': image,
                'affine': affine,
                'filename': filename,
            }