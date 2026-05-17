from __future__ import annotations

import os
import json

import numpy as np
import torch

from torch.utils.data import Dataset

from monai.transforms import (
    Compose,
    EnsureTyped,
    NormalizeIntensityd,
    RandFlipd,
    RandRotate90d,
    RandShiftIntensityd,
)


__all__ = ["VSNetDataset"]


SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)

class VSNetDataset(Dataset):

    def __init__(
        self,
        dataset_json,
        split='train',
        patch_size=(96, 96, 96),
        samples_per_volume=4, #decide how many patches learned in 1 epoch
        cache_data=True,
    ):

        with open(dataset_json, 'r') as f:
            data = json.load(f)

        self.root_dir = os.path.dirname(dataset_json)

        self.split = split
        self.patch_size = patch_size
        self.samples_per_volume = samples_per_volume
        self.cache_data = cache_data

        self.cache = {}

        if split == 'train':

            self.samples = []

            for sample in data['training']:
                image_path = sample['image']
                filename = os.path.basename(image_path).replace('.nii.gz', '.npz')
                npz_path = os.path.join(self.root_dir, 'preprocessed', filename)

                if not os.path.exists(npz_path):
                    print(f'[SKIP] Missing npz: {npz_path}')
                    continue
                try:
                    data_npz = np.load(npz_path, mmap_mode='r')

                    image_shape = data_npz['image'].shape
                    label_shape = data_npz['label'].shape
                    edge_shape = data_npz['edge'].shape
                    centerline_shape = data_npz['centerline'].shape

                    valid = (
                        image_shape == label_shape ==
                        edge_shape == centerline_shape
                    )

                    if valid:
                        self.samples.append(npz_path)
                    else:
                        print(f'[SKIP] Shape mismatch:\n'
                            f'{npz_path}\n'
                            f'image: {image_shape}\n'
                            f'label: {label_shape}\n'
                            f'edge: {edge_shape}\n'
                            f'centerline: {centerline_shape}\n')

                except Exception as e:
                    print(f'[SKIP] Corrupted npz:\n'
                        f'{npz_path}\n'
                        f'{e}\n')

        elif split == 'test':
            
            self.samples = []

            for image_path in data['test']:
                full_path = os.path.join(self.root_dir, image_path.replace('./dataset/', ''))

                if os.path.exists(full_path):
                    self.samples.append(full_path)
                else:
                    print(f'[SKIP] Missing test file: {full_path}')

        else:
            raise ValueError('split must be train or test')

        """
        Preprocessing: Four patches with a size of 96x96x96 are randomly cropped from the original
        volume.
        Data augmentation methods, such as random flips on three axes, random rotation,
        and random intensity shift, are adopted to enrich the training data for overfitting elimination.
        """
        if split == 'train':
            self.transforms = Compose([
                NormalizeIntensityd(keys=['image']), ## normalize HU
                RandFlipd(keys=['image', 'label'], prob=0.5, spatial_axis=0), ## random flips on 3 axes
                RandFlipd(keys=['image', 'label'], prob=0.5, spatial_axis=1),
                RandFlipd(keys=['image', 'label'], prob=0.5, spatial_axis=2),
                RandRotate90d(keys=['image', 'label'], prob=0.5), ## random rotate images with 0.5 prob
                # RandGaussianNoised(keys=['image'], prob=0.15),
                RandShiftIntensityd(keys=['image'], offsets=0.1, prob=0.5), ## intensity shift
                EnsureTyped(keys=['image', 'label']), ## convert from numpy to pytorch tensors
            ])
        else:
            self.transforms = Compose([
                NormalizeIntensityd(keys=['image']),
                EnsureTyped(keys=['image'], track_meta=False),
            ])

    def __len__(self):
        if self.split == 'train':
            return len(self.samples) * self.samples_per_volume ##total number of patches in 1 epoch

        return len(self.samples)

    def crop_patch(self, image, label, edge, centerline,):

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
            pad_cfg = ((0, pad_d), (0, pad_h), (0, pad_w))
            image = np.pad(image, pad_cfg, mode='constant')
            label = np.pad(label, pad_cfg, mode='constant')
            edge = np.pad(edge, pad_cfg, mode='constant')
            centerline = np.pad(centerline, pad_cfg, mode='constant')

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

        vessel_coords = np.argwhere(label > 0) #ensure the patch always have the vessels

        if len(vessel_coords) > 0:
            center = vessel_coords[np.random.randint(len(vessel_coords))] #determine center of the patch
        else:
            center = np.array(image.shape) // 2

        d, h, w = image.shape

        d0 = int(np.clip(center[0] - pd // 2, 0, d - pd)) #np.clip(a, a_min, a_max)
        h0 = int(np.clip(center[1] - ph // 2, 0, h - ph))
        w0 = int(np.clip(center[2] - pw // 2, 0, w - pw))

        d1 = d0 + pd
        h1 = h0 + ph
        w1 = w0 + pw

        return (
            image[d0:d1, h0:h1, w0:w1],
            label[d0:d1, h0:h1, w0:w1],
            edge[d0:d1, h0:h1, w0:w1],
            centerline[d0:d1, h0:h1, w0:w1],
        )

    def load_train_case(self, idx):
        if self.cache_data and idx in self.cache:
            return self.cache[idx]
        data = np.load(self.samples[idx], mmap_mode='r')

        sample = {
            'image': data['image'].astype(np.float32),
            'label': data['label'].astype(np.int64),
            'edge': data['edge'].astype(np.int64),
            'centerline': data['centerline'].astype(np.float32),
        }

        if self.cache_data:
            self.cache[idx] = sample

        return sample

    def load_test_case(self, idx):

        import nibabel as nib

        image_path = self.samples[idx]

        img = nib.load(image_path)

        image = img.get_fdata(
            dtype=np.float32
        )

        return (
            image,
            img.affine,
            os.path.basename(image_path)
        )

    def __getitem__(self, idx):

        if self.split == 'train':

            idx = idx % len(self.samples)

            sample = self.load_train_case(idx)

            image = sample['image']
            label = sample['label']
            edge = sample['edge']
            centerline = sample['centerline']

            image, label, edge, centerline = self.crop_patch(image, label, edge, centerline)

            sample = {
                'image': image[None],
                'label': label[None],
            }

            sample = self.transforms(sample)

            image = sample['image']
            label = sample['label'].squeeze(0).long()
            edge = torch.from_numpy(edge).long()
            centerline = torch.from_numpy(centerline).float().unsqueeze(0)

            return (image, label, edge, centerline)

        else:

            image, affine, filename = self.load_test_case(idx)

            sample = {
                'image': image[None]
            }

            sample = self.transforms(sample)

            image = sample['image']

            return {
                'image': image,
                'affine': affine,
                'filename': filename,
            }
        
if __name__ == "__main__":

    dataset = VSNetDataset(
        dataset_json='dataset/dataset.json',
        split='train',
        patch_size=(96, 96, 96),
        samples_per_volume=4,
        cache_data=True,
    )

    print(f'Dataset size: {len(dataset)}')

    image, label, edge, centerline = dataset[0]

    print('\n=== TRAIN SAMPLE ===')

    print(f'Image: {image.shape} {image.dtype}')
    print(f'Label: {label.shape} {label.dtype}')
    print(f'Edge: {edge.shape} {edge.dtype}')
    print(f'Centerline: {centerline.shape} {centerline.dtype}')

    test_dataset = VSNetDataset(
        dataset_json='dataset/dataset.json',
        split='test',
    )

    test_sample = test_dataset[0]

    print('\n=== TEST SAMPLE ===')

    print(
        f'Image: '
        f'{test_sample["image"].shape}'
    )

    print(
        f'Filename: '
        f'{test_sample["filename"]}'
    )