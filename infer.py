import os
import numpy as np
from tqdm import tqdm
import nibabel as nib

from __future__ import annotations

import torch

from monai.inferers import sliding_window_inference

from dataset import VSNetDataset
from vsnet import VSNet

__all__ = ["VSNet"]

SEED = 42

torch.manual_seed(SEED)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model_path = 'best_model.pt'

save_dir = 'predictions'

roi_size = (96, 96, 96)

overlap = 0.5

SAVE_SEGMENTATION = True
SAVE_EDGE = True
SAVE_CENTERLINE = True
SAVE_PROBABILITY = False   # very large files

# run only one patient
RUN_SINGLE_CASE = True
SINGLE_CASE_INDEX = 0

os.makedirs(save_dir, exist_ok=True)

if SAVE_EDGE:
    os.makedirs(os.path.join(save_dir, 'edge'), exist_ok=True)

if SAVE_CENTERLINE:
    os.makedirs(os.path.join(save_dir, 'centerline'), exist_ok=True)

if SAVE_PROBABILITY:
    os.makedirs(os.path.join(save_dir, 'probability'), exist_ok=True)

model = VSNet(
    img_size=96,
    in_channels=1,
    out_channels=3,
).to(device)

model.load_state_dict(torch.load(model_path))

model.eval()


test_dataset = VSNetDataset(
    dataset_json='dataset/dataset.json',
    split='test'
)

print(f'Total test cases: {len(test_dataset)}')


if RUN_SINGLE_CASE:
    indices = [SINGLE_CASE_INDEX]
else:
    indices = range(len(test_dataset))


for idx in tqdm(indices):

    sample = test_dataset[idx]

    image = sample['image']
    affine = sample['affine']
    filename = sample['filename']

    patient_name = os.path.basename(filename).replace('.nii.gz', '')

    print(f'\nProcessing: {patient_name}')

    image = image.unsqueeze(0).to(device)

    with torch.no_grad():

        outputs = sliding_window_inference(
            image,
            roi_size=roi_size,
            sw_batch_size=1,
            predictor=model,
            overlap=overlap,
        )

    seg_v, reg, seg_e, deep2, deep3 = outputs

    # ==========================================
    # MAIN VESSEL SEGMENTATION
    # 0 = background
    # 1 = HV
    # 2 = PV
    # ==========================================

    seg_prob = torch.softmax(seg_v, dim=1)

    seg_pred = torch.argmax(seg_prob, dim=1)

    seg_pred_np = (
        seg_pred
        .squeeze()
        .cpu()
        .numpy()
        .astype(np.uint8)
    )

    seg_out = nib.Nifti1Image(seg_pred_np, affine)

    seg_save_path = os.path.join(
        save_dir,
        f'{patient_name}_seg.nii.gz'
    )

    nib.save(seg_out, seg_save_path)

    print(f'Saved segmentation: {seg_save_path}')

    # ==========================================
    # EDGE PREDICTION
    # ==========================================

    if SAVE_EDGE:

        edge_prob = torch.softmax(seg_e, dim=1)

        edge_pred = torch.argmax(edge_prob, dim=1)

        edge_pred_np = (
            edge_pred
            .squeeze()
            .cpu()
            .numpy()
            .astype(np.uint8)
        )

        edge_out = nib.Nifti1Image(edge_pred_np, affine)

        edge_save_path = os.path.join(
            save_dir,
            'edge',
            f'{patient_name}_edge.nii.gz'
        )

        nib.save(edge_out, edge_save_path)

        print(f'Saved edge: {edge_save_path}')

    # ==========================================
    # CENTERLINE REGRESSION
    # ==========================================

    if SAVE_CENTERLINE:

        centerline = torch.sigmoid(reg)

        centerline_np = (
            centerline
            .squeeze()
            .cpu()
            .numpy()
            .astype(np.float32)
        )

        centerline_out = nib.Nifti1Image(
            centerline_np,
            affine
        )

        centerline_save_path = os.path.join(
            save_dir,
            'centerline',
            f'{patient_name}_centerline.nii.gz'
        )

        nib.save(centerline_out, centerline_save_path)

        print(f'Saved centerline: {centerline_save_path}')

    # ==========================================
    # CLASS PROBABILITIES
    # ==========================================

    if SAVE_PROBABILITY:

        prob_np = (
            seg_prob
            .squeeze(0)
            .cpu()
            .numpy()
            .astype(np.float32)
        )

        for cls in range(prob_np.shape[0]):

            prob_out = nib.Nifti1Image(
                prob_np[cls],
                affine
            )

            prob_save_path = os.path.join(
                save_dir,
                'probability',
                f'{patient_name}_class_{cls}.nii.gz'
            )

            nib.save(prob_out, prob_save_path)

    print('Done')