import os
import numpy as np
import nibabel as nib

from __future__ import annotations

import matplotlib.pyplot as plt

__all__ = ["VSNet"]

test_image_dir = 'dataset/imagesTs'

prediction_dir = 'predictions'

patient_name = 'hepaticvessel_003'

slice_axis = 2
slice_index = None

show_edge = True
show_centerline = True


# ==========================================
# LOAD IMAGE
# ==========================================

image_path = os.path.join(
    test_image_dir,
    f'{patient_name}.nii.gz'
)

pred_path = os.path.join(
    prediction_dir,
    f'{patient_name}_seg.nii.gz'
)

image = nib.load(image_path).get_fdata()

pred = nib.load(pred_path).get_fdata()


# ==========================================
# OPTIONAL OUTPUTS
# ==========================================

if show_edge:

    edge_path = os.path.join(
        prediction_dir,
        'edge',
        f'{patient_name}_edge.nii.gz'
    )

    edge = nib.load(edge_path).get_fdata()

if show_centerline:

    centerline_path = os.path.join(
        prediction_dir,
        'centerline',
        f'{patient_name}_centerline.nii.gz'
    )

    centerline = nib.load(centerline_path).get_fdata()


# ==========================================
# AUTO SLICE SELECTION
# ==========================================

if slice_index is None:

    if slice_axis == 0:
        vessel_area = pred.sum(axis=(1, 2))

    elif slice_axis == 1:
        vessel_area = pred.sum(axis=(0, 2))

    else:
        vessel_area = pred.sum(axis=(0, 1))

    slice_index = np.argmax(vessel_area)


print(f'Visualizing slice: {slice_index}')


# ==========================================
# EXTRACT SLICE
# ==========================================

if slice_axis == 0:

    img_slice = image[slice_index, :, :]
    pred_slice = pred[slice_index, :, :]

    if show_edge:
        edge_slice = edge[slice_index, :, :]

    if show_centerline:
        centerline_slice = centerline[slice_index, :, :]

elif slice_axis == 1:

    img_slice = image[:, slice_index, :]
    pred_slice = pred[:, slice_index, :]

    if show_edge:
        edge_slice = edge[:, slice_index, :]

    if show_centerline:
        centerline_slice = centerline[:, slice_index, :]

else:

    img_slice = image[:, :, slice_index]
    pred_slice = pred[:, :, slice_index]

    if show_edge:
        edge_slice = edge[:, :, slice_index]

    if show_centerline:
        centerline_slice = centerline[:, :, slice_index]


# ==========================================
# CREATE OVERLAY
# ==========================================

overlay = np.zeros((*pred_slice.shape, 3))

# HV = RED
overlay[pred_slice == 1] = [1, 0, 0]

# PV = GREEN
overlay[pred_slice == 2] = [0, 1, 0]


# ==========================================
# PLOT
# ==========================================

num_cols = 2

if show_edge:
    num_cols += 1

if show_centerline:
    num_cols += 1

fig, axes = plt.subplots(
    1,
    num_cols,
    figsize=(6 * num_cols, 6)
)

if num_cols == 1:
    axes = [axes]


# ==========================================
# ORIGINAL IMAGE
# ==========================================

axes[0].imshow(img_slice.T, cmap='gray', origin='lower')

axes[0].set_title('Original Image')

axes[0].axis('off')


# ==========================================
# SEGMENTATION OVERLAY
# ==========================================

axes[1].imshow(img_slice.T, cmap='gray', origin='lower')

axes[1].imshow(
    overlay.transpose(1, 0, 2),
    alpha=0.5,
    origin='lower'
)

axes[1].set_title(
    'Segmentation Overlay\nRed=HV Green=PV'
)

axes[1].axis('off')


col_idx = 2


# ==========================================
# EDGE
# ==========================================

if show_edge:

    axes[col_idx].imshow(
        edge_slice.T,
        cmap='gray',
        origin='lower'
    )

    axes[col_idx].set_title('Edge Prediction')

    axes[col_idx].axis('off')

    col_idx += 1


# ==========================================
# CENTERLINE
# ==========================================

if show_centerline:

    axes[col_idx].imshow(
        centerline_slice.T,
        cmap='hot',
        origin='lower'
    )

    axes[col_idx].set_title('Centerline Prediction')

    axes[col_idx].axis('off')


plt.tight_layout()

plt.show()