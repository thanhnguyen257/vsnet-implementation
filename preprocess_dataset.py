from __future__ import annotations

import json
import os

import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt

from tqdm import tqdm

from skimage.morphology import skeletonize, dilation, erosion, ball
from skimage.segmentation import find_boundaries


DATASET_JSON = "dataset/dataset.json"

OUTPUT_DIR = "dataset/preprocessed"

os.makedirs(OUTPUT_DIR, exist_ok=True)


def create_edge(label):

    edge = find_boundaries(label > 0, mode="outer")

    return edge.astype(np.uint8)
    # binary = label > 0

    # dilated = dilation(binary, ball(1))
    # eroded = erosion(binary, ball(1))

    # c0 = find_boundaries(binary, mode='inner')
    # cd = find_boundaries(dilated, mode='inner')
    # ce = find_boundaries(eroded, mode='inner')

    # edge = c0 | cd | ce

    # return edge.astype(np.int64)


def create_centerline(label):

    binary = (label > 0).astype(np.uint8)

    centerline = np.zeros_like(binary)

    for z in range(binary.shape[-1]):

        centerline[:, :, z] = skeletonize(
            binary[:, :, z]
        )

    return centerline.astype(np.uint8)


def process_case(root_dir, sample):

    image_path = os.path.join(
        root_dir,
        sample['image'].replace('./dataset/', '')
    )

    label_path = os.path.join(
        root_dir,
        sample['label'].replace('./dataset/', '')
    )

    image = nib.load(image_path).get_fdata(
        dtype=np.float32
    )

    label = nib.load(label_path).get_fdata(
        dtype=np.float32
    ).astype(np.int64)

    edge = create_edge(label)

    centerline = create_centerline(label)

    filename = os.path.basename(
        image_path
    ).replace(".nii.gz", ".npz")

    save_path = os.path.join(
        OUTPUT_DIR,
        filename
    )

    np.savez_compressed(
        save_path,
        image=image,
        label=label,
        edge=edge,
        centerline=centerline,
    )

    return save_path


if __name__ == "__main__":

    # with open(DATASET_JSON) as f:
    #     data = json.load(f)

    # root_dir = os.path.dirname(
    #     DATASET_JSON
    # )

    # for sample in tqdm(data['training']):

    #     process_case(
    #         root_dir,
    #         sample
    #     )

    # print("\nPreprocessing complete.")

    with open(DATASET_JSON) as f:
        data = json.load(f)

    root_dir = os.path.dirname(DATASET_JSON)

    sample = data['training'][1]

    save_path = process_case(
        root_dir,
        sample
    )

    print(f"\nSaved: {save_path}")

    label_path = os.path.join(
        root_dir,
        sample['label'].replace('./dataset/', '')
    )

    label = nib.load(label_path).get_fdata(
        dtype=np.float32
    ).astype(np.int64)

    edge = create_edge(label)

    centerline = create_centerline(label)

    # middle slice
    z = label.shape[-1] // 2

    fig, axes = plt.subplots(
        1, 3,
        figsize=(15, 5)
    )

    axes[0].imshow(label[:, :, z], cmap='gray')
    axes[0].set_title("Label")

    axes[1].imshow(edge[:, :, z], cmap='gray')
    axes[1].set_title("Edge")

    axes[2].imshow(centerline[:, :, z], cmap='gray')
    axes[2].set_title("Centerline")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    plt.show()