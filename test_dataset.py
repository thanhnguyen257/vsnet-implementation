import os
import glob
import nibabel as nib
import numpy as np
from tqdm import tqdm

folder = "Task08_HepaticVessel/labelsTr"

files = sorted(glob.glob(os.path.join(folder, "*.nii.gz")))

label_count = 0
non_label_count = 0

label_files = []
non_label_files = []

for path in tqdm(files):

    try:
        data = nib.load(path).get_fdata()

        unique_vals = np.unique(data)

        is_label = (
            len(unique_vals) <= 10
            and np.all(unique_vals == unique_vals.astype(int))
        )

        if is_label:
            label_count += 1
            label_files.append(os.path.basename(path))
        else:
            non_label_count += 1
            non_label_files.append(os.path.basename(path))

    except Exception:
        non_label_count += 1
        non_label_files.append(os.path.basename(path))

print(f"Total files      : {len(files)}")
print(f"Label files      : {label_count}")
print(f"Non-label files  : {non_label_count}")

if non_label_files:
    print("\nNon-label files:")
    for f in non_label_files:
        print(f)