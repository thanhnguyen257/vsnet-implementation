import os
import glob
from tqdm import tqdm
import hashlib
from collections import Counter
import re

def hash_file(filepath, algorithm='sha256'):
    hash_func = hashlib.new(algorithm)
    with open(filepath, 'rb') as file:
        while chunk := file.read(8192):
            hash_func.update(chunk)
    return hash_func.hexdigest()

def convert_to_num(filename):
    numbers = re.findall(r'\d+', filename)
    number = int(numbers[0]) if numbers else None
    return number

files_path_1 = sorted(glob.glob(os.path.join("dataset/images", "*.nii.gz")))
files_path_2 = sorted(glob.glob(os.path.join("dataset/labels", "*.nii.gz")))

file_hashes = []

for path in tqdm(files_path_1):
    file_hashes.append(convert_to_num(path))

for path in tqdm(files_path_2):
    file_hashes.append(convert_to_num(path))

count_file_hash = Counter(file_hashes)
for item in count_file_hash.items():
    print(item)

print(len(files_path_1))
print(len(files_path_2))
print(count_file_hash.total())
print(len(count_file_hash))