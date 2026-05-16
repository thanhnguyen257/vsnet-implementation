import json
import os
import glob
from tqdm import tqdm

def check_files(file_path):
    if not os.path.exists(file_path):
        print(f"Path {file_path} exists")
        return

    if not os.path.isfile(file_path):
        print(f"{file_path} is a file")

with open('dataset/dataset.json', 'r') as file:
    data = json.load(file)
    training_path = data["training"]
    testing_path = data["test"]
    
    for train_couple in tqdm(training_path):
        check_files(train_couple["image"])
        check_files(train_couple["label"])

    for test in tqdm(testing_path):
        check_files(test)

    test_files_path = sorted(glob.glob(os.path.join("./dataset/imagesTs", "*.nii.gz")))
    set_testing_path = set(testing_path)
    for path in test_files_path:
        if path not in set_testing_path:
            print(f"{path} not in dataset.json")