from ultralytics.data.utils import check_det_dataset
import os

yaml_path = "dataset/data_custom.yaml"
print(f"Checking dataset at: {os.path.abspath(yaml_path)}")

try:
    check_det_dataset(yaml_path)
    print("Dataset validation successful!")
except Exception as e:
    print(f"Dataset validation failed with error: {e}")
