
import os
import pandas as pd
import numpy as np
from PIL import Image
from tqdm import tqdm
from sklearn.model_selection import train_test_split

# Dataset paths
METADATA_PATH = "data/raw/HAM10000_metadata.csv"

IMAGE_DIRS = [
    "data/raw/HAM10000_images_part_1",
    "data/raw/HAM10000_images_part_2"
]

# Output directory
OUTPUT_DIR = "data/processed"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Libraries imported successfully!")
print("Dataset paths configured!")

# Load metadata
df = pd.read_csv(METADATA_PATH)

# Create image ID to file path mapping
image_paths = {}

for folder in IMAGE_DIRS:
    for filename in os.listdir(folder):
        if filename.lower().endswith(".jpg"):
            image_id = os.path.splitext(filename)[0]
            image_paths[image_id] = os.path.join(folder, filename)

# Map image paths to metadata
df["image_path"] = df["image_id"].map(image_paths)

# Check mapping
print("\nMetadata loaded successfully!")
print("Total metadata rows:", len(df))
print("Matched images:", df["image_path"].notna().sum())
print("Unmatched images:", df["image_path"].isna().sum())
