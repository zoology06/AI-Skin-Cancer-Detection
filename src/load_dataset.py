
import os
import pandas as pd
import numpy as np
from PIL import Image

# Configuration
IMAGE_SIZE = (224, 224)
SPLIT_DIR = "data/splits"
OUTPUT_DIR = "data/processed"

IMAGE_DIRS = [
    "data/raw/HAM10000_images_part_1",
    "data/raw/HAM10000_images_part_2"
]

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Create image ID to path mapping
image_paths = {}

for folder in IMAGE_DIRS:
    for filename in os.listdir(folder):
        if filename.lower().endswith(".jpg"):
            image_id = os.path.splitext(filename)[0]
            image_paths[image_id] = os.path.join(folder, filename)

# Load and process each split
for split in ["train", "validation", "test"]:

    print(f"\nLoading {split} dataset...")

    df = pd.read_csv(f"{SPLIT_DIR}/{split}.csv")

    images = []
    labels = []

    for _, row in df.iterrows():

        image_id = row["image_id"]
        image_path = image_paths.get(image_id)

        if image_path is None:
            continue

        try:
            img = Image.open(image_path).convert("RGB")
            img = img.resize(IMAGE_SIZE)

            img_array = np.array(img, dtype=np.float32) / 255.0

            images.append(img_array)
            labels.append(row["dx"])

        except Exception as e:
            print("Error:", image_id, e)

    images = np.array(images, dtype=np.float32)
    labels = np.array(labels)

    np.save(f"{OUTPUT_DIR}/{split}_images.npy", images)
    np.save(f"{OUTPUT_DIR}/{split}_labels.npy", labels)

    print("Images loaded:", len(images))
    print("Image shape:", images.shape)

print("\nDataset loading completed!")
