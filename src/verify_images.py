
import os
from glob import glob
from PIL import Image
from collections import Counter

# Dataset image folders
folders = [
    "data/raw/HAM10000_images_part_1",
    "data/raw/HAM10000_images_part_2"
]

files = []

for folder in folders:
    files.extend(glob(os.path.join(folder, "*.jpg")))

print("HAM10000 IMAGE VERIFICATION")
print("=" * 40)

print("Total images found:", len(files))

corrupted = []
image_sizes = Counter()
image_modes = Counter()

for i, file in enumerate(files):
    try:
        with Image.open(file) as img:
            img.verify()

        with Image.open(file) as img:
            image_sizes[img.size] += 1
            image_modes[img.mode] += 1

    except Exception:
        corrupted.append(file)

print("\nImage sizes:")
for size, count in image_sizes.items():
    print(size, ":", count)

print("\nImage modes:")
for mode, count in image_modes.items():
    print(mode, ":", count)

print("\nCorrupted images:", len(corrupted))

if corrupted:
    print("Corrupted file examples:")
    for file in corrupted[:10]:
        print(file)

print("\nVerification completed!")
