
import os
import pandas as pd
from sklearn.model_selection import train_test_split

# ==========================================
# CONFIGURATION
# ==========================================

METADATA_PATH = "data/raw/HAM10000_metadata.csv"
OUTPUT_DIR = "data/splits"

RANDOM_STATE = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==========================================
# LOAD DATASET
# ==========================================

print("\nLoading HAM10000 metadata...")

df = pd.read_csv(METADATA_PATH)

print("Total images:", len(df))

# Check required columns
required_columns = ["image_id", "lesion_id", "dx"]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Missing required column: {column}")

# Check missing values
if df[required_columns].isnull().any().any():
    raise ValueError("Missing values found in required columns!")

# Check duplicate image IDs
if df["image_id"].duplicated().any():
    raise ValueError("Duplicate image IDs found!")


# ==========================================
# VERIFY LESION DIAGNOSES
# ==========================================

print("\nChecking lesion diagnoses...")

diagnosis_counts = df.groupby("lesion_id")["dx"].nunique()

if (diagnosis_counts > 1).any():
    raise ValueError(
        "Some lesion IDs have multiple diagnoses!"
    )

print("Lesion diagnosis verification: PASSED")


# ==========================================
# CREATE LESION-LEVEL DATAFRAME
# ==========================================

lesions = (
    df.groupby("lesion_id", as_index=False)["dx"]
    .first()
)

print("\nTotal unique lesions:", len(lesions))

print("\nLesion class distribution:")
print(lesions["dx"].value_counts())


# ==========================================
# STRATIFIED GROUP SPLITTING
# ==========================================

print("\nCreating dataset splits...")

# 70% Training and 30% Temporary
train_lesions, temp_lesions = train_test_split(
    lesions,
    test_size=0.30,
    random_state=RANDOM_STATE,
    stratify=lesions["dx"]
)

# 15% Validation and 15% Testing
val_lesions, test_lesions = train_test_split(
    temp_lesions,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=temp_lesions["dx"]
)


# ==========================================
# EXPAND LESIONS INTO IMAGE DATAFRAMES
# ==========================================

train_df = df[
    df["lesion_id"].isin(train_lesions["lesion_id"])
].copy()

val_df = df[
    df["lesion_id"].isin(val_lesions["lesion_id"])
].copy()

test_df = df[
    df["lesion_id"].isin(test_lesions["lesion_id"])
].copy()


# ==========================================
# SAVE DATASET SPLITS
# ==========================================

train_df.to_csv(
    f"{OUTPUT_DIR}/train.csv",
    index=False
)

val_df.to_csv(
    f"{OUTPUT_DIR}/validation.csv",
    index=False
)

test_df.to_csv(
    f"{OUTPUT_DIR}/test.csv",
    index=False
)

print("\nDataset split files saved successfully!")


# ==========================================
# LESION-LEVEL LEAKAGE VERIFICATION
# ==========================================

print("\n========== LESION LEAKAGE CHECK ==========")

train_ids = set(train_df["lesion_id"])
val_ids = set(val_df["lesion_id"])
test_ids = set(test_df["lesion_id"])

train_val_overlap = train_ids & val_ids
train_test_overlap = train_ids & test_ids
val_test_overlap = val_ids & test_ids

print("Train-Validation overlap:", len(train_val_overlap))
print("Train-Test overlap:", len(train_test_overlap))
print("Validation-Test overlap:", len(val_test_overlap))

assert len(train_val_overlap) == 0
assert len(train_test_overlap) == 0
assert len(val_test_overlap) == 0

print("Lesion-level leakage: ZERO")


# ==========================================
# IMAGE-LEVEL LEAKAGE VERIFICATION
# ==========================================

print("\n========== IMAGE LEAKAGE CHECK ==========")

train_images = set(train_df["image_id"])
val_images = set(val_df["image_id"])
test_images = set(test_df["image_id"])

train_val_image_overlap = train_images & val_images
train_test_image_overlap = train_images & test_images
val_test_image_overlap = val_images & test_images

print("Train-Validation image overlap:",
      len(train_val_image_overlap))

print("Train-Test image overlap:",
      len(train_test_image_overlap))

print("Validation-Test image overlap:",
      len(val_test_image_overlap))

assert len(train_val_image_overlap) == 0
assert len(train_test_image_overlap) == 0
assert len(val_test_image_overlap) == 0

print("Image-level leakage: ZERO")


# ==========================================
# DATASET SPLIT SUMMARY
# ==========================================

print("\n========== DATASET SUMMARY ==========")

total_images = 0

for name, data in [
    ("TRAIN", train_df),
    ("VALIDATION", val_df),
    ("TEST", test_df)
]:

    print(f"\n{name} SET")

    print("Images:", len(data))
    print("Unique lesions:", data["lesion_id"].nunique())

    total_images += len(data)

    print("\nImage-level class distribution:")
    print(data["dx"].value_counts())

    print("\nImage-level class percentages:")
    print(
        (data["dx"].value_counts(normalize=True) * 100)
        .round(2)
    )


# ==========================================
# LESION-LEVEL CLASS DISTRIBUTION
# ==========================================

print("\n========== LESION CLASS DISTRIBUTION ==========")

for name, data in [
    ("TRAIN", train_df),
    ("VALIDATION", val_df),
    ("TEST", test_df)
]:

    lesion_data = data.drop_duplicates(
        subset=["lesion_id"]
    )

    distribution = (
        lesion_data["dx"]
        .value_counts(normalize=True) * 100
    )

    print(f"\n{name}")

    print(lesion_data["dx"].value_counts())

    print("\nClass percentages:")
    print(distribution.round(2))


# ==========================================
# FINAL VERIFICATION
# ==========================================

assert total_images == len(df)

assert (
    len(train_df) +
    len(val_df) +
    len(test_df)
) == len(df)

print("\n====================================")
print("DATASET SPLITTING COMPLETED!")
print("====================================")

print("Total images:", total_images)

print("Training images:", len(train_df))
print("Validation images:", len(val_df))
print("Testing images:", len(test_df))

print("\nLesion-level leakage: ZERO")
print("Image-level leakage: ZERO")
print("Dataset integrity: VERIFIED")

print("\nSplit ratio: 70% / 15% / 15% (by lesions)")

print("\nAll verification checks passed!")
print("CSV files saved in:", OUTPUT_DIR)
