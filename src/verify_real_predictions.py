
import os
import json
import numpy as np
import pandas as pd
import tensorflow as tf

# =====================================================
# 1. CONFIGURATION
# =====================================================

IMAGE_SIZE = (160, 160)
BATCH_SIZE = 8

MODEL_PATH = "models/mobilenet_v2_tempered_final.keras"
CLASS_NAMES_PATH = "models/class_names.json"

TEST_CSV = "data/splits/test.csv"

IMAGE_DIRS = [
    "data/raw/HAM10000_images_part_1",
    "data/raw/HAM10000_images_part_2"
]

SAVED_PREDICTIONS = (
    "reports/mobilenet_v2_tempered_test_predictions.csv"
)

OUTPUT_PATH = "reports/real_prediction_verification.csv"

# =====================================================
# 2. LOAD CLASS NAMES
# =====================================================

with open(CLASS_NAMES_PATH, "r") as f:
    class_names = json.load(f)

print("Classes:", class_names)

# =====================================================
# 3. MAP IMAGE PATHS
# =====================================================

image_paths = {}

for folder in IMAGE_DIRS:
    if not os.path.isdir(folder):
        raise FileNotFoundError(folder)

    for filename in os.listdir(folder):
        if filename.lower().endswith(".jpg"):
            image_id = os.path.splitext(filename)[0]
            image_paths[image_id] = os.path.join(
                folder, filename
            )

print("Mapped images:", len(image_paths))

# =====================================================
# 4. LOAD TEST DATA
# =====================================================

test_df = pd.read_csv(TEST_CSV)

if test_df["image_id"].duplicated().any():
    raise ValueError("Duplicate test image IDs!")

test_df["image_path"] = test_df["image_id"].map(image_paths)

if test_df["image_path"].isna().any():
    raise FileNotFoundError("Some test images are missing!")

label_to_index = {
    name: i for i, name in enumerate(class_names)
}

test_df["label"] = test_df["dx"].map(label_to_index)

if test_df["label"].isna().any():
    raise ValueError("Unknown labels in test CSV!")

test_df["label"] = test_df["label"].astype(int)

test_df = test_df.reset_index(drop=True)

print("Test images:", len(test_df))

# =====================================================
# 5. LOAD MODEL
# =====================================================

print("\nLoading saved model...")

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print("Model loaded:", model.input_shape)
print("Output shape:", model.output_shape)

if model.output_shape[-1] != len(class_names):
    raise ValueError("Model/class count mismatch!")

# =====================================================
# 6. EXACT SAME PREPROCESSING
# =====================================================

def load_image(path, label):

    image = tf.io.read_file(path)

    image = tf.io.decode_jpeg(
        image,
        channels=3
    )

    image = tf.image.resize(
        image,
        IMAGE_SIZE
    )

    image = tf.cast(
        image,
        tf.float32
    )

    image = (
        tf.keras.applications
        .mobilenet_v2
        .preprocess_input(image)
    )

    return image, label


dataset = tf.data.Dataset.from_tensor_slices(
    (
        test_df["image_path"].values,
        test_df["label"].values.astype(np.int32)
    )
)

dataset = dataset.map(
    load_image,
    num_parallel_calls=tf.data.AUTOTUNE
)

dataset = dataset.batch(BATCH_SIZE)
dataset = dataset.prefetch(tf.data.AUTOTUNE)

# =====================================================
# 7. FRESH PREDICTIONS
# =====================================================

print("\nGenerating fresh predictions...")

fresh_probabilities = model.predict(
    dataset,
    verbose=1
)

if not np.all(np.isfinite(fresh_probabilities)):
    raise ValueError("Invalid prediction values!")

fresh_predictions = np.argmax(
    fresh_probabilities,
    axis=1
)

fresh_confidence = np.max(
    fresh_probabilities,
    axis=1
)

# =====================================================
# 8. LOAD OLD SAVED PREDICTIONS
# =====================================================

old_df = pd.read_csv(SAVED_PREDICTIONS)

required = [
    "image_id",
    "predicted_label",
    "confidence"
]

for col in required:
    if col not in old_df.columns:
        raise ValueError(f"Missing saved CSV column: {col}")

prob_cols = [
    f"probability_{name}" for name in class_names
]

for col in prob_cols:
    if col not in old_df.columns:
        raise ValueError(f"Missing probability column: {col}")

if old_df["image_id"].duplicated().any():
    raise ValueError("Duplicate IDs in saved predictions!")

# =====================================================
# 9. MATCH BY IMAGE ID
# =====================================================

fresh_df = pd.DataFrame({
    "image_id": test_df["image_id"].values,
    "true_label": test_df["dx"].values,
    "fresh_prediction": [
        class_names[i] for i in fresh_predictions
    ],
    "fresh_confidence": fresh_confidence
})

for i, name in enumerate(class_names):
    fresh_df[f"fresh_{name}"] = fresh_probabilities[:, i]

comparison = fresh_df.merge(
    old_df[["image_id", "predicted_label",
            "confidence"] + prob_cols],
    on="image_id",
    how="outer",
    indicator=True,
    validate="one_to_one"
)

print("\n========== IMAGE MATCHING ==========")

print("Fresh predictions:", len(fresh_df))
print("Old predictions:", len(old_df))
print("Matched:", (comparison["_merge"] == "both").sum())
print("Fresh only:", (comparison["_merge"] == "left_only").sum())
print("Old only:", (comparison["_merge"] == "right_only").sum())

matched = comparison[
    comparison["_merge"] == "both"
].copy()

if len(matched) != len(test_df) or len(old_df) != len(test_df):
    raise ValueError("Prediction files do not cover the same test set!")

# =====================================================
# 10. COMPARE PREDICTED LABELS
# =====================================================

label_match = (
    matched["fresh_prediction"].astype(str)
    ==
    matched["predicted_label"].astype(str)
)

print("\n========== PREDICTION CHECK ==========")
print("Identical labels:", label_match.sum())
print("Different labels:", (~label_match).sum())

# =====================================================
# 11. COMPARE CONFIDENCE
# =====================================================

confidence_diff = np.abs(
    matched["fresh_confidence"].to_numpy()
    - matched["confidence"].to_numpy()
)

print("\n========== CONFIDENCE CHECK ==========")

print("Mean absolute difference:", np.mean(confidence_diff))
print("Maximum absolute difference:", np.max(confidence_diff))

# =====================================================
# 12. COMPARE ALL SEVEN PROBABILITIES
# =====================================================

print("\n========== PROBABILITY CHECK ==========")

all_diffs = []

for name in class_names:

    old_col = f"probability_{name}"
    fresh_col = f"fresh_{name}"

    diff = np.abs(
        matched[fresh_col].to_numpy()
        - matched[old_col].to_numpy()
    )

    all_diffs.extend(diff.tolist())

    print(
        f"{name}: mean absolute difference = "
        f"{np.mean(diff):.10f}"
    )

all_diffs = np.asarray(all_diffs)

mean_probability_diff = np.mean(all_diffs)
max_probability_diff = np.max(all_diffs)

print("\nOverall mean probability difference:",
      mean_probability_diff)

print("Overall maximum probability difference:",
      max_probability_diff)

# Numerical tolerance for reproducibility check
TOLERANCE = 1e-5

probabilities_match = np.allclose(
    matched[
        [f"fresh_{name}" for name in class_names]
    ].to_numpy(),
    matched[
        prob_cols
    ].to_numpy(),
    atol=TOLERANCE,
    rtol=TOLERANCE
)

# =====================================================
# 13. SAVE VERIFICATION REPORT
# =====================================================

os.makedirs("reports", exist_ok=True)

matched.to_csv(
    OUTPUT_PATH,
    index=False
)

# =====================================================
# 14. FINAL RESULT
# =====================================================

print("\n========== FINAL VERIFICATION ==========")

print("Total matched images:", len(matched))
print("Identical predicted labels:", label_match.sum())
print("Different predicted labels:", (~label_match).sum())
print("Probability arrays match:", probabilities_match)

if label_match.all() and probabilities_match:
    print("\nSUCCESS: Saved predictions reproduced!")

elif label_match.all():
    print("\nPARTIAL SUCCESS: Labels match, but probabilities differ.")

else:
    print("\nWARNING: Fresh predictions differ from saved predictions.")

print("\nReport saved:", OUTPUT_PATH)
