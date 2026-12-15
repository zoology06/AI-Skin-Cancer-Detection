
import os
import json
import gc
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score,
    balanced_accuracy_score
)


# =====================================================
# 1. CONFIGURATION
# =====================================================

BATCH_SIZE = 8
IMAGE_SIZE = (224, 224)

SPLIT_DIR = "data/splits"
MODEL_DIR = "models"
REPORT_DIR = "reports"

MODEL_PATH = f"{MODEL_DIR}/best_model.keras"
CLASS_NAMES_PATH = f"{MODEL_DIR}/class_names.json"

REPORT_PREFIX = "mobilenet"  # Original CNN model report prefix

IMAGE_DIRS = [
    "data/raw/HAM10000_images_part_1",
    "data/raw/HAM10000_images_part_2"
]

os.makedirs(REPORT_DIR, exist_ok=True)

tf.keras.backend.clear_session()
gc.collect()

print("\n========================================")
print("HAM10000 CNN MODEL EVALUATION")
print("========================================")


# =====================================================
# 2. VERIFY FILES
# =====================================================

print("\nChecking required files...")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not os.path.exists(CLASS_NAMES_PATH):
    raise FileNotFoundError(
        f"Class names not found: {CLASS_NAMES_PATH}"
    )

for folder in IMAGE_DIRS:
    if not os.path.isdir(folder):
        raise FileNotFoundError(
            f"Image directory not found: {folder}"
        )

print("All required files found!")


# =====================================================
# 3. LOAD CLASS NAMES
# =====================================================

print("\nLoading class names...")

with open(CLASS_NAMES_PATH, "r") as f:
    class_names = json.load(f)

if not isinstance(class_names, list):
    raise ValueError("Class names must be a list.")

if len(class_names) != 7:
    raise ValueError(
        f"Expected 7 classes, found {len(class_names)}"
    )

if len(class_names) != len(set(class_names)):
    raise ValueError("Duplicate class names detected.")

num_classes = len(class_names)

print("Classes:", class_names)
print("Number of classes:", num_classes)


# =====================================================
# 4. MAP IMAGE PATHS
# =====================================================

print("\nMapping image paths...")

image_paths = {}

for folder in IMAGE_DIRS:

    for filename in os.listdir(folder):

        if filename.lower().endswith(".jpg"):

            image_id = os.path.splitext(filename)[0]

            if image_id in image_paths:
                raise ValueError(
                    f"Duplicate image ID: {image_id}"
                )

            image_paths[image_id] = os.path.join(
                folder,
                filename
            )

print("Total mapped images:", len(image_paths))


# =====================================================
# 5. LOAD TEST DATASET
# =====================================================

print("\nLoading test dataset...")

TEST_CSV = f"{SPLIT_DIR}/test.csv"

if not os.path.exists(TEST_CSV):
    raise FileNotFoundError(TEST_CSV)

test_df = pd.read_csv(TEST_CSV)

required_columns = ["image_id", "dx"]

for column in required_columns:

    if column not in test_df.columns:
        raise ValueError(
            f"Missing column: {column}"
        )

if test_df["image_id"].duplicated().any():
    raise ValueError("Duplicate image IDs in test dataset.")

original_count = len(test_df)

test_df["image_path"] = test_df["image_id"].map(
    image_paths
)

missing_images = test_df["image_path"].isna().sum()

if missing_images > 0:
    raise FileNotFoundError(
        f"{missing_images} test images are missing."
    )

label_to_index = {
    name: index
    for index, name in enumerate(class_names)
}

unknown_labels = set(test_df["dx"]) - set(class_names)

if unknown_labels:
    raise ValueError(
        f"Unknown disease labels: {unknown_labels}"
    )

test_df["label"] = test_df["dx"].map(
    label_to_index
).astype(int)

test_df = test_df.reset_index(drop=True)

print("Test images:", len(test_df))

test_counts = (
    test_df["dx"]
    .value_counts()
    .reindex(class_names, fill_value=0)
)

print("\nTest class distribution:")
print(test_counts)

if np.any(test_counts.values == 0):
    raise ValueError(
        "One or more classes are missing from test data."
    )


# =====================================================
# 6. LOAD TRAINED MODEL
# =====================================================

print("\nLoading trained CNN model...")

model = tf.keras.models.load_model(
    MODEL_PATH
)

if model.output_shape[-1] != num_classes:
    raise ValueError(
        "Model output classes do not match class names."
    )

print("Model loaded successfully!")
print("Model input shape:", model.input_shape)
print("Model output shape:", model.output_shape)


# =====================================================
# 7. IMAGE PREPROCESSING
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

    # Keep preprocessing consistent with CNN training.
    image = tf.cast(
        image,
        tf.float32
    ) / 255.0

    return image, label


# =====================================================
# 8. CREATE TEST DATASET
# =====================================================

print("\nCreating test dataset...")

paths = test_df["image_path"].values

labels = test_df["label"].values.astype(np.int32)

test_dataset = tf.data.Dataset.from_tensor_slices(
    (paths, labels)
)

test_dataset = test_dataset.map(
    load_image,
    num_parallel_calls=2
)

test_dataset = test_dataset.batch(
    BATCH_SIZE
)

test_dataset = test_dataset.prefetch(1)

print("Test dataset created!")


# =====================================================
# 9. GENERATE PREDICTIONS
# =====================================================

print("\nGenerating predictions...")

y_true = test_df["label"].values.astype(np.int32)

predictions = model.predict(
    test_dataset,
    verbose=1
)

if predictions.shape != (len(test_df), num_classes):
    raise ValueError(
        "Prediction shape does not match test dataset."
    )

if not np.all(np.isfinite(predictions)):
    raise ValueError("Invalid prediction values detected.")

if np.any(predictions < 0):
    raise ValueError("Negative prediction probabilities detected.")

if not np.allclose(
    predictions.sum(axis=1),
    1.0,
    atol=1e-3
):
    raise ValueError(
        "Model output is not normalized softmax probabilities."
    )

y_pred = np.argmax(
    predictions,
    axis=1
)

confidence = np.max(
    predictions,
    axis=1
)

print("Predictions generated successfully!")


# =====================================================
# 10. PERFORMANCE METRICS
# =====================================================

print("\nCalculating performance metrics...")

accuracy = accuracy_score(
    y_true,
    y_pred
)

macro_f1 = f1_score(
    y_true,
    y_pred,
    average="macro",
    zero_division=0
)

weighted_f1 = f1_score(
    y_true,
    y_pred,
    average="weighted",
    zero_division=0
)

balanced_accuracy = balanced_accuracy_score(
    y_true,
    y_pred
)

test_loss = float(
    np.mean(
        tf.keras.losses.sparse_categorical_crossentropy(
            y_true,
            predictions
        ).numpy()
    )
)

print("\n========================================")
print("TEST RESULTS")
print("========================================")

print(f"Test Accuracy:       {accuracy * 100:.2f}%")
print(f"Test Loss:            {test_loss:.4f}")
print(f"Macro F1:             {macro_f1:.4f}")
print(f"Weighted F1:          {weighted_f1:.4f}")
print(f"Balanced Accuracy:    {balanced_accuracy:.4f}")


# =====================================================
# 11. CLASSIFICATION REPORT
# =====================================================

print("\nCLASSIFICATION REPORT")
print("========================================")

report_text = classification_report(
    y_true,
    y_pred,
    labels=np.arange(num_classes),
    target_names=class_names,
    zero_division=0
)

print(report_text)

with open(
    f"{REPORT_DIR}/{REPORT_PREFIX}_classification_report.txt",
    "w"
) as f:

    f.write(report_text)

report_dict = classification_report(
    y_true,
    y_pred,
    labels=np.arange(num_classes),
    target_names=class_names,
    output_dict=True,
    zero_division=0
)

pd.DataFrame(
    report_dict
).transpose().to_csv(
    f"{REPORT_DIR}/{REPORT_PREFIX}_classification_metrics.csv"
)


# =====================================================
# 12. CONFUSION MATRIX
# =====================================================

print("\nGenerating confusion matrix...")

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=np.arange(num_classes)
)

pd.DataFrame(
    cm,
    index=class_names,
    columns=class_names
).to_csv(
    f"{REPORT_DIR}/{REPORT_PREFIX}_confusion_matrix.csv"
)

plt.figure(figsize=(11, 9))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title("HAM10000 - CNN Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")

plt.tight_layout()

plt.savefig(
    f"{REPORT_DIR}/{REPORT_PREFIX}_confusion_matrix.png",
    dpi=300
)

plt.close()


# =====================================================
# 13. NORMALIZED CONFUSION MATRIX
# =====================================================

row_sums = cm.sum(
    axis=1,
    keepdims=True
)

cm_normalized = np.divide(
    cm.astype(float),
    row_sums,
    out=np.zeros_like(cm, dtype=float),
    where=row_sums != 0
)

pd.DataFrame(
    cm_normalized,
    index=class_names,
    columns=class_names
).to_csv(
    f"{REPORT_DIR}/{REPORT_PREFIX}_normalized_confusion_matrix.csv"
)

plt.figure(figsize=(11, 9))

sns.heatmap(
    cm_normalized,
    annot=True,
    fmt=".2f",
    cmap="Blues",
    vmin=0,
    vmax=1,
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title("HAM10000 - CNN Normalized Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")

plt.tight_layout()

plt.savefig(
    f"{REPORT_DIR}/{REPORT_PREFIX}_normalized_confusion_matrix.png",
    dpi=300
)

plt.close()


# =====================================================
# 14. PER-CLASS METRICS
# =====================================================

print("\nPER-CLASS METRICS")
print("========================================")

class_metrics = []

total_samples = cm.sum()

for i, class_name in enumerate(class_names):

    TP = int(cm[i, i])

    FN = int(cm[i, :].sum() - TP)

    FP = int(cm[:, i].sum() - TP)

    TN = int(total_samples - TP - FN - FP)

    sensitivity = (
        TP / (TP + FN)
        if (TP + FN) > 0 else 0
    )

    specificity = (
        TN / (TN + FP)
        if (TN + FP) > 0 else 0
    )

    precision = (
        TP / (TP + FP)
        if (TP + FP) > 0 else 0
    )

    f1 = report_dict[class_name]["f1-score"]

    class_metrics.append({

        "class": class_name,
        "true_positives": TP,
        "false_positives": FP,
        "false_negatives": FN,
        "true_negatives": TN,
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "precision": float(precision),
        "f1_score": float(f1)

    })

    print(f"\n{class_name}")
    print(f"TP:          {TP}")
    print(f"FP:          {FP}")
    print(f"FN:          {FN}")
    print(f"TN:          {TN}")
    print(f"Sensitivity: {sensitivity:.4f}")
    print(f"Specificity: {specificity:.4f}")
    print(f"Precision:   {precision:.4f}")
    print(f"F1-score:    {f1:.4f}")


class_metrics_df = pd.DataFrame(
    class_metrics
)

class_metrics_df.to_csv(
    f"{REPORT_DIR}/{REPORT_PREFIX}_class_metrics.csv",
    index=False
)


# =====================================================
# 15. SAVE INDIVIDUAL PREDICTIONS + PROBABILITIES
# =====================================================

print("\nSaving individual predictions...")

results_df = pd.DataFrame({

    "image_id": test_df["image_id"],

    "actual_class": [
        class_names[i] for i in y_true
    ],

    "predicted_class": [
        class_names[i] for i in y_pred
    ],

    "confidence": confidence,

    "correct_prediction": (
        y_true == y_pred
    )

})

# Save probability for every disease class.

for i, class_name in enumerate(class_names):

    results_df[
        f"probability_{class_name}"
    ] = predictions[:, i]

results_df.to_csv(
    f"{REPORT_DIR}/{REPORT_PREFIX}_test_predictions.csv",
    index=False
)

print("Individual predictions saved!")


# =====================================================
# 16. ERROR ANALYSIS
# =====================================================

print("\nPerforming error analysis...")

errors_df = results_df[
    ~results_df["correct_prediction"]
].copy()

errors_df.to_csv(
    f"{REPORT_DIR}/{REPORT_PREFIX}_error_analysis.csv",
    index=False
)

correct_predictions = int(
    np.sum(y_true == y_pred)
)

incorrect_predictions = int(
    np.sum(y_true != y_pred)
)

print("Correct predictions:", correct_predictions)
print("Incorrect predictions:", incorrect_predictions)


# =====================================================
# 17. SAVE SUMMARY JSON
# =====================================================

summary = {

    "model": "Original CNN",

    "model_path": MODEL_PATH,

    "image_size": list(IMAGE_SIZE),

    "batch_size": BATCH_SIZE,

    "test_images": int(len(test_df)),

    "test_accuracy": float(accuracy),

    "test_loss": float(test_loss),

    "macro_f1": float(macro_f1),

    "weighted_f1": float(weighted_f1),

    "balanced_accuracy": float(balanced_accuracy),

    "correct_predictions": correct_predictions,

    "incorrect_predictions": incorrect_predictions,

    "class_names": class_names,

    "class_distribution": {
        class_names[i]: int(test_counts.iloc[i])
        for i in range(num_classes)
    },

    "per_class_metrics": class_metrics

}

with open(
    f"{REPORT_DIR}/{REPORT_PREFIX}_metrics.json",
    "w"
) as f:

    json.dump(
        summary,
        f,
        indent=4
    )


# =====================================================
# 18. FINAL SUMMARY
# =====================================================

print("\n========================================")
print("CNN EVALUATION COMPLETED!")
print("========================================")

print(f"Test Images:          {len(test_df)}")
print(f"Test Accuracy:       {accuracy * 100:.2f}%")
print(f"Test Loss:            {test_loss:.4f}")
print(f"Macro F1:             {macro_f1:.4f}")
print(f"Weighted F1:          {weighted_f1:.4f}")
print(f"Balanced Accuracy:    {balanced_accuracy:.4f}")

print(f"Correct Predictions:  {correct_predictions}")
print(f"Incorrect Predictions:{incorrect_predictions}")

print("\nGenerated reports:")

generated_files = [

    f"{REPORT_PREFIX}_classification_report.txt",
    f"{REPORT_PREFIX}_classification_metrics.csv",
    f"{REPORT_PREFIX}_confusion_matrix.csv",
    f"{REPORT_PREFIX}_confusion_matrix.png",
    f"{REPORT_PREFIX}_normalized_confusion_matrix.csv",
    f"{REPORT_PREFIX}_normalized_confusion_matrix.png",
    f"{REPORT_PREFIX}_class_metrics.csv",
    f"{REPORT_PREFIX}_test_predictions.csv",
    f"{REPORT_PREFIX}_error_analysis.csv",
    f"{REPORT_PREFIX}_metrics.json"

]

for i, filename in enumerate(generated_files, 1):
    print(f"{i}. {filename}")

print("\nALL CNN EVALUATION TASKS COMPLETED!")
