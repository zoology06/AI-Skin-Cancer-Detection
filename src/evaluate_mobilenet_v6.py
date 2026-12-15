
import os
import json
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

IMAGE_SIZE = (160, 160)
BATCH_SIZE = 8

MODEL_PATH = "models/mobilenet_v6_sqrt_balanced_final.keras"

CLASS_NAMES_PATH = "models/class_names.json"

SPLIT_DIR = "data/splits"

IMAGE_DIRS = [
    "data/raw/HAM10000_images_part_1",
    "data/raw/HAM10000_images_part_2"
]

REPORT_DIR = "reports"

REPORT_PREFIX = "mobilenet_v6_sqrt_balanced"

os.makedirs(REPORT_DIR, exist_ok=True)

print("\n========================================")
print("HAM10000 EXPERIMENT 6 EVALUATION")
print("MOBILENETV2 - SQRT BALANCED SAMPLING")
print("========================================")


# =====================================================
# 2. LOAD CLASS NAMES
# =====================================================

print("\nLoading class names...")

if not os.path.exists(CLASS_NAMES_PATH):
    raise FileNotFoundError(CLASS_NAMES_PATH)

with open(CLASS_NAMES_PATH, "r") as f:
    class_names = json.load(f)

if len(class_names) != len(set(class_names)):
    raise ValueError("Duplicate class names detected!")

num_classes = len(class_names)

if num_classes != 7:
    raise ValueError(
        f"Expected 7 classes, found {num_classes}"
    )

print("Classes:", class_names)
print("Number of classes:", num_classes)


# =====================================================
# 3. VERIFY MODEL
# =====================================================

print("\nChecking trained model...")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

print("Model found:", MODEL_PATH)


# =====================================================
# 4. MAP IMAGE PATHS
# =====================================================

print("\nMapping HAM10000 images...")

image_paths = {}

for folder in IMAGE_DIRS:

    if not os.path.isdir(folder):
        raise FileNotFoundError(folder)

    for filename in os.listdir(folder):

        if filename.lower().endswith(".jpg"):

            image_id = os.path.splitext(filename)[0]

            image_paths[image_id] = os.path.join(
                folder,
                filename
            )

print("Total mapped images:", len(image_paths))


# =====================================================
# 5. LOAD TEST DATASET
# =====================================================

print("\nLoading test dataset...")

TEST_CSV = os.path.join(
    SPLIT_DIR,
    "test.csv"
)

if not os.path.exists(TEST_CSV):
    raise FileNotFoundError(TEST_CSV)

test_df = pd.read_csv(TEST_CSV)

required_columns = [
    "image_id",
    "dx",
    "lesion_id"
]

for column in required_columns:

    if column not in test_df.columns:
        raise ValueError(
            f"Missing column: {column}"
        )

if test_df["image_id"].duplicated().any():
    raise ValueError("Duplicate test image IDs!")

test_df["image_path"] = test_df["image_id"].map(
    image_paths
)

if test_df["image_path"].isna().any():
    raise FileNotFoundError(
        "Missing test images detected!"
    )

label_to_index = {
    name: i for i, name in enumerate(class_names)
}

test_df["label"] = test_df["dx"].map(
    label_to_index
)

if test_df["label"].isna().any():
    raise ValueError("Unknown disease labels!")

test_df["label"] = test_df["label"].astype(int)

test_df = test_df.reset_index(drop=True)

if len(test_df) == 0:
    raise ValueError("Test dataset is empty!")

print("Total test images:", len(test_df))

print("\nTest class distribution:")

print(
    test_df["dx"].value_counts().reindex(
        class_names,
        fill_value=0
    )
)

test_counts = np.bincount(
    test_df["label"].values,
    minlength=num_classes
)

if np.any(test_counts == 0):
    raise ValueError(
        "A class is missing from the test dataset!"
    )


# =====================================================
# 6. VERIFY LESION LEAKAGE
# =====================================================

print("\nChecking lesion leakage...")

train_df = pd.read_csv(
    f"{SPLIT_DIR}/train.csv"
)

val_df = pd.read_csv(
    f"{SPLIT_DIR}/validation.csv"
)

for df in [train_df, val_df]:

    if "lesion_id" not in df.columns:
        raise ValueError(
            "lesion_id column missing!"
        )

train_ids = set(
    train_df["lesion_id"].dropna()
)

val_ids = set(
    val_df["lesion_id"].dropna()
)

test_ids = set(
    test_df["lesion_id"].dropna()
)

train_test = train_ids.intersection(test_ids)

val_test = val_ids.intersection(test_ids)

train_val = train_ids.intersection(val_ids)

print("Train-Test overlap:", len(train_test))
print("Validation-Test overlap:", len(val_test))
print("Train-Validation overlap:", len(train_val))

if train_test or val_test or train_val:
    raise ValueError(
        "Lesion leakage detected!"
    )

print("Lesion leakage: ZERO")


# =====================================================
# 7. LOAD TRAINED MODEL
# =====================================================

print("\nLoading MobileNetV2 Experiment 6 model...")

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

output_classes = model.output_shape[-1]

if output_classes != num_classes:
    raise ValueError(
        f"Model outputs {output_classes} classes, "
        f"expected {num_classes}."
    )

print("Model loaded successfully!")
print("Output classes:", output_classes)


# =====================================================
# 8. IMAGE PREPROCESSING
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

    # Same preprocessing as training

    image = (
        tf.keras.applications
        .mobilenet_v2
        .preprocess_input(image)
    )

    return image, label


# =====================================================
# 9. CREATE TEST DATASET
# =====================================================

print("\nCreating test dataset...")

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

dataset = dataset.prefetch(
    tf.data.AUTOTUNE
)

print("Test dataset ready!")


# =====================================================
# 10. GENERATE PREDICTIONS
# =====================================================

print("\nGenerating predictions...")

predictions = model.predict(
    dataset,
    verbose=1
)

if predictions.ndim != 2:
    raise ValueError("Unexpected prediction shape!")

if predictions.shape[1] != num_classes:
    raise ValueError("Incorrect prediction class count!")

if not np.all(np.isfinite(predictions)):
    raise ValueError("Invalid prediction values!")

y_true = test_df["label"].values

y_pred = np.argmax(
    predictions,
    axis=1
)

confidence = np.max(
    predictions,
    axis=1
)

if len(y_true) != len(y_pred):
    raise ValueError("Prediction count mismatch!")

print("Predictions generated successfully!")


# =====================================================
# 11. PERFORMANCE METRICS
# =====================================================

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

test_loss_values = (
    tf.keras.losses.sparse_categorical_crossentropy(
        y_true,
        predictions
    ).numpy()
)

test_loss = float(
    np.mean(test_loss_values)
)

print("\n========================================")
print("EXPERIMENT 6 TEST RESULTS")
print("SQRT BALANCED SAMPLING")
print("========================================")

print(f"Test Accuracy:       {accuracy * 100:.2f}%")
print(f"Test Loss (CE):      {test_loss:.4f}")
print(f"Macro F1:            {macro_f1:.4f}")
print(f"Weighted F1:         {weighted_f1:.4f}")
print(f"Balanced Accuracy:   {balanced_accuracy:.4f}")


# =====================================================
# 12. CLASSIFICATION REPORT
# =====================================================

print("\nCLASSIFICATION REPORT")
print("======================")

report = classification_report(
    y_true,
    y_pred,
    labels=np.arange(num_classes),
    target_names=class_names,
    output_dict=True,
    zero_division=0
)

print(
    classification_report(
        y_true,
        y_pred,
        labels=np.arange(num_classes),
        target_names=class_names,
        zero_division=0
    )
)

report_df = pd.DataFrame(report).transpose()

report_df.to_csv(
    f"{REPORT_DIR}/{REPORT_PREFIX}_classification_report.csv"
)


# =====================================================
# 13. CONFUSION MATRIX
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

plt.title(
    "Experiment 6 - Confusion Matrix"
)

plt.xlabel("Predicted Label")
plt.ylabel("True Label")

plt.tight_layout()

plt.savefig(
    f"{REPORT_DIR}/{REPORT_PREFIX}_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =====================================================
# 14. NORMALIZED CONFUSION MATRIX
# =====================================================

cm_normalized = np.divide(
    cm.astype(float),
    cm.sum(axis=1, keepdims=True),
    out=np.zeros_like(cm, dtype=float),
    where=cm.sum(axis=1, keepdims=True) != 0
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

plt.title(
    "Experiment 6 - Normalized Confusion Matrix"
)

plt.xlabel("Predicted Label")
plt.ylabel("True Label")

plt.tight_layout()

plt.savefig(
    f"{REPORT_DIR}/{REPORT_PREFIX}_normalized_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =====================================================
# 15. PER-CLASS CLINICAL METRICS
# =====================================================

print("\nPER-CLASS CLINICAL METRICS")
print("==========================")

class_metrics = []

total_samples = cm.sum()

for i, class_name in enumerate(class_names):

    TP = cm[i, i]

    FN = cm[i, :].sum() - TP

    FP = cm[:, i].sum() - TP

    TN = total_samples - (TP + FN + FP)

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

    f1 = report[class_name]["f1-score"]

    class_metrics.append({

        "class": class_name,

        "true_positives": int(TP),

        "false_positives": int(FP),

        "false_negatives": int(FN),

        "true_negatives": int(TN),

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
# 16. SAVE TEST PREDICTIONS
# =====================================================

print("\nSaving predictions...")

test_df["predicted_label"] = [
    class_names[i] for i in y_pred
]

test_df["confidence"] = confidence

test_df["correct_prediction"] = (
    y_true == y_pred
)

test_df.to_csv(
    f"{REPORT_DIR}/{REPORT_PREFIX}_test_predictions.csv",
    index=False
)


# =====================================================
# 17. ERROR ANALYSIS
# =====================================================

print("\nPerforming error analysis...")

errors_df = test_df[
    ~test_df["correct_prediction"]
].copy()

errors_df.to_csv(
    f"{REPORT_DIR}/{REPORT_PREFIX}_error_analysis.csv",
    index=False
)

incorrect_predictions = len(errors_df)

correct_predictions = (
    len(test_df) - incorrect_predictions
)

print("Correct predictions:", correct_predictions)

print("Incorrect predictions:", incorrect_predictions)


# =====================================================
# 18. SAVE SUMMARY METRICS
# =====================================================

summary = {

    "experiment": "Experiment 6 - Square Root Balanced Sampling",

    "architecture": "MobileNetV2",

    "sampling": "Square-root inverse frequency",

    "loss": "Sparse Categorical Crossentropy",

    "model_path": MODEL_PATH,

    "image_size": list(IMAGE_SIZE),

    "batch_size": BATCH_SIZE,

    "test_images": int(len(test_df)),

    "test_accuracy": float(accuracy),

    "test_loss": float(test_loss),

    "macro_f1": float(macro_f1),

    "weighted_f1": float(weighted_f1),

    "balanced_accuracy": float(balanced_accuracy),

    "correct_predictions": int(correct_predictions),

    "incorrect_predictions": int(incorrect_predictions),

    "class_names": class_names,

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
# 19. FINAL REPORT
# =====================================================

print("\n========================================")
print("EXPERIMENT 6 EVALUATION COMPLETED!")
print("========================================")

print(f"Test Accuracy:       {accuracy * 100:.2f}%")

print(f"Test Loss (CE):      {test_loss:.4f}")

print(f"Macro F1:            {macro_f1:.4f}")

print(f"Weighted F1:         {weighted_f1:.4f}")

print(f"Balanced Accuracy:   {balanced_accuracy:.4f}")

print(f"Correct Predictions: {correct_predictions}")

print(f"Incorrect Predictions: {incorrect_predictions}")

print("\nReports saved in:", REPORT_DIR)

generated_files = [

    f"{REPORT_PREFIX}_classification_report.csv",

    f"{REPORT_PREFIX}_confusion_matrix.csv",

    f"{REPORT_PREFIX}_confusion_matrix.png",

    f"{REPORT_PREFIX}_normalized_confusion_matrix.csv",

    f"{REPORT_PREFIX}_normalized_confusion_matrix.png",

    f"{REPORT_PREFIX}_class_metrics.csv",

    f"{REPORT_PREFIX}_test_predictions.csv",

    f"{REPORT_PREFIX}_error_analysis.csv",

    f"{REPORT_PREFIX}_metrics.json"

]

print("\nGenerated files:")

for i, filename in enumerate(generated_files, 1):

    print(f"{i}. {filename}")

print("\nALL EVALUATION TASKS COMPLETED!")

print("\nHAM10000 EXPERIMENT 6 FINISHED!")
