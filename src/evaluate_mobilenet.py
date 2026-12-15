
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

# EXPERIMENT 5: BALANCED SAMPLING

MODEL_PATH = (
    "models/mobilenet_v5_balanced_final.keras"
)

CLASS_NAMES_PATH = (
    "models/mobilenet_v5_balanced_class_names.json"
)

SPLIT_DIR = "data/splits"

IMAGE_DIRS = [
    "data/raw/HAM10000_images_part_1",
    "data/raw/HAM10000_images_part_2"
]

REPORT_DIR = "reports"

REPORT_PREFIX = "mobilenet_v5_balanced"

os.makedirs(REPORT_DIR, exist_ok=True)

print("\n========================================")
print("HAM10000 MOBILENETV2 EVALUATION")
print("EXPERIMENT 5: BALANCED SAMPLING")
print("========================================")


# =====================================================
# 2. LOAD CLASS NAMES
# =====================================================

print("\nLoading class names...")

if not os.path.exists(CLASS_NAMES_PATH):
    raise FileNotFoundError(
        f"Class names file not found: {CLASS_NAMES_PATH}"
    )

with open(CLASS_NAMES_PATH, "r") as f:
    class_names = json.load(f)

if not isinstance(class_names, list):
    raise ValueError("Class names must be a list!")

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
# 3. VERIFY MODEL FILE
# =====================================================

print("\nChecking model file...")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

print("Model found:", MODEL_PATH)


# =====================================================
# 4. MAP IMAGE PATHS
# =====================================================

print("\nMapping HAM10000 image paths...")

image_paths = {}

for folder in IMAGE_DIRS:

    if not os.path.isdir(folder):
        raise FileNotFoundError(
            f"Image directory not found: {folder}"
        )

    for filename in os.listdir(folder):

        if filename.lower().endswith(".jpg"):

            image_id = os.path.splitext(filename)[0]

            if image_id in image_paths:
                raise ValueError(
                    f"Duplicate image ID found: {image_id}"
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
            f"Missing required column: {column}"
        )

if test_df["image_id"].duplicated().any():
    raise ValueError(
        "Duplicate test image IDs detected!"
    )

original_count = len(test_df)

test_df["image_path"] = test_df["image_id"].map(
    image_paths
)

missing_images = test_df["image_path"].isna().sum()

if missing_images > 0:
    raise FileNotFoundError(
        f"{missing_images} test images are missing. "
        "Check image directories."
    )

# Encode labels using the Experiment 5 mapping.

label_to_index = {
    name: i
    for i, name in enumerate(class_names)
}

test_df["label"] = test_df["dx"].map(
    label_to_index
)

if test_df["label"].isna().any():
    unknown = test_df.loc[
        test_df["label"].isna(),
        "dx"
    ].unique()

    raise ValueError(
        f"Unknown disease labels: {unknown}"
    )

test_df["label"] = test_df["label"].astype(int)

test_df = test_df.reset_index(drop=True)

if len(test_df) == 0:
    raise ValueError("Test dataset is empty!")

print("Original test images:", original_count)
print("Valid test images:", len(test_df))
print("Removed images:", original_count - len(test_df))

print("\nTest class distribution:")

test_distribution = (
    test_df["dx"]
    .value_counts()
    .reindex(class_names, fill_value=0)
)

print(test_distribution)

test_counts = np.bincount(
    test_df["label"].values,
    minlength=num_classes
)

if np.any(test_counts == 0):
    raise ValueError(
        "One or more classes are missing from test dataset!"
    )


# =====================================================
# 6. VERIFY LESION LEAKAGE
# =====================================================

print("\nChecking lesion leakage...")

TRAIN_CSV = os.path.join(
    SPLIT_DIR,
    "train.csv"
)

VAL_CSV = os.path.join(
    SPLIT_DIR,
    "validation.csv"
)

if not os.path.exists(TRAIN_CSV):
    raise FileNotFoundError(TRAIN_CSV)

if not os.path.exists(VAL_CSV):
    raise FileNotFoundError(VAL_CSV)

train_df = pd.read_csv(TRAIN_CSV)

val_df = pd.read_csv(VAL_CSV)

for name, df in [
    ("Train", train_df),
    ("Validation", val_df)
]:

    if "lesion_id" not in df.columns:
        raise ValueError(
            f"lesion_id missing from {name} dataset!"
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

train_test_overlap = train_ids.intersection(
    test_ids
)

val_test_overlap = val_ids.intersection(
    test_ids
)

train_val_overlap = train_ids.intersection(
    val_ids
)

print("Train-Test overlap:", len(train_test_overlap))
print("Validation-Test overlap:", len(val_test_overlap))
print("Train-Validation overlap:", len(train_val_overlap))

if (
    train_test_overlap
    or val_test_overlap
    or train_val_overlap
):
    raise ValueError(
        "Lesion leakage detected! "
        "Check dataset splitting."
    )

print("Lesion leakage: ZERO")


# =====================================================
# 7. LOAD TRAINED MODEL
# =====================================================

print("\nLoading Experiment 5 MobileNetV2...")

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

output_classes = model.output_shape[-1]

if output_classes != num_classes:
    raise ValueError(
        f"Model outputs {output_classes} classes, "
        f"but class names contain {num_classes}."
    )

print("Model loaded successfully!")
print("Model output classes:", output_classes)

print("Model input shape:", model.input_shape)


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

    # Must exactly match Experiment 5 training.

    image = (
        tf.keras.applications
        .mobilenet_v2
        .preprocess_input(image)
    )

    return image, label


# =====================================================
# 9. CREATE TEST DATASET
# =====================================================

print("\nCreating TensorFlow test dataset...")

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

dataset = dataset.batch(
    BATCH_SIZE
)

dataset = dataset.prefetch(
    tf.data.AUTOTUNE
)

print("Test dataset created successfully!")


# =====================================================
# 10. GENERATE PREDICTIONS
# =====================================================

print("\nGenerating predictions...")

predictions = model.predict(
    dataset,
    verbose=1
)

if predictions.ndim != 2:
    raise ValueError(
        "Unexpected model prediction shape."
    )

if predictions.shape[1] != num_classes:
    raise ValueError(
        "Prediction output does not match class count."
    )

if not np.all(np.isfinite(predictions)):
    raise ValueError(
        "Non-finite prediction values detected!"
    )

if np.any(predictions < 0):
    raise ValueError(
        "Negative prediction probabilities detected!"
    )

if not np.allclose(
    predictions.sum(axis=1),
    1.0,
    atol=1e-3
):
    raise ValueError(
        "Model outputs do not appear to be softmax probabilities."
    )

y_true = test_df["label"].values

y_pred = np.argmax(
    predictions,
    axis=1
)

confidence = np.max(
    predictions,
    axis=1
)

if len(y_pred) != len(y_true):
    raise ValueError(
        "Prediction count does not match test image count."
    )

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

# Standard Sparse Categorical Crossentropy.
# This is not the training sampling strategy or
# a custom loss function.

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
print("EXPERIMENT 5 TEST RESULTS")
print("BALANCED SAMPLING")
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

report_df = pd.DataFrame(
    report
).transpose()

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
    "MobileNetV2 Balanced Sampling - Confusion Matrix"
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

plt.title(
    "MobileNetV2 Balanced Sampling - Normalized Confusion Matrix"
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

    TP = int(cm[i, i])

    FN = int(cm[i, :].sum() - TP)

    FP = int(cm[:, i].sum() - TP)

    TN = int(total_samples - (TP + FN + FP))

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

# Add probabilities for every class.

for i, class_name in enumerate(class_names):

    test_df[
        f"probability_{class_name}"
    ] = predictions[:, i]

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

print(
    "Incorrect predictions:",
    incorrect_predictions
)

print(
    "Correct predictions:",
    correct_predictions
)


# =====================================================
# 18. SAVE SUMMARY METRICS
# =====================================================

summary = {

    "model": "MobileNetV2",

    "experiment": "Balanced Sampling",

    "experiment_number": 5,

    "training_loss": "Sparse Categorical Crossentropy",

    "sampling_strategy": "Equal probability per class",

    "model_path": MODEL_PATH,

    "class_names_path": CLASS_NAMES_PATH,

    "image_size": list(IMAGE_SIZE),

    "test_images": int(len(test_df)),

    "test_accuracy": float(accuracy),

    "test_loss_sparse_categorical_crossentropy": float(test_loss),

    "macro_f1": float(macro_f1),

    "weighted_f1": float(weighted_f1),

    "balanced_accuracy": float(balanced_accuracy),

    "correct_predictions": int(correct_predictions),

    "incorrect_predictions": int(incorrect_predictions),

    "class_distribution": {
        class_names[i]: int(test_counts[i])
        for i in range(num_classes)
    },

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
print("EXPERIMENT 5 EVALUATION COMPLETED!")
print("BALANCED SAMPLING")
print("========================================")

print(f"Test Accuracy:         {accuracy * 100:.2f}%")

print(f"Test Loss (CE):        {test_loss:.4f}")

print(f"Macro F1:              {macro_f1:.4f}")

print(f"Weighted F1:           {weighted_f1:.4f}")

print(f"Balanced Accuracy:     {balanced_accuracy:.4f}")

print(f"Correct Predictions:   {correct_predictions}")

print(f"Incorrect Predictions: {incorrect_predictions}")

print("\nReports saved in:", REPORT_DIR)


# =====================================================
# 20. GENERATED FILES
# =====================================================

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


# =====================================================
# 21. FINAL COMPLETION
# =====================================================

print("\n========================================")
print("ALL EVALUATION TASKS COMPLETED!")
print("========================================")

print("Experiment: 5")

print("Architecture: MobileNetV2")

print("Strategy: Balanced Sampling")

print("Total test images:", len(test_df))

print("Test accuracy:", f"{accuracy * 100:.2f}%")

print("\nHAM10000 EXPERIMENT 5 FINISHED!")
