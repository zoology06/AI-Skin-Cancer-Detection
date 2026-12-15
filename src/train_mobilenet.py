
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


# ==========================================
# 1. CONFIGURATION
# ==========================================

IMAGE_SIZE = (160, 160)
BATCH_SIZE = 8

MODEL_PATH = (
    "models/mobilenet_v2_tempered_finetuned_best.keras"
)

SPLIT_DIR = "data/splits"

IMAGE_DIRS = [
    "data/raw/HAM10000_images_part_1",
    "data/raw/HAM10000_images_part_2"
]

MODEL_DIR = "models"
REPORT_DIR = "reports"

MODEL_PREFIX = "mobilenet_v2_tempered"

os.makedirs(REPORT_DIR, exist_ok=True)


# ==========================================
# 2. REPRODUCIBILITY
# ==========================================

tf.keras.backend.clear_session()
tf.keras.utils.set_random_seed(42)


# ==========================================
# 3. LOAD CLASS NAMES
# ==========================================

print("\nLoading class names...")

CLASS_NAMES_PATH = f"{MODEL_DIR}/class_names.json"

if not os.path.exists(CLASS_NAMES_PATH):
    raise FileNotFoundError(CLASS_NAMES_PATH)

with open(CLASS_NAMES_PATH, "r") as f:
    class_names = json.load(f)

num_classes = len(class_names)

if num_classes != 7:
    raise ValueError(
        f"Expected 7 classes, found {num_classes}"
    )

if len(set(class_names)) != num_classes:
    raise ValueError("Duplicate class names detected!")

print("Classes:", class_names)


# ==========================================
# 4. MAP IMAGE PATHS
# ==========================================

print("\nMapping HAM10000 images...")

image_paths = {}

for folder in IMAGE_DIRS:

    if not os.path.isdir(folder):
        raise FileNotFoundError(
            f"Image directory not found: {folder}"
        )

    for filename in os.listdir(folder):

        if filename.lower().endswith(".jpg"):

            image_id = os.path.splitext(filename)[0]

            image_paths[image_id] = os.path.join(
                folder, filename
            )

print("Total mapped images:", len(image_paths))


# ==========================================
# 5. LOAD DATASET SPLITS
# ==========================================

print("\nLoading dataset splits...")

train_df = pd.read_csv(
    f"{SPLIT_DIR}/train.csv"
)

val_df = pd.read_csv(
    f"{SPLIT_DIR}/validation.csv"
)

test_df = pd.read_csv(
    f"{SPLIT_DIR}/test.csv"
)

required_columns = [
    "image_id",
    "lesion_id",
    "dx"
]

for name, df in [
    ("Train", train_df),
    ("Validation", val_df),
    ("Test", test_df)
]:

    for column in required_columns:

        if column not in df.columns:
            raise ValueError(
                f"{name} dataset missing column: {column}"
            )

    if df["image_id"].duplicated().any():
        raise ValueError(
            f"Duplicate image IDs in {name} dataset!"
        )

print("Training images:", len(train_df))
print("Validation images:", len(val_df))
print("Testing images:", len(test_df))


# ==========================================
# 6. VERIFY DATA LEAKAGE
# ==========================================

print("\nChecking dataset leakage...")

train_lesions = set(train_df["lesion_id"])
val_lesions = set(val_df["lesion_id"])
test_lesions = set(test_df["lesion_id"])

assert not train_lesions.intersection(val_lesions), \
    "Train-validation lesion leakage!"

assert not train_lesions.intersection(test_lesions), \
    "Train-test lesion leakage!"

assert not val_lesions.intersection(test_lesions), \
    "Validation-test lesion leakage!"

train_images = set(train_df["image_id"])
val_images = set(val_df["image_id"])
test_images = set(test_df["image_id"])

assert not train_images.intersection(val_images)
assert not train_images.intersection(test_images)
assert not val_images.intersection(test_images)

print("Lesion-level leakage: ZERO")
print("Image-level leakage: ZERO")


# ==========================================
# 7. MAP TEST IMAGE PATHS
# ==========================================

test_df["image_path"] = test_df["image_id"].map(
    image_paths
)

if test_df["image_path"].isna().any():

    missing = test_df[
        test_df["image_path"].isna()
    ]["image_id"].tolist()

    raise FileNotFoundError(
        f"Missing test images: {len(missing)}"
    )

# Verify all mapped images exist
if not test_df["image_path"].map(os.path.isfile).all():
    raise FileNotFoundError(
        "One or more test image files do not exist."
    )


# ==========================================
# 8. ENCODE TEST LABELS
# ==========================================

label_to_index = {
    name: i for i, name in enumerate(class_names)
}

test_df["label"] = test_df["dx"].map(
    label_to_index
)

if test_df["label"].isna().any():
    raise ValueError(
        "Unknown diagnosis labels found!"
    )

test_df["label"] = test_df["label"].astype(int)

print("\nTest class distribution:")

print(
    test_df["dx"].value_counts().reindex(
        class_names, fill_value=0
    )
)


# ==========================================
# 9. IMAGE PREPROCESSING
# ==========================================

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


# ==========================================
# 10. CREATE TEST DATASET
# ==========================================

print("\nCreating test dataset...")

dataset = tf.data.Dataset.from_tensor_slices(
    (
        test_df["image_path"].values,
        test_df["label"].values.astype(np.int32)
    )
)

dataset = dataset.map(
    load_image,
    num_parallel_calls=2
)

dataset = dataset.batch(BATCH_SIZE)

dataset = dataset.prefetch(1)


# ==========================================
# 11. LOAD TRAINED MODEL
# ==========================================

print("\nLoading Tempered MobileNetV2...")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print("Model loaded successfully!")

# Verify output shape
if model.output_shape[-1] != num_classes:
    raise ValueError(
        "Model output classes do not match class_names.json!"
    )

print("Model output classes:", model.output_shape[-1])

# Compile model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


# ==========================================
# 12. MODEL EVALUATION
# ==========================================

print("\nEvaluating Tempered MobileNetV2...")

loss, keras_accuracy = model.evaluate(
    dataset,
    verbose=1
)


# ==========================================
# 13. GENERATE PREDICTIONS
# ==========================================

print("\nGenerating predictions...")

predictions = model.predict(
    dataset,
    verbose=1
)

y_pred = np.argmax(
    predictions,
    axis=1
)

y_true = test_df["label"].values

if len(y_pred) != len(y_true):
    raise ValueError(
        "Prediction count does not match test samples!"
    )


# ==========================================
# 14. PERFORMANCE METRICS
# ==========================================

test_accuracy = accuracy_score(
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

balanced_acc = balanced_accuracy_score(
    y_true,
    y_pred
)

print("\n====================================")
print("TEMPERED MOBILENETV2 TEST RESULTS")
print("====================================")

print(f"Test Accuracy: {test_accuracy * 100:.2f}%")
print(f"Test Loss: {loss:.4f}")
print(f"Macro F1: {macro_f1:.4f}")
print(f"Weighted F1: {weighted_f1:.4f}")
print(f"Balanced Accuracy: {balanced_acc:.4f}")


# ==========================================
# 15. CLASSIFICATION REPORT
# ==========================================

print("\nCLASSIFICATION REPORT")

report_text = classification_report(
    y_true,
    y_pred,
    labels=np.arange(num_classes),
    target_names=class_names,
    zero_division=0
)

print(report_text)

report_dict = classification_report(
    y_true,
    y_pred,
    labels=np.arange(num_classes),
    target_names=class_names,
    output_dict=True,
    zero_division=0
)

pd.DataFrame(report_dict).transpose().to_csv(
    f"{REPORT_DIR}/{MODEL_PREFIX}_classification_report.csv"
)


# ==========================================
# 16. CONFUSION MATRIX
# ==========================================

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
    f"{REPORT_DIR}/{MODEL_PREFIX}_confusion_matrix.csv"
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
    "HAM10000 - Tempered MobileNetV2 Confusion Matrix"
)

plt.xlabel("Predicted Label")
plt.ylabel("True Label")

plt.tight_layout()

plt.savefig(
    f"{REPORT_DIR}/{MODEL_PREFIX}_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 17. NORMALIZED CONFUSION MATRIX
# ==========================================

cm_normalized = confusion_matrix(
    y_true,
    y_pred,
    labels=np.arange(num_classes),
    normalize="true"
)

pd.DataFrame(
    cm_normalized,
    index=class_names,
    columns=class_names
).to_csv(
    f"{REPORT_DIR}/{MODEL_PREFIX}_normalized_confusion_matrix.csv"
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
    "Tempered MobileNetV2 - Normalized Confusion Matrix"
)

plt.xlabel("Predicted Label")
plt.ylabel("True Label")

plt.tight_layout()

plt.savefig(
    f"{REPORT_DIR}/{MODEL_PREFIX}_normalized_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 18. CLASS-WISE METRICS
# ==========================================

print("\nCLASS-WISE METRICS")

class_metrics = []

for i, name in enumerate(class_names):

    tp = cm[i, i]

    fn = cm[i, :].sum() - tp

    fp = cm[:, i].sum() - tp

    tn = cm.sum() - tp - fn - fp

    sensitivity = (
        tp / (tp + fn)
        if (tp + fn) > 0 else 0
    )

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0 else 0
    )

    precision = (
        tp / (tp + fp)
        if (tp + fp) > 0 else 0
    )

    f1 = (
        2 * precision * sensitivity /
        (precision + sensitivity)
        if (precision + sensitivity) > 0 else 0
    )

    class_metrics.append({

        "class": name,

        "true_positives": int(tp),

        "false_positives": int(fp),

        "false_negatives": int(fn),

        "true_negatives": int(tn),

        "sensitivity": float(sensitivity),

        "specificity": float(specificity),

        "precision": float(precision),

        "f1_score": float(f1)

    })

    print(f"\n{name}")

    print(f"True Positives: {tp}")
    print(f"False Positives: {fp}")
    print(f"False Negatives: {fn}")
    print(f"True Negatives: {tn}")

    print(f"Sensitivity: {sensitivity:.4f}")
    print(f"Specificity: {specificity:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"F1-score: {f1:.4f}")


pd.DataFrame(class_metrics).to_csv(
    f"{REPORT_DIR}/{MODEL_PREFIX}_class_metrics.csv",
    index=False
)


# ==========================================
# 19. SAVE TEST PREDICTIONS
# ==========================================

print("\nSaving predictions...")

test_df["predicted_label"] = [
    class_names[i] for i in y_pred
]

test_df["confidence"] = np.max(
    predictions,
    axis=1
)

test_df["correct_prediction"] = (
    test_df["label"].values == y_pred
)

test_df.to_csv(
    f"{REPORT_DIR}/{MODEL_PREFIX}_test_predictions.csv",
    index=False
)


# ==========================================
# 20. ERROR ANALYSIS
# ==========================================

incorrect_df = test_df[
    ~test_df["correct_prediction"]
].copy()

incorrect_df.to_csv(
    f"{REPORT_DIR}/{MODEL_PREFIX}_error_analysis.csv",
    index=False
)

print(
    "\nIncorrect predictions:",
    len(incorrect_df)
)


# ==========================================
# 21. SAVE FINAL METRICS
# ==========================================

metrics = {

    "model": MODEL_PATH,

    "architecture": "MobileNetV2",

    "experiment": "Tempered Class Weights",

    "test_accuracy": float(test_accuracy),

    "keras_test_accuracy": float(keras_accuracy),

    "test_loss": float(loss),

    "macro_f1": float(macro_f1),

    "weighted_f1": float(weighted_f1),

    "balanced_accuracy": float(balanced_acc),

    "test_samples": int(len(test_df)),

    "incorrect_predictions": int(len(incorrect_df)),

    "classes": class_names,

    "class_metrics": class_metrics

}

with open(
    f"{REPORT_DIR}/{MODEL_PREFIX}_metrics.json",
    "w"
) as f:

    json.dump(
        metrics,
        f,
        indent=4
    )


# ==========================================
# 22. FINAL SUMMARY
# ==========================================

print("\n====================================")
print("EVALUATION COMPLETED!")
print("====================================")

print(f"Model: {MODEL_PATH}")

print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

print(f"Macro F1: {macro_f1:.4f}")

print(f"Weighted F1: {weighted_f1:.4f}")

print(f"Balanced Accuracy: {balanced_acc:.4f}")

print("\nIncorrect predictions:", len(incorrect_df))

print("\nGenerated files:")

files = [

    f"{MODEL_PREFIX}_classification_report.csv",

    f"{MODEL_PREFIX}_confusion_matrix.csv",

    f"{MODEL_PREFIX}_confusion_matrix.png",

    f"{MODEL_PREFIX}_normalized_confusion_matrix.csv",

    f"{MODEL_PREFIX}_normalized_confusion_matrix.png",

    f"{MODEL_PREFIX}_class_metrics.csv",

    f"{MODEL_PREFIX}_test_predictions.csv",

    f"{MODEL_PREFIX}_error_analysis.csv",

    f"{MODEL_PREFIX}_metrics.json"

]

for i, filename in enumerate(files, 1):

    print(f"{i}. {filename}")

print("\nAll evaluation tasks completed successfully!")

print("Reports saved in:", REPORT_DIR)
