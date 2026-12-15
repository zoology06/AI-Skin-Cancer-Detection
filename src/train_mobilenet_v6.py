
import os
import json
import gc
import random
import math

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import f1_score
from tensorflow.keras import layers, models


# =====================================================
# 1. CONFIGURATION
# =====================================================

IMAGE_SIZE = (160, 160)
BATCH_SIZE = 8

EPOCHS_HEAD = 12
EPOCHS_FINE = 8

HEAD_LR = 0.0003
FINE_LR = 0.000005

RANDOM_STATE = 42

UNFREEZE_LAST = 30

SPLIT_DIR = "data/splits"

IMAGE_DIRS = [
    "data/raw/HAM10000_images_part_1",
    "data/raw/HAM10000_images_part_2"
]

MODEL_DIR = "models"
REPORT_DIR = "reports"

PREFIX = "mobilenet_v6_sqrt_balanced"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)


# =====================================================
# 2. REPRODUCIBILITY
# =====================================================

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

tf.keras.utils.set_random_seed(RANDOM_STATE)

tf.keras.backend.clear_session()
gc.collect()

try:
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
except RuntimeError:
    pass


# =====================================================
# 3. LOAD AND VERIFY DATA
# =====================================================

print("\nLoading dataset splits...")

train_df = pd.read_csv(
    f"{SPLIT_DIR}/train.csv"
)

val_df = pd.read_csv(
    f"{SPLIT_DIR}/validation.csv"
)

required = ["image_id", "lesion_id", "dx"]

for df in [train_df, val_df]:
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing column: {col}")

if train_df["image_id"].duplicated().any():
    raise ValueError("Duplicate training image IDs!")

if val_df["image_id"].duplicated().any():
    raise ValueError("Duplicate validation image IDs!")


# =====================================================
# 4. CHECK LESION LEAKAGE
# =====================================================

train_lesions = set(train_df["lesion_id"].dropna())
val_lesions = set(val_df["lesion_id"].dropna())

if train_lesions.intersection(val_lesions):
    raise ValueError("Train-validation lesion leakage!")

print("Train-validation leakage: ZERO")


# =====================================================
# 5. MAP IMAGE PATHS
# =====================================================

print("\nMapping image paths...")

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

train_df["image_path"] = train_df["image_id"].map(image_paths)
val_df["image_path"] = val_df["image_id"].map(image_paths)

if train_df["image_path"].isna().any():
    raise FileNotFoundError("Missing training images!")

if val_df["image_path"].isna().any():
    raise FileNotFoundError("Missing validation images!")


# =====================================================
# 6. LABEL ENCODING
# =====================================================

class_names = sorted(train_df["dx"].unique().tolist())

num_classes = len(class_names)

if num_classes != 7:
    raise ValueError(f"Expected 7 classes, got {num_classes}")

if not set(val_df["dx"]).issubset(set(class_names)):
    raise ValueError("Unknown validation class!")

label_to_index = {
    name: i for i, name in enumerate(class_names)
}

train_df["label"] = train_df["dx"].map(label_to_index)
val_df["label"] = val_df["dx"].map(label_to_index)

train_df["label"] = train_df["label"].astype(int)
val_df["label"] = val_df["label"].astype(int)

with open(f"{MODEL_DIR}/class_names.json", "w") as f:
    json.dump(class_names, f, indent=4)

print("\nClasses:", class_names)


# =====================================================
# 7. CLASS DISTRIBUTION
# =====================================================

counts = np.array([
    (train_df["label"] == i).sum()
    for i in range(num_classes)
], dtype=np.float64)

if np.any(counts == 0):
    raise ValueError("A class has zero training images!")

print("\nOriginal class distribution:")

for i, name in enumerate(class_names):
    print(f"{name}: {int(counts[i])}")


# =====================================================
# 8. SQUARE-ROOT INVERSE SAMPLING
# =====================================================

print("\nCalculating sampling probabilities...")

sampling_weights = 1.0 / np.sqrt(counts)

sampling_weights = (
    sampling_weights / sampling_weights.sum()
)

print("\nClass sampling probabilities:")

for i, name in enumerate(class_names):
    print(
        f"{name}: {sampling_weights[i]:.4f}"
    )


# =====================================================
# 9. IMAGE PREPROCESSING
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


# =====================================================
# 10. CREATE CLASS DATASETS
# =====================================================

print("\nCreating class-wise datasets...")

class_datasets = []

for i in range(num_classes):

    class_df = train_df[
        train_df["label"] == i
    ]

    paths = class_df["image_path"].values

    labels = class_df["label"].values.astype(np.int32)

    ds = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    ds = ds.shuffle(
        buffer_size=len(paths),
        seed=RANDOM_STATE + i,
        reshuffle_each_iteration=True
    )

    ds = ds.repeat()

    ds = ds.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    class_datasets.append(ds)


# Sample classes according to calculated probabilities.
# This dataset is infinite, so steps_per_epoch is required.

train_ds = tf.data.Dataset.sample_from_datasets(
    class_datasets,
    weights=sampling_weights.tolist(),
    seed=RANDOM_STATE
)

train_ds = train_ds.batch(BATCH_SIZE)

train_ds = train_ds.prefetch(tf.data.AUTOTUNE)


# =====================================================
# 11. VALIDATION DATASET
# =====================================================

def create_validation_dataset(df):

    ds = tf.data.Dataset.from_tensor_slices(
        (
            df["image_path"].values,
            df["label"].values.astype(np.int32)
        )
    )

    ds = ds.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    ds = ds.batch(BATCH_SIZE)

    ds = ds.prefetch(tf.data.AUTOTUNE)

    return ds


val_ds = create_validation_dataset(val_df)

val_labels = val_df["label"].values

steps_per_epoch = math.ceil(
    len(train_df) / BATCH_SIZE
)

print("\nSteps per epoch:", steps_per_epoch)


# =====================================================
# 12. VALIDATION MACRO F1 CALLBACK
# =====================================================

class ValidationMacroF1(tf.keras.callbacks.Callback):

    def __init__(self, dataset, true_labels):

        super().__init__()

        self.dataset = dataset
        self.true_labels = true_labels

    def on_epoch_end(self, epoch, logs=None):

        logs = logs if logs is not None else {}

        predictions = self.model.predict(
            self.dataset,
            verbose=0
        )

        predicted_labels = np.argmax(
            predictions,
            axis=1
        )

        score = f1_score(
            self.true_labels,
            predicted_labels,
            labels=np.arange(num_classes),
            average="macro",
            zero_division=0
        )

        logs["val_macro_f1"] = float(score)

        print(
            f"\nValidation Macro F1: {score:.4f}"
        )


# =====================================================
# 13. DATA AUGMENTATION
# =====================================================

augmentation = models.Sequential(
    [
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.04),
        layers.RandomZoom(0.08)
    ],
    name="data_augmentation"
)


# =====================================================
# 14. BUILD MOBILENETV2
# =====================================================

print("\nLoading pretrained MobileNetV2...")

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(
        IMAGE_SIZE[0],
        IMAGE_SIZE[1],
        3
    ),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

inputs = layers.Input(
    shape=(
        IMAGE_SIZE[0],
        IMAGE_SIZE[1],
        3
    )
)

x = augmentation(inputs)

x = base_model(
    x,
    training=False
)

x = layers.GlobalAveragePooling2D()(x)

x = layers.Dropout(0.35)(x)

x = layers.Dense(
    128,
    activation="relu"
)(x)

x = layers.Dropout(0.25)(x)

outputs = layers.Dense(
    num_classes,
    activation="softmax"
)(x)

model = models.Model(
    inputs,
    outputs,
    name="MobileNetV2_Experiment6"
)


# =====================================================
# 15. CALLBACK FACTORY
# =====================================================

def get_callbacks(checkpoint_path):

    return [

        ValidationMacroF1(
            val_ds,
            val_labels
        ),

        tf.keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_path,
            monitor="val_macro_f1",
            mode="max",
            save_best_only=True,
            verbose=1
        ),

        tf.keras.callbacks.EarlyStopping(
            monitor="val_macro_f1",
            mode="max",
            patience=4,
            restore_best_weights=True,
            verbose=1
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_macro_f1",
            mode="max",
            factor=0.5,
            patience=2,
            min_lr=1e-7,
            verbose=1
        )

    ]


# =====================================================
# 16. PHASE 1: CLASSIFICATION HEAD
# =====================================================

print("\n========================================")
print("EXPERIMENT 6 - PHASE 1")
print("CLASSIFICATION HEAD")
print("========================================")

model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=HEAD_LR
    ),

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]

)

model.summary()

head_path = (
    f"{MODEL_DIR}/{PREFIX}_head_best.keras"
)

history1 = model.fit(

    train_ds,

    validation_data=val_ds,

    epochs=EPOCHS_HEAD,

    steps_per_epoch=steps_per_epoch,

    callbacks=get_callbacks(head_path),

    verbose=1

)


# =====================================================
# 17. PHASE 2: FINE-TUNING
# =====================================================

print("\n========================================")
print("EXPERIMENT 6 - PHASE 2")
print("FINE-TUNING")
print("========================================")

base_model.trainable = True

for layer in base_model.layers[:-UNFREEZE_LAST]:
    layer.trainable = False

# Keep BatchNormalization frozen.

for layer in base_model.layers:

    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False

model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=FINE_LR
    ),

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]

)

fine_path = (
    f"{MODEL_DIR}/{PREFIX}_finetuned_best.keras"
)

history2 = model.fit(

    train_ds,

    validation_data=val_ds,

    epochs=EPOCHS_FINE,

    steps_per_epoch=steps_per_epoch,

    callbacks=get_callbacks(fine_path),

    verbose=1

)


# =====================================================
# 18. SELECT BEST PHASE BY VALIDATION MACRO F1
# =====================================================

print("\nSelecting best phase...")

head_best_f1 = max(
    history1.history["val_macro_f1"]
)

fine_best_f1 = max(
    history2.history["val_macro_f1"]
)

if fine_best_f1 > head_best_f1:

    selected_path = fine_path
    selected_phase = "Fine-tuning"

else:

    selected_path = head_path
    selected_phase = "Classification Head"

best_validation_f1 = max(
    head_best_f1,
    fine_best_f1
)

print("Head best Macro F1:", head_best_f1)

print("Fine best Macro F1:", fine_best_f1)

print("Selected phase:", selected_phase)


# =====================================================
# 19. SAVE FINAL MODEL
# =====================================================

best_model = tf.keras.models.load_model(
    selected_path,
    compile=False
)

final_path = (
    f"{MODEL_DIR}/{PREFIX}_final.keras"
)

best_model.save(final_path)

print("\nFinal model saved:", final_path)


# =====================================================
# 20. SAVE TRAINING HISTORY
# =====================================================

def clean_history(history):

    return {
        key: [float(v) for v in values]
        for key, values in history.items()
    }


history_data = {

    "phase1": clean_history(history1.history),

    "phase2": clean_history(history2.history)

}

with open(
    f"{REPORT_DIR}/{PREFIX}_history.json",
    "w"
) as f:

    json.dump(history_data, f, indent=4)


# =====================================================
# 21. SAVE EXPERIMENT CONFIGURATION
# =====================================================

config = {

    "experiment": "Experiment 6 - Square Root Balanced Sampling",

    "architecture": "MobileNetV2",

    "sampling": "Inverse square root class frequency",

    "loss": "Sparse Categorical Crossentropy",

    "image_size": list(IMAGE_SIZE),

    "batch_size": BATCH_SIZE,

    "head_epochs": EPOCHS_HEAD,

    "fine_epochs": EPOCHS_FINE,

    "head_learning_rate": HEAD_LR,

    "fine_learning_rate": FINE_LR,

    "unfreeze_last_layers": UNFREEZE_LAST,

    "training_images": len(train_df),

    "validation_images": len(val_df),

    "steps_per_epoch": steps_per_epoch,

    "class_names": class_names,

    "class_distribution": {
        class_names[i]: int(counts[i])
        for i in range(num_classes)
    },

    "sampling_probabilities": {
        class_names[i]: float(sampling_weights[i])
        for i in range(num_classes)
    },

    "head_best_validation_macro_f1": float(head_best_f1),

    "fine_best_validation_macro_f1": float(fine_best_f1),

    "selected_phase": selected_phase,

    "best_validation_macro_f1": float(best_validation_f1),

    "final_model_path": final_path

}

with open(
    f"{REPORT_DIR}/{PREFIX}_config.json",
    "w"
) as f:

    json.dump(config, f, indent=4)


# =====================================================
# 22. FINAL SUMMARY
# =====================================================

print("\n========================================")
print("EXPERIMENT 6 TRAINING COMPLETED!")
print("========================================")

print("Architecture: MobileNetV2")

print("Sampling: Square-root inverse frequency")

print("Loss: Sparse Categorical Crossentropy")

print("Selected phase:", selected_phase)

print(
    "Best Validation Macro F1:",
    f"{best_validation_f1:.4f}"
)

print("\nSaved models:")

print(head_path)
print(fine_path)
print(final_path)

print("\nSaved reports:")

print(f"{REPORT_DIR}/{PREFIX}_history.json")
print(f"{REPORT_DIR}/{PREFIX}_config.json")

print("\nNext step: Evaluate the selected model on test data.")
