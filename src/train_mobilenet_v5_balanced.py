
import os
import json
import gc
import random
import math

import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras import layers, models
from sklearn.preprocessing import LabelEncoder


# =====================================================
# 1. CONFIGURATION
# =====================================================

IMAGE_SIZE = (160, 160)
BATCH_SIZE = 8

EPOCHS_HEAD = 12
EPOCHS_FINE = 8

HEAD_LR = 0.0005
FINE_LR = 0.00001

RANDOM_STATE = 42

SPLIT_DIR = "data/splits"

IMAGE_DIRS = [
    "data/raw/HAM10000_images_part_1",
    "data/raw/HAM10000_images_part_2"
]

MODEL_DIR = "models"
REPORT_DIR = "reports"

MODEL_PREFIX = "mobilenet_v5_balanced"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

print("\n======================================")
print("EXPERIMENT 5: BALANCED SAMPLING")
print("======================================")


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
# 3. MAP IMAGE PATHS
# =====================================================

print("\nMapping images...")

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
# 4. LOAD SPLITS
# =====================================================

train_df = pd.read_csv(
    f"{SPLIT_DIR}/train.csv"
)

val_df = pd.read_csv(
    f"{SPLIT_DIR}/validation.csv"
)

required = ["image_id", "lesion_id", "dx"]

for df in [train_df, val_df]:

    for column in required:

        if column not in df.columns:
            raise ValueError(
                f"Missing column: {column}"
            )

    if df["image_id"].duplicated().any():
        raise ValueError("Duplicate image IDs!")

train_df["image_path"] = train_df["image_id"].map(
    image_paths
)

val_df["image_path"] = val_df["image_id"].map(
    image_paths
)

if train_df["image_path"].isna().any():
    raise FileNotFoundError("Missing training images!")

if val_df["image_path"].isna().any():
    raise FileNotFoundError("Missing validation images!")

print("Training images:", len(train_df))
print("Validation images:", len(val_df))


# =====================================================
# 5. LESION LEAKAGE CHECK
# =====================================================

train_ids = set(train_df["lesion_id"].dropna())
val_ids = set(val_df["lesion_id"].dropna())

if train_ids.intersection(val_ids):
    raise ValueError("Lesion leakage detected!")

print("Train-validation leakage: ZERO")


# =====================================================
# 6. LABEL ENCODING
# =====================================================

encoder = LabelEncoder()

encoder.fit(train_df["dx"])

class_names = encoder.classes_.tolist()

num_classes = len(class_names)

if num_classes != 7:
    raise ValueError("Expected 7 classes!")

train_df["label"] = encoder.transform(
    train_df["dx"]
)

val_df["label"] = encoder.transform(
    val_df["dx"]
)

train_df = train_df.reset_index(drop=True)
val_df = val_df.reset_index(drop=True)

print("\nClass names:", class_names)

# Separate class names file to preserve previous experiments.
CLASS_NAMES_PATH = (
    f"{MODEL_DIR}/{MODEL_PREFIX}_class_names.json"
)

with open(CLASS_NAMES_PATH, "w") as f:
    json.dump(class_names, f, indent=4)


# =====================================================
# 7. CLASS DISTRIBUTION
# =====================================================

train_counts = (
    train_df["label"]
    .value_counts()
    .reindex(range(num_classes), fill_value=0)
)

print("\nOriginal training distribution:")

for i, name in enumerate(class_names):
    print(name, ":", int(train_counts.iloc[i]))

if (train_counts == 0).any():
    raise ValueError("Empty training class detected!")

print("\nBalanced sampling probability:")
print("Each class:", round(1 / num_classes, 4))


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

    image = (
        tf.keras.applications
        .mobilenet_v2
        .preprocess_input(image)
    )

    return image, label


# =====================================================
# 9. CREATE BALANCED TRAINING DATASET
# =====================================================

print("\nCreating balanced training datasets...")

class_datasets = []

for class_index in range(num_classes):

    class_df = train_df[
        train_df["label"] == class_index
    ]

    paths = class_df["image_path"].values

    labels = class_df["label"].values.astype(
        np.int32
    )

    ds = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    ds = ds.shuffle(
        buffer_size=len(paths),
        seed=RANDOM_STATE + class_index,
        reshuffle_each_iteration=True
    )

    ds = ds.repeat()

    ds = ds.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    ds = ds.batch(
        BATCH_SIZE,
        drop_remainder=True
    )

    class_datasets.append(ds)


# Equal probability for all seven classes.
train_ds = tf.data.Dataset.sample_from_datasets(
    class_datasets,
    weights=[1.0 / num_classes] * num_classes,
    seed=RANDOM_STATE
)

train_ds = train_ds.prefetch(
    tf.data.AUTOTUNE
)

STEPS_PER_EPOCH = math.ceil(
    len(train_df) / BATCH_SIZE
)


# =====================================================
# 10. VALIDATION DATASET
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

    return ds.prefetch(tf.data.AUTOTUNE)


val_ds = create_validation_dataset(val_df)

print("Training steps:", STEPS_PER_EPOCH)
print("Balanced sampling enabled!")


# =====================================================
# 11. DATA AUGMENTATION
# =====================================================

augmentation = models.Sequential(
    [
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.05),
        layers.RandomZoom(0.08)
    ],
    name="data_augmentation"
)


# =====================================================
# 12. LOAD MOBILENETV2
# =====================================================

print("\nLoading pretrained MobileNetV2...")

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(160, 160, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False


# =====================================================
# 13. BUILD MODEL
# =====================================================

inputs = layers.Input(
    shape=(160, 160, 3)
)

x = augmentation(inputs)

x = base_model(
    x,
    training=False
)

x = layers.GlobalAveragePooling2D()(x)

x = layers.Dropout(0.4)(x)

x = layers.Dense(
    128,
    activation="relu"
)(x)

x = layers.Dropout(0.3)(x)

outputs = layers.Dense(
    num_classes,
    activation="softmax"
)(x)

model = models.Model(
    inputs,
    outputs,
    name="HAM10000_MobileNetV2_V5"
)


# =====================================================
# 14. CALLBACKS
# =====================================================

head_path = (
    f"{MODEL_DIR}/{MODEL_PREFIX}_head_best.keras"
)

fine_path = (
    f"{MODEL_DIR}/{MODEL_PREFIX}_finetuned_best.keras"
)

final_path = (
    f"{MODEL_DIR}/{MODEL_PREFIX}_final.keras"
)


def get_callbacks(checkpoint_path, csv_path):

    return [

        tf.keras.callbacks.ModelCheckpoint(
            checkpoint_path,
            monitor="val_loss",
            save_best_only=True,
            verbose=1
        ),

        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
            verbose=1
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=0.000001,
            verbose=1
        ),

        tf.keras.callbacks.CSVLogger(
            csv_path
        )
    ]


# =====================================================
# 15. PHASE 1: CLASSIFICATION HEAD
# =====================================================

print("\n======================================")
print("PHASE 1: HEAD TRAINING")
print("======================================")

model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=HEAD_LR
    ),

    loss=tf.keras.losses.SparseCategoricalCrossentropy(),

    metrics=[
        "accuracy"
    ]
)

model.summary()

history1 = model.fit(

    train_ds,

    validation_data=val_ds,

    steps_per_epoch=STEPS_PER_EPOCH,

    epochs=EPOCHS_HEAD,

    callbacks=get_callbacks(
        head_path,
        f"{REPORT_DIR}/{MODEL_PREFIX}_head.csv"
    ),

    verbose=1
)


# =====================================================
# 16. PHASE 2: FINE-TUNING
# =====================================================

print("\n======================================")
print("PHASE 2: FINE-TUNING")
print("======================================")

base_model.trainable = True

for layer in base_model.layers[:-30]:
    layer.trainable = False

# Freeze BatchNormalization layers.
for layer in base_model.layers:

    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False


model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=FINE_LR
    ),

    loss=tf.keras.losses.SparseCategoricalCrossentropy(),

    metrics=[
        "accuracy"
    ]
)

history2 = model.fit(

    train_ds,

    validation_data=val_ds,

    steps_per_epoch=STEPS_PER_EPOCH,

    epochs=EPOCHS_FINE,

    callbacks=get_callbacks(
        fine_path,
        f"{REPORT_DIR}/{MODEL_PREFIX}_finetuning.csv"
    ),

    verbose=1
)


# =====================================================
# 17. SELECT BEST MODEL
# =====================================================

print("\nSelecting best model...")

head_best_loss = min(
    history1.history["val_loss"]
)

fine_best_loss = min(
    history2.history["val_loss"]
)

if fine_best_loss < head_best_loss:

    selected_path = fine_path
    selected_phase = "Fine-tuning"

else:

    selected_path = head_path
    selected_phase = "Classification Head"

print("Head best loss:", head_best_loss)
print("Fine best loss:", fine_best_loss)
print("Selected phase:", selected_phase)


# =====================================================
# 18. SAVE FINAL MODEL
# =====================================================

best_model = tf.keras.models.load_model(
    selected_path,
    compile=False
)

best_model.save(final_path)

print("\nFinal model saved:", final_path)


# =====================================================
# 19. SAVE TRAINING HISTORY
# =====================================================

def convert_history(history):

    return {
        key: [float(x) for x in values]
        for key, values in history.items()
    }


history_data = {

    "phase1": convert_history(history1.history),

    "phase2": convert_history(history2.history)

}

with open(
    f"{REPORT_DIR}/{MODEL_PREFIX}_history.json",
    "w"
) as f:

    json.dump(history_data, f, indent=4)


# =====================================================
# 20. SAVE EXPERIMENT CONFIGURATION
# =====================================================

config = {

    "experiment": "Experiment 5 - Balanced Sampling",

    "architecture": "MobileNetV2",

    "loss": "Sparse Categorical Crossentropy",

    "sampling": "Equal probability per class",

    "image_size": list(IMAGE_SIZE),

    "batch_size": BATCH_SIZE,

    "head_epochs": EPOCHS_HEAD,

    "fine_epochs": EPOCHS_FINE,

    "head_learning_rate": HEAD_LR,

    "fine_learning_rate": FINE_LR,

    "training_images": len(train_df),

    "validation_images": len(val_df),

    "steps_per_epoch": STEPS_PER_EPOCH,

    "class_names": class_names,

    "original_class_distribution": {
        class_names[i]: int(train_counts.iloc[i])
        for i in range(num_classes)
    },

    "best_phase": selected_phase,

    "head_best_validation_loss": float(head_best_loss),

    "fine_best_validation_loss": float(fine_best_loss),

    "final_model_path": final_path

}

with open(
    f"{REPORT_DIR}/{MODEL_PREFIX}_config.json",
    "w"
) as f:

    json.dump(config, f, indent=4)


# =====================================================
# 21. FINAL SUMMARY
# =====================================================

print("\n======================================")
print("EXPERIMENT 5 TRAINING COMPLETED!")
print("======================================")

print("Architecture: MobileNetV2")
print("Strategy: Balanced Sampling")
print("Loss: Sparse Categorical Crossentropy")

print("Best phase:", selected_phase)

print("\nSaved models:")

print(head_path)
print(fine_path)
print(final_path)

print("\nSaved reports:")

print(f"{REPORT_DIR}/{MODEL_PREFIX}_history.json")
print(f"{REPORT_DIR}/{MODEL_PREFIX}_head.csv")
print(f"{REPORT_DIR}/{MODEL_PREFIX}_finetuning.csv")
print(f"{REPORT_DIR}/{MODEL_PREFIX}_config.json")

print("\nNext step: Evaluate the final model.")
