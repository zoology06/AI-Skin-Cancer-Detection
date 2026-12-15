
import os
import json
import gc
import random
import math

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.preprocessing import LabelEncoder
from tensorflow.keras import layers, models


# =====================================================
# 1. CONFIGURATION
# =====================================================

IMAGE_SIZE = (160, 160)
BATCH_SIZE = 8

EPOCHS_HEAD = 12
EPOCHS_FINE = 8

HEAD_LEARNING_RATE = 0.001
FINE_LEARNING_RATE = 0.00001

FOCAL_GAMMA = 2.0

RANDOM_STATE = 42

SPLIT_DIR = "data/splits"

IMAGE_DIRS = [
    "data/raw/HAM10000_images_part_1",
    "data/raw/HAM10000_images_part_2"
]

MODEL_DIR = "models"
REPORT_DIR = "reports"

MODEL_PREFIX = "mobilenet_v3_focal"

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
    print("TensorFlow threading already initialized.")

# Enable GPU memory growth when a compatible GPU exists
for gpu in tf.config.list_physical_devices("GPU"):
    try:
        tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError:
        pass


# =====================================================
# 3. MAP IMAGE PATHS
# =====================================================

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


# =====================================================
# 4. LOAD DATASET SPLITS
# =====================================================

print("\nLoading dataset splits...")

train_df = pd.read_csv(
    f"{SPLIT_DIR}/train.csv"
)

val_df = pd.read_csv(
    f"{SPLIT_DIR}/validation.csv"
)

required_columns = [
    "image_id",
    "lesion_id",
    "dx"
]

for data in [train_df, val_df]:

    for column in required_columns:

        if column not in data.columns:
            raise ValueError(
                f"Missing required column: {column}"
            )

    if data["image_id"].duplicated().any():
        raise ValueError("Duplicate image IDs detected!")

# Map image paths

train_df["image_path"] = train_df["image_id"].map(
    image_paths
)

val_df["image_path"] = val_df["image_id"].map(
    image_paths
)

if train_df["image_path"].isna().any():
    raise FileNotFoundError(
        "Missing training images. Check image directories."
    )

if val_df["image_path"].isna().any():
    raise FileNotFoundError(
        "Missing validation images. Check image directories."
    )

print("Training images:", len(train_df))
print("Validation images:", len(val_df))


# =====================================================
# 5. VERIFY DATA LEAKAGE
# =====================================================

train_lesions = set(train_df["lesion_id"])
val_lesions = set(val_df["lesion_id"])

if train_lesions.intersection(val_lesions):
    raise ValueError(
        "Lesion leakage detected between training and validation!"
    )

train_images = set(train_df["image_id"])
val_images = set(val_df["image_id"])

if train_images.intersection(val_images):
    raise ValueError(
        "Image leakage detected!"
    )

print("\nLesion leakage: ZERO")
print("Image leakage: ZERO")


# =====================================================
# 6. LABEL ENCODING
# =====================================================

encoder = LabelEncoder()

encoder.fit(train_df["dx"])

class_names = encoder.classes_.tolist()

num_classes = len(class_names)

if num_classes != 7:
    raise ValueError(
        f"Expected 7 classes, found {num_classes}"
    )

if not set(val_df["dx"]).issubset(set(class_names)):
    raise ValueError(
        "Unknown validation class detected!"
    )

train_df["label"] = encoder.transform(
    train_df["dx"]
)

val_df["label"] = encoder.transform(
    val_df["dx"]
)

with open(
    f"{MODEL_DIR}/class_names.json", "w"
) as f:

    json.dump(class_names, f, indent=4)

print("\nClasses:", class_names)


# =====================================================
# 7. CLASS DISTRIBUTION
# =====================================================

print("\nTRAINING CLASS DISTRIBUTION")

train_counts = (
    train_df["label"]
    .value_counts()
    .reindex(range(num_classes), fill_value=0)
)

for i, name in enumerate(class_names):

    print(f"{name}: {train_counts[i]}")

if (train_counts == 0).any():
    raise ValueError(
        "A training class has zero samples!"
    )

print("\nVALIDATION CLASS DISTRIBUTION")

print(
    val_df["dx"].value_counts().reindex(
        class_names, fill_value=0
    )
)


# =====================================================
# 8. SPARSE CATEGORICAL FOCAL LOSS
# =====================================================

@tf.keras.utils.register_keras_serializable(
    package="HAM10000"
)
class SparseCategoricalFocalLoss(tf.keras.losses.Loss):

    def __init__(
        self,
        gamma=2.0,
        name="sparse_categorical_focal_loss",
        **kwargs
    ):

        super().__init__(name=name, **kwargs)

        self.gamma = gamma

    def call(self, y_true, y_pred):

        y_true = tf.cast(
            tf.reshape(y_true, [-1]),
            tf.int32
        )

        y_true = tf.one_hot(
            y_true,
            depth=tf.shape(y_pred)[-1]
        )

        y_pred = tf.clip_by_value(
            y_pred,
            tf.keras.backend.epsilon(),
            1.0 - tf.keras.backend.epsilon()
        )

        cross_entropy = -(
            y_true * tf.math.log(y_pred)
        )

        focal_factor = tf.pow(
            1.0 - y_pred,
            self.gamma
        )

        focal_loss = (
            cross_entropy * focal_factor
        )

        return tf.reduce_sum(
            focal_loss,
            axis=-1
        )

    def get_config(self):

        config = super().get_config()

        config.update({
            "gamma": self.gamma
        })

        return config


focal_loss = SparseCategoricalFocalLoss(
    gamma=FOCAL_GAMMA
)

print("\nFocal Loss initialized.")
print("Gamma:", FOCAL_GAMMA)
print("Alpha: Uniform (no additional class weighting)")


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
        tf.keras.applications.mobilenet_v2
        .preprocess_input(image)
    )

    return image, label


# =====================================================
# 10. NORMAL VALIDATION DATASET
# =====================================================

AUTOTUNE = tf.data.AUTOTUNE


def create_validation_dataset(df):

    paths = df["image_path"].values

    labels = df["label"].values.astype(
        np.int32
    )

    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    dataset = dataset.map(
        load_image,
        num_parallel_calls=AUTOTUNE
    )

    dataset = dataset.batch(
        BATCH_SIZE
    )

    dataset = dataset.prefetch(
        AUTOTUNE
    )

    return dataset


# =====================================================
# 11. BALANCED SAMPLING DATASET
# =====================================================

def create_balanced_dataset(df):

    print("\nCreating balanced training datasets...")

    class_datasets = []

    class_sampling_weights = []

    for class_id, class_name in enumerate(class_names):

        class_df = df[
            df["label"] == class_id
        ]

        paths = class_df["image_path"].values

        labels = class_df["label"].values.astype(
            np.int32
        )

        if len(paths) == 0:
            raise ValueError(
                f"No images found for class {class_name}"
            )

        class_ds = tf.data.Dataset.from_tensor_slices(
            (paths, labels)
        )

        class_ds = class_ds.shuffle(
            buffer_size=len(paths),
            seed=RANDOM_STATE + class_id,
            reshuffle_each_iteration=True
        )

        # Repeat to allow minority-class oversampling
        class_ds = class_ds.repeat()

        class_ds = class_ds.map(
            load_image,
            num_parallel_calls=AUTOTUNE
        )

        class_datasets.append(class_ds)

        class_sampling_weights.append(
            1.0 / num_classes
        )

        print(
            f"{class_name}: {len(paths)} images"
        )

    # Equal probability for all seven classes

    balanced_ds = tf.data.Dataset.sample_from_datasets(
        class_datasets,
        weights=class_sampling_weights,
        seed=RANDOM_STATE,
        stop_on_empty_dataset=False
    )

    balanced_ds = balanced_ds.batch(
        BATCH_SIZE
    )

    balanced_ds = balanced_ds.prefetch(
        AUTOTUNE
    )

    return balanced_ds


print("\nPreparing datasets...")

train_ds = create_balanced_dataset(
    train_df
)

val_ds = create_validation_dataset(
    val_df
)

STEPS_PER_EPOCH = math.ceil(
    len(train_df) / BATCH_SIZE
)

print("\nSteps per epoch:", STEPS_PER_EPOCH)


# =====================================================
# 12. DATA AUGMENTATION
# =====================================================

augmentation = models.Sequential(

    [

        layers.RandomFlip(
            "horizontal"
        ),

        layers.RandomRotation(
            0.05
        ),

        layers.RandomZoom(
            0.10
        )

    ],

    name="data_augmentation"

)


# =====================================================
# 13. LOAD MOBILENETV2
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


# =====================================================
# 14. BUILD CLASSIFICATION MODEL
# =====================================================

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

    inputs=inputs,

    outputs=outputs,

    name="HAM10000_MobileNetV2_Focal"

)


# =====================================================
# 15. PHASE 1: TRAIN CLASSIFICATION HEAD
# =====================================================

print("\n======================================")
print("PHASE 1: FOCAL LOSS CLASSIFICATION HEAD")
print("======================================")

model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=HEAD_LEARNING_RATE
    ),

    loss=SparseCategoricalFocalLoss(
        gamma=FOCAL_GAMMA
    ),

    metrics=["accuracy"]

)

model.summary()


head_callbacks = [

    tf.keras.callbacks.ModelCheckpoint(

        filepath=(
            f"{MODEL_DIR}/{MODEL_PREFIX}_head_best.keras"
        ),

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

        min_lr=0.00001,

        verbose=1

    ),

    tf.keras.callbacks.CSVLogger(

        f"{REPORT_DIR}/{MODEL_PREFIX}_head_training.csv"

    )

]


history1 = model.fit(

    train_ds,

    validation_data=val_ds,

    steps_per_epoch=STEPS_PER_EPOCH,

    epochs=EPOCHS_HEAD,

    callbacks=head_callbacks,

    verbose=1

)


# =====================================================
# 16. PHASE 2: FINE-TUNING
# =====================================================

print("\n======================================")
print("PHASE 2: MOBILENETV2 FINE-TUNING")
print("======================================")

base_model.trainable = True

# Unfreeze last 30 layers

for layer in base_model.layers[:-30]:

    layer.trainable = False

# Keep BatchNormalization frozen

for layer in base_model.layers:

    if isinstance(
        layer,
        layers.BatchNormalization
    ):

        layer.trainable = False


model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=FINE_LEARNING_RATE
    ),

    loss=SparseCategoricalFocalLoss(
        gamma=FOCAL_GAMMA
    ),

    metrics=["accuracy"]

)


fine_callbacks = [

    tf.keras.callbacks.ModelCheckpoint(

        filepath=(
            f"{MODEL_DIR}/{MODEL_PREFIX}_finetuned_best.keras"
        ),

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

        f"{REPORT_DIR}/{MODEL_PREFIX}_finetuning.csv"

    )

]


history2 = model.fit(

    train_ds,

    validation_data=val_ds,

    steps_per_epoch=STEPS_PER_EPOCH,

    epochs=EPOCHS_FINE,

    callbacks=fine_callbacks,

    verbose=1

)


# =====================================================
# 17. SELECT BEST MODEL USING VALIDATION LOSS
# =====================================================

print("\nSelecting best model...")

head_best_loss = min(
    history1.history["val_loss"]
)

fine_best_loss = min(
    history2.history["val_loss"]
)

if fine_best_loss < head_best_loss:

    best_checkpoint = (
        f"{MODEL_DIR}/{MODEL_PREFIX}_finetuned_best.keras"
    )

    best_phase = "Fine-tuning"

else:

    best_checkpoint = (
        f"{MODEL_DIR}/{MODEL_PREFIX}_head_best.keras"
    )

    best_phase = "Classification Head"

print("Best phase:", best_phase)
print("Head best validation loss:", head_best_loss)
print("Fine-tuning best validation loss:", fine_best_loss)

model = tf.keras.models.load_model(
    best_checkpoint,
    compile=False
)

final_model_path = (
    f"{MODEL_DIR}/{MODEL_PREFIX}_final.keras"
)

model.save(final_model_path)

print("\nBest model saved:", final_model_path)


# =====================================================
# 18. SAVE TRAINING HISTORY
# =====================================================

def convert_history(history):

    return {

        key: [
            float(value)
            for value in values
        ]

        for key, values in history.items()

    }


history_data = {

    "experiment": MODEL_PREFIX,

    "architecture": "MobileNetV2",

    "loss": "Sparse Categorical Focal Loss",

    "focal_gamma": FOCAL_GAMMA,

    "sampling": "Equal probability class sampling",

    "class_weighting": "None",

    "best_phase": best_phase,

    "head_best_val_loss": float(head_best_loss),

    "fine_best_val_loss": float(fine_best_loss),

    "phase1": convert_history(
        history1.history
    ),

    "phase2": convert_history(
        history2.history
    )

}


with open(
    f"{REPORT_DIR}/{MODEL_PREFIX}_history.json",
    "w"
) as f:

    json.dump(
        history_data,
        f,
        indent=4
    )


# =====================================================
# 19. SAVE EXPERIMENT CONFIGURATION
# =====================================================

experiment_config = {

    "architecture": "MobileNetV2",

    "image_size": IMAGE_SIZE,

    "batch_size": BATCH_SIZE,

    "focal_gamma": FOCAL_GAMMA,

    "sampling": "Balanced sampling",

    "class_weights": None,

    "head_learning_rate": HEAD_LEARNING_RATE,

    "fine_learning_rate": FINE_LEARNING_RATE,

    "epochs_head": EPOCHS_HEAD,

    "epochs_fine": EPOCHS_FINE,

    "classes": class_names,

    "training_images": len(train_df),

    "validation_images": len(val_df),

    "steps_per_epoch": STEPS_PER_EPOCH

}


with open(
    f"{REPORT_DIR}/{MODEL_PREFIX}_config.json",
    "w"
) as f:

    json.dump(
        experiment_config,
        f,
        indent=4
    )


# =====================================================
# 20. FINAL TRAINING SUMMARY
# =====================================================

print("\n======================================")
print("MOBILENETV2 FOCAL TRAINING COMPLETED!")
print("======================================")

print("Architecture: MobileNetV2")

print("Experiment:", MODEL_PREFIX)

print("Loss: Sparse Categorical Focal Loss")

print("Focal Gamma:", FOCAL_GAMMA)

print("Sampling: Balanced Sampling")

print("Class Weighting: Disabled")

print("Image Size:", IMAGE_SIZE)

print("Training Images:", len(train_df))

print("Validation Images:", len(val_df))

print("Number of Classes:", num_classes)

print("Best Phase:", best_phase)

print("\nSaved Models:")

print(
    f"1. {MODEL_DIR}/{MODEL_PREFIX}_head_best.keras"
)

print(
    f"2. {MODEL_DIR}/{MODEL_PREFIX}_finetuned_best.keras"
)

print(
    f"3. {final_model_path}"
)

print("\nSaved Reports:")

print(
    f"1. {REPORT_DIR}/{MODEL_PREFIX}_history.json"
)

print(
    f"2. {REPORT_DIR}/{MODEL_PREFIX}_head_training.csv"
)

print(
    f"3. {REPORT_DIR}/{MODEL_PREFIX}_finetuning.csv"
)

print(
    f"4. {REPORT_DIR}/{MODEL_PREFIX}_config.json"
)

print("\nAll training tasks completed successfully!")
