
import os
import json
import gc
import random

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

RANDOM_STATE = 42

# Class-Balanced Focal Loss
CB_BETA = 0.999
FOCAL_GAMMA = 2.0

MAX_CLASS_WEIGHT = 5.0
MIN_CLASS_WEIGHT = 0.5

SPLIT_DIR = "data/splits"

IMAGE_DIRS = [
    "data/raw/HAM10000_images_part_1",
    "data/raw/HAM10000_images_part_2"
]

MODEL_DIR = "models"
REPORT_DIR = "reports"

MODEL_PREFIX = "mobilenet_v4_cb_focal"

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
                folder,
                filename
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

for df in [train_df, val_df]:

    for column in required_columns:

        if column not in df.columns:
            raise ValueError(
                f"Missing required column: {column}"
            )

if train_df["image_id"].duplicated().any():
    raise ValueError("Duplicate training image IDs!")

if val_df["image_id"].duplicated().any():
    raise ValueError("Duplicate validation image IDs!")

train_df["image_path"] = train_df["image_id"].map(
    image_paths
)

val_df["image_path"] = val_df["image_id"].map(
    image_paths
)

if train_df["image_path"].isna().any():
    raise FileNotFoundError(
        "Missing training images detected!"
    )

if val_df["image_path"].isna().any():
    raise FileNotFoundError(
        "Missing validation images detected!"
    )

print("Training images:", len(train_df))
print("Validation images:", len(val_df))


# =====================================================
# 5. VERIFY LESION LEAKAGE
# =====================================================

print("\nChecking lesion leakage...")

train_lesions = set(train_df["lesion_id"].dropna())
val_lesions = set(val_df["lesion_id"].dropna())

if train_lesions.intersection(val_lesions):

    raise ValueError(
        "Lesion leakage detected between train and validation!"
    )

print("Train-validation lesion leakage: ZERO")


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

print("\nClasses:", class_names)

print("Number of classes:", num_classes)

with open(
    f"{MODEL_DIR}/class_names.json",
    "w"
) as f:

    json.dump(
        class_names,
        f,
        indent=4
    )


# =====================================================
# 7. CLASS DISTRIBUTION
# =====================================================

print("\nTRAINING CLASS DISTRIBUTION")

train_counts = (
    train_df["label"]
    .value_counts()
    .reindex(
        range(num_classes),
        fill_value=0
    )
)

for i, name in enumerate(class_names):

    print(f"{name}: {train_counts.iloc[i]}")

if (train_counts == 0).any():
    raise ValueError(
        "A training class has zero samples!"
    )


# =====================================================
# 8. CLASS-BALANCED WEIGHT CALCULATION
# =====================================================

print("\nCalculating effective number weights...")

counts = train_counts.values.astype(np.float64)

# Effective number of samples:
# E_n = (1 - beta^n) / (1 - beta)

effective_num = (
    1.0 - np.power(CB_BETA, counts)
) / (1.0 - CB_BETA)

# Class-balanced weights:
# alpha = 1 / effective number

class_weights = 1.0 / effective_num

# Normalize
class_weights = (
    class_weights / np.mean(class_weights)
)

# Clip extreme weights
class_weights = np.clip(
    class_weights,
    MIN_CLASS_WEIGHT,
    MAX_CLASS_WEIGHT
)

# Normalize again
class_weights = (
    class_weights / np.mean(class_weights)
)

# Final weights
class_weights = class_weights.astype(np.float32)

alpha_weights = {
    i: float(class_weights[i])
    for i in range(num_classes)
}

print("\nCLASS-BALANCED WEIGHTS")

for i, name in enumerate(class_names):

    print(
        f"{name}: {class_weights[i]:.4f}"
    )

with open(
    f"{REPORT_DIR}/{MODEL_PREFIX}_class_weights.json",
    "w"
) as f:

    json.dump(
        {
            class_names[i]: float(class_weights[i])
            for i in range(num_classes)
        },
        f,
        indent=4
    )


# =====================================================
# 9. CUSTOM CLASS-BALANCED FOCAL LOSS
# =====================================================

@tf.keras.utils.register_keras_serializable(
    package="HAM10000"
)
class ClassBalancedFocalLoss(tf.keras.losses.Loss):

    def __init__(
        self,
        alpha,
        gamma=2.0,
        name="class_balanced_focal_loss",
        **kwargs
    ):

        super().__init__(
            name=name,
            **kwargs
        )

        self.alpha = [
            float(x) for x in alpha
        ]

        self.gamma = float(gamma)

    def call(self, y_true, y_pred):

        y_true = tf.cast(
            tf.reshape(y_true, [-1]),
            tf.int32
        )

        y_pred = tf.cast(
            y_pred,
            tf.float32
        )

        epsilon = tf.keras.backend.epsilon()

        y_pred = tf.clip_by_value(
            y_pred,
            epsilon,
            1.0 - epsilon
        )

        # Probability of the correct class
        p_t = tf.gather(
            y_pred,
            y_true,
            axis=1,
            batch_dims=1
        )

        # Class-specific alpha
        alpha_tensor = tf.constant(
            self.alpha,
            dtype=tf.float32
        )

        alpha_t = tf.gather(
            alpha_tensor,
            y_true
        )

        # Focal modulation
        focal_factor = tf.pow(
            1.0 - p_t,
            self.gamma
        )

        # Cross entropy
        cross_entropy = -tf.math.log(p_t)

        # Class-Balanced Focal Loss
        loss = (
            alpha_t
            * focal_factor
            * cross_entropy
        )

        return loss

    def get_config(self):

        config = super().get_config()

        config.update({
            "alpha": self.alpha,
            "gamma": self.gamma
        })

        return config


focal_loss = ClassBalancedFocalLoss(
    alpha=class_weights.tolist(),
    gamma=FOCAL_GAMMA
)


# =====================================================
# 10. IMAGE PREPROCESSING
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
# 11. TF.DATA PIPELINE
# =====================================================

def create_dataset(df, training=False):

    paths = df["image_path"].values

    labels = df["label"].values.astype(
        np.int32
    )

    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    if training:

        dataset = dataset.shuffle(
            buffer_size=len(paths),
            seed=RANDOM_STATE,
            reshuffle_each_iteration=True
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

    return dataset


print("\nCreating TensorFlow datasets...")

train_ds = create_dataset(
    train_df,
    training=True
)

val_ds = create_dataset(
    val_df,
    training=False
)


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
# 14. BUILD MODEL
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
    name="HAM10000_MobileNetV2_CB_Focal"
)


# =====================================================
# 15. PHASE 1: TRAIN CLASSIFICATION HEAD
# =====================================================

print("\n========================================")
print("PHASE 1: CLASS-BALANCED FOCAL HEAD")
print("========================================")

model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=HEAD_LEARNING_RATE
    ),

    loss=focal_loss,

    metrics=[
        "accuracy"
    ]

)

model.summary()


head_path = (
    f"{MODEL_DIR}/{MODEL_PREFIX}_head_best.keras"
)

head_callbacks = [

    tf.keras.callbacks.ModelCheckpoint(

        filepath=head_path,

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

    epochs=EPOCHS_HEAD,

    callbacks=head_callbacks,

    verbose=1

)


# =====================================================
# 16. PHASE 2: FINE-TUNING
# =====================================================

print("\n========================================")
print("PHASE 2: CLASS-BALANCED FOCAL FINE-TUNING")
print("========================================")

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

    loss=focal_loss,

    metrics=[
        "accuracy"
    ]

)


fine_path = (
    f"{MODEL_DIR}/{MODEL_PREFIX}_finetuned_best.keras"
)

fine_callbacks = [

    tf.keras.callbacks.ModelCheckpoint(

        filepath=fine_path,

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

    epochs=EPOCHS_FINE,

    callbacks=fine_callbacks,

    verbose=1

)


# =====================================================
# 17. SELECT BEST PHASE
# =====================================================

print("\nSelecting best model...")

head_best_loss = min(
    history1.history["val_loss"]
)

fine_best_loss = min(
    history2.history["val_loss"]
)

print(
    "Head best validation loss:",
    head_best_loss
)

print(
    "Fine-tuning best validation loss:",
    fine_best_loss
)

if fine_best_loss < head_best_loss:

    selected_path = fine_path

    selected_phase = "Fine-tuning"

else:

    selected_path = head_path

    selected_phase = "Classification Head"

print("Best phase:", selected_phase)


# =====================================================
# 18. SAVE BEST FINAL MODEL
# =====================================================

print("\nSaving best model...")

best_model = tf.keras.models.load_model(
    selected_path,
    compile=False
)

final_model_path = (
    f"{MODEL_DIR}/{MODEL_PREFIX}_final.keras"
)

best_model.save(final_model_path)

print(
    "Best model saved:",
    final_model_path
)


# =====================================================
# 19. SAVE TRAINING HISTORY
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
# 20. SAVE EXPERIMENT CONFIGURATION
# =====================================================

experiment_config = {

    "experiment": "MobileNetV2 Class-Balanced Focal Loss",

    "architecture": "MobileNetV2",

    "image_size": list(IMAGE_SIZE),

    "batch_size": BATCH_SIZE,

    "head_epochs": EPOCHS_HEAD,

    "fine_tuning_epochs": EPOCHS_FINE,

    "head_learning_rate": HEAD_LEARNING_RATE,

    "fine_learning_rate": FINE_LEARNING_RATE,

    "beta": CB_BETA,

    "focal_gamma": FOCAL_GAMMA,

    "minimum_class_weight": MIN_CLASS_WEIGHT,

    "maximum_class_weight": MAX_CLASS_WEIGHT,

    "class_names": class_names,

    "class_weights": {
        class_names[i]: float(class_weights[i])
        for i in range(num_classes)
    },

    "best_phase": selected_phase,

    "head_best_validation_loss": float(head_best_loss),

    "fine_best_validation_loss": float(fine_best_loss),

    "final_model_path": final_model_path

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
# 21. FINAL TRAINING SUMMARY
# =====================================================

print("\n========================================")
print("MOBILENETV2 CB FOCAL TRAINING COMPLETED!")
print("========================================")

print("Architecture: MobileNetV2")

print("Experiment: Class-Balanced Focal Loss")

print("Beta:", CB_BETA)

print("Gamma:", FOCAL_GAMMA)

print("Image size:", IMAGE_SIZE)

print("Training images:", len(train_df))

print("Validation images:", len(val_df))

print("Number of classes:", num_classes)

print("Best phase:", selected_phase)

print("\nSaved models:")

print(
    f"1. {head_path}"
)

print(
    f"2. {fine_path}"
)

print(
    f"3. {final_model_path}"
)

print("\nSaved reports:")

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
    f"4. {REPORT_DIR}/{MODEL_PREFIX}_class_weights.json"
)

print(
    f"5. {REPORT_DIR}/{MODEL_PREFIX}_config.json"
)

print("\nAll training tasks completed successfully!")
