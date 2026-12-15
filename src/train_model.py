
import os
import json
import gc
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight

# Configuration
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 8
EPOCHS = 30
LEARNING_RATE = 0.001

SPLIT_DIR = "data/splits"
IMAGE_DIRS = [
    "data/raw/HAM10000_images_part_1",
    "data/raw/HAM10000_images_part_2"
]

MODEL_DIR = "models"
REPORT_DIR = "reports"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

# Reduce TensorFlow memory usage
tf.keras.backend.clear_session()
gc.collect()

# GPU memory configuration (if GPU exists)
for gpu in tf.config.list_physical_devices("GPU"):
    try:
        tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError:
        pass

# Map image IDs to paths
print("Mapping image paths...")

image_paths = {}

for folder in IMAGE_DIRS:
    for filename in os.listdir(folder):
        if filename.lower().endswith(".jpg"):
            image_id = os.path.splitext(filename)[0]
            image_paths[image_id] = os.path.join(folder, filename)

# Load split CSV files
train_df = pd.read_csv(f"{SPLIT_DIR}/train.csv")
val_df = pd.read_csv(f"{SPLIT_DIR}/validation.csv")

train_df["image_path"] = train_df["image_id"].map(image_paths)
val_df["image_path"] = val_df["image_id"].map(image_paths)

train_df = train_df.dropna(subset=["image_path"]).reset_index(drop=True)
val_df = val_df.dropna(subset=["image_path"]).reset_index(drop=True)

# Encode labels
label_encoder = LabelEncoder()
label_encoder.fit(train_df["dx"])

class_names = label_encoder.classes_.tolist()
num_classes = len(class_names)

train_df["label"] = label_encoder.transform(train_df["dx"])
val_df["label"] = label_encoder.transform(val_df["dx"])

with open(f"{MODEL_DIR}/class_names.json", "w") as f:
    json.dump(class_names, f, indent=4)

print("Classes:", class_names)
print("Training images:", len(train_df))
print("Validation images:", len(val_df))

# Calculate class weights
class_weights_array = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(num_classes),
    y=train_df["label"].values
)

class_weights = {
    i: float(weight)
    for i, weight in enumerate(class_weights_array)
}

print("Class weights:", class_weights)

# Image loading function
def load_image(path, label):
    image = tf.io.read_file(path)
    image = tf.io.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, IMAGE_SIZE)
    image = tf.cast(image, tf.float32) / 255.0

    return image, label

# Create TensorFlow datasets
def create_dataset(dataframe, training=False):

    paths = dataframe["image_path"].values
    labels = dataframe["label"].values.astype(np.int32)

    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    if training:
        dataset = dataset.shuffle(
            buffer_size=len(paths),
            seed=42
        )

    dataset = dataset.map(
        load_image,
        num_parallel_calls=2
    )

    dataset = dataset.batch(BATCH_SIZE)

    dataset = dataset.prefetch(1)

    return dataset

print("Creating datasets...")

train_dataset = create_dataset(train_df, training=True)
val_dataset = create_dataset(val_df)

# Build CNN model
from tensorflow.keras import layers, models

def build_cnn_model():

    model = models.Sequential([

        layers.Input(shape=(224, 224, 3)),

        layers.Conv2D(32, 3, activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),

        layers.Conv2D(64, 3, activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),

        layers.Conv2D(128, 3, activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),

        layers.Conv2D(256, 3, activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),

        layers.GlobalAveragePooling2D(),

        layers.Dense(256, activation="relu"),
        layers.Dropout(0.5),

        layers.Dense(num_classes, activation="softmax")
    ])

    return model

model = build_cnn_model()

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Training callbacks
callbacks = [

    tf.keras.callbacks.ModelCheckpoint(
        f"{MODEL_DIR}/best_model.keras",
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
        verbose=1
    ),

    tf.keras.callbacks.CSVLogger(
        f"{REPORT_DIR}/training_log.csv"
    )
]

# Train model
print("\nStarting CNN training...")

history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks,
    verbose=1
)

# Save final model
model.save(f"{MODEL_DIR}/final_model.keras")

# Save training history
history_data = {
    key: [float(value) for value in values]
    for key, values in history.history.items()
}

with open(f"{REPORT_DIR}/history.json", "w") as f:
    json.dump(history_data, f, indent=4)

print("\nTraining completed!")
print("Best model: models/best_model.keras")
print("Final model: models/final_model.keras")
