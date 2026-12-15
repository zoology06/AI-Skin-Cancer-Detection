
import os
import json
import numpy as np
import tensorflow as tf

from sklearn.preprocessing import LabelEncoder
from tensorflow.keras import layers, models

# Configuration
IMAGE_SIZE = 224
INPUT_SHAPE = (IMAGE_SIZE, IMAGE_SIZE, 3)
BATCH_SIZE = 32
LEARNING_RATE = 0.001

DATA_DIR = "data/processed"
MODEL_DIR = "models"

os.makedirs(MODEL_DIR, exist_ok=True)

# Load labels
y_train = np.load(
    f"{DATA_DIR}/train_labels.npy",
    allow_pickle=True
)

y_val = np.load(
    f"{DATA_DIR}/validation_labels.npy",
    allow_pickle=True
)

# Encode disease labels
label_encoder = LabelEncoder()
label_encoder.fit(y_train)

y_train_encoded = label_encoder.transform(y_train)
y_val_encoded = label_encoder.transform(y_val)

NUM_CLASSES = len(label_encoder.classes_)

# Save class names
class_names = label_encoder.classes_.tolist()

with open(f"{MODEL_DIR}/class_names.json", "w") as f:
    json.dump(class_names, f, indent=4)

print("Disease classes:", class_names)
print("Number of classes:", NUM_CLASSES)

# Build CNN architecture
def build_cnn_model():

    model = models.Sequential([

        layers.Input(shape=INPUT_SHAPE),

        # Block 1
        layers.Conv2D(32, (3, 3), activation="relu",
                      padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        # Block 2
        layers.Conv2D(64, (3, 3), activation="relu",
                      padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        # Block 3
        layers.Conv2D(128, (3, 3), activation="relu",
                      padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        # Block 4
        layers.Conv2D(256, (3, 3), activation="relu",
                      padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        # Classification head
        layers.GlobalAveragePooling2D(),

        layers.Dense(256, activation="relu"),
        layers.Dropout(0.5),

        layers.Dense(NUM_CLASSES, activation="softmax")
    ])

    return model


# Create model
model = build_cnn_model()

# Compile model
model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Display architecture
model.summary()

print("\nCNN model created successfully!")
