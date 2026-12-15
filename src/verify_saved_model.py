
import json
import numpy as np
import tensorflow as tf
from pathlib import Path

MODEL_PATH = "models/mobilenet_v2_tempered_final.keras"
CLASS_PATH = "models/class_names.json"

print("Loading class names...")

with open(CLASS_PATH, "r") as f:
    class_names = json.load(f)

print("Classes:", class_names)
print("Number of classes:", len(class_names))

print("\nLoading saved model...")

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print("\nMODEL LOADED SUCCESSFULLY")

print("Input shape:", model.input_shape)
print("Output shape:", model.output_shape)

# Dummy input test only: checks that the model can run inference.
# It does NOT validate real image predictions.
input_shape = model.input_shape

dummy = np.zeros(
    (1, input_shape[1], input_shape[2], input_shape[3]),
    dtype=np.float32
)

prediction = model.predict(dummy, verbose=0)

print("\nInference test successful")
print("Prediction shape:", prediction.shape)
print("Prediction values:", prediction[0])
print("Predicted class:", class_names[np.argmax(prediction[0])])

assert len(class_names) == prediction.shape[1], (
    "Class count does not match model output!"
)

print("\nSUCCESS: Saved model and class mapping are compatible.")
