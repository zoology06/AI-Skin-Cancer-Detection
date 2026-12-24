
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras.models import Model
from tensorflow.keras.layers import InputLayer
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


# =====================================================
# 1. CONFIGURATION
# =====================================================

MODEL_PATH = Path("models/mobilenet_v2_tempered_final.keras")
CLASS_NAMES_PATH = Path("models/class_names.json")
TEST_CSV = Path("data/splits/test.csv")

IMAGE_DIRS = [
    Path("data/raw/HAM10000_images_part_1"),
    Path("data/raw/HAM10000_images_part_2")
]

OUTPUT_DIR = Path("assets/results/gradcam")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = (160, 160)

BACKBONE_NAME = "mobilenetv2_1.00_160"
LAST_CONV_LAYER = "Conv_1"


# =====================================================
# 2. CHECK REQUIRED FILES
# =====================================================

print("Checking required files...")

for path in [MODEL_PATH, CLASS_NAMES_PATH, TEST_CSV]:

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")


# =====================================================
# 3. LOAD MODEL AND CLASS NAMES
# =====================================================

print("\nLoading model...")

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

with open(CLASS_NAMES_PATH, "r") as file:
    class_names = json.load(file)

print("Model loaded successfully.")
print("Classes:", class_names)


# =====================================================
# 4. LOAD TEST DATA
# =====================================================

print("\nLoading test dataset...")

test_df = pd.read_csv(TEST_CSV)

required_columns = ["image_id", "dx"]

for column in required_columns:

    if column not in test_df.columns:
        raise ValueError(f"Missing column: {column}")

print("Total test images:", len(test_df))


# =====================================================
# 5. SELECT ONE IMAGE PER CLASS
# =====================================================

print("\nSelecting representative images...")

selected_rows = []

for class_name in class_names:

    class_rows = test_df[
        test_df["dx"].astype(str) == class_name
    ]

    if class_rows.empty:
        print("Warning: No image found for", class_name)
        continue

    selected_rows.append(class_rows.iloc[0])

if not selected_rows:
    raise RuntimeError("No representative images found.")

print("Selected images:", len(selected_rows))


# =====================================================
# 6. PREPARE GRAD-CAM MODEL
# =====================================================

print("\nPreparing Grad-CAM model...")

backbone = model.get_layer(BACKBONE_NAME)

last_conv_layer = backbone.get_layer(
    LAST_CONV_LAYER
)

backbone_index = model.layers.index(backbone)

layers_before_backbone = model.layers[:backbone_index]

layers_after_backbone = model.layers[backbone_index + 1:]

feature_model = Model(
    inputs=backbone.input,
    outputs=[
        last_conv_layer.output,
        backbone.output
    ],
    name="gradcam_feature_model"
)

print("Backbone:", backbone.name)
print("Convolution layer:", last_conv_layer.name)
print("Grad-CAM model ready.")


# =====================================================
# 7. HELPER FUNCTION: PASS THROUGH LAYERS
# =====================================================

def pass_through_layers(x, layers):

    for layer in layers:

        # InputLayer does not need to be called.
        if isinstance(layer, InputLayer):
            continue

        # Do not pass training as an argument.
        # Dropout and augmentation layers use inference mode.
        x = layer(x)

    return x


# =====================================================
# 8. PROCESS EACH IMAGE
# =====================================================

results = []

for image_number, row in enumerate(
    selected_rows,
    start=1
):

    image_id = str(row["image_id"])
    true_label = str(row["dx"])

    print("\n" + "=" * 55)
    print(f"Processing {image_number}/{len(selected_rows)}")
    print("Image ID:", image_id)
    print("Actual class:", true_label)

    # -------------------------------------------------
    # Find original image
    # -------------------------------------------------

    image_path = None

    for directory in IMAGE_DIRS:

        candidate = directory / f"{image_id}.jpg"

        if candidate.exists():
            image_path = candidate
            break

    if image_path is None:

        print("Image not found. Skipping:", image_id)
        continue

    # -------------------------------------------------
    # Load image
    # -------------------------------------------------

    original_image = cv2.imread(str(image_path))

    if original_image is None:

        print("Could not read image. Skipping.")
        continue

    original_image = cv2.cvtColor(
        original_image,
        cv2.COLOR_BGR2RGB
    )

    resized_image = cv2.resize(
        original_image,
        IMAGE_SIZE
    )

    input_array = np.expand_dims(
        resized_image.astype(np.float32),
        axis=0
    )

    input_array = preprocess_input(
        input_array.copy()
    )

    input_tensor = tf.convert_to_tensor(
        input_array,
        dtype=tf.float32
    )

    # -------------------------------------------------
    # Calculate gradients
    # -------------------------------------------------

    print("Calculating gradients...")

    with tf.GradientTape() as tape:

        x = pass_through_layers(
            input_tensor,
            layers_before_backbone
        )

        conv_outputs, backbone_features = feature_model(
            x,
            training=False
        )

        predictions = pass_through_layers(
            backbone_features,
            layers_after_backbone
        )

        predicted_index = tf.argmax(
            predictions[0]
        )

        class_score = predictions[:, predicted_index]

    gradients = tape.gradient(
        class_score,
        conv_outputs
    )

    if gradients is None:

        print("Gradient calculation failed. Skipping.")
        continue

    # -------------------------------------------------
    # Generate Grad-CAM heatmap
    # -------------------------------------------------

    pooled_gradients = tf.reduce_mean(
        gradients,
        axis=(0, 1, 2)
    )

    conv_features = conv_outputs[0]

    heatmap = tf.reduce_sum(
        conv_features * pooled_gradients,
        axis=-1
    )

    heatmap = tf.maximum(
        heatmap,
        0
    ).numpy()

    maximum = np.max(heatmap)

    if maximum > 0:
        heatmap = heatmap / maximum
    else:
        print("Warning: Heatmap has no positive activation.")

    heatmap = cv2.resize(
        heatmap,
        (
            original_image.shape[1],
            original_image.shape[0]
        )
    )

    # -------------------------------------------------
    # Create coloured heatmap
    # -------------------------------------------------

    heatmap_uint8 = np.uint8(
        255 * heatmap
    )

    colored_heatmap = cv2.applyColorMap(
        heatmap_uint8,
        cv2.COLORMAP_JET
    )

    colored_heatmap = cv2.cvtColor(
        colored_heatmap,
        cv2.COLOR_BGR2RGB
    )

    overlay = cv2.addWeighted(
        original_image,
        0.6,
        colored_heatmap,
        0.4,
        0
    )

    # -------------------------------------------------
    # Prediction details
    # -------------------------------------------------

    predicted_index = int(
        predicted_index.numpy()
    )

    predicted_label = class_names[predicted_index]

    confidence = float(
        predictions[0, predicted_index].numpy()
    ) * 100

    print("Predicted class:", predicted_label)
    print(f"Confidence: {confidence:.2f}%")

    # -------------------------------------------------
    # Create class output directory
    # -------------------------------------------------

    class_output_dir = OUTPUT_DIR / true_label

    class_output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    original_path = (
        class_output_dir / f"{image_id}_original.png"
    )

    heatmap_path = (
        class_output_dir / f"{image_id}_heatmap.png"
    )

    overlay_path = (
        class_output_dir / f"{image_id}_overlay.png"
    )

    combined_path = (
        class_output_dir / f"{image_id}_result.png"
    )

    # -------------------------------------------------
    # Save individual images
    # -------------------------------------------------

    plt.imsave(
        original_path,
        original_image
    )

    plt.imsave(
        heatmap_path,
        heatmap,
        cmap="jet"
    )

    plt.imsave(
        overlay_path,
        overlay
    )

    # -------------------------------------------------
    # Combined visualization
    # -------------------------------------------------

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(15, 5)
    )

    axes[0].imshow(original_image)
    axes[0].set_title(
        f"Original Image\nActual: {true_label}"
    )
    axes[0].axis("off")

    axes[1].imshow(
        heatmap,
        cmap="jet"
    )
    axes[1].set_title("Grad-CAM Heatmap")
    axes[1].axis("off")

    axes[2].imshow(overlay)
    axes[2].set_title(
        f"Prediction: {predicted_label}\n"
        f"Confidence: {confidence:.2f}%"
    )
    axes[2].axis("off")

    fig.tight_layout()

    fig.savefig(
        combined_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    # -------------------------------------------------
    # Store result
    # -------------------------------------------------

    results.append({
        "image_id": image_id,
        "actual_class": true_label,
        "predicted_class": predicted_label,
        "confidence": round(confidence, 2),
        "correct_prediction": (
            true_label == predicted_label
        )
    })


# =====================================================
# 9. SAVE SUMMARY CSV
# =====================================================

if results:

    results_df = pd.DataFrame(results)

    summary_path = (
        OUTPUT_DIR / "gradcam_summary.csv"
    )

    results_df.to_csv(
        summary_path,
        index=False
    )

    print("\n========== GRAD-CAM SUMMARY ==========")

    print(
        results_df.to_string(index=False)
    )

    print("\nSummary saved:", summary_path)

else:

    print("\nNo Grad-CAM results were generated.")


# =====================================================
# 10. FINAL OUTPUT
# =====================================================

print("\n========== COMPLETED ==========")

print("Output directory:", OUTPUT_DIR)
print("Images processed:", len(results))

print("\nGrad-CAM batch processing finished!")
