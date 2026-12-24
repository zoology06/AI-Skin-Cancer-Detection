
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.image as mpimg


# =====================================================
# 1. CONFIGURATION
# =====================================================

BASE_DIR = Path("assets/results/gradcam")

SUMMARY_CSV = BASE_DIR / "gradcam_summary.csv"

OUTPUT_FILE = BASE_DIR / "gradcam_comparison.png"

CLASS_ORDER = [
    "akiec",
    "bcc",
    "bkl",
    "df",
    "mel",
    "nv",
    "vasc"
]

IMAGE_TYPES = [
    ("original", "Original Image"),
    ("heatmap", "Grad-CAM Heatmap"),
    ("overlay", "Grad-CAM Overlay")
]


# =====================================================
# 2. LOAD SUMMARY
# =====================================================

print("Loading Grad-CAM summary...")

if not SUMMARY_CSV.exists():
    raise FileNotFoundError(SUMMARY_CSV)

df = pd.read_csv(SUMMARY_CSV)

required_columns = [
    "image_id",
    "actual_class",
    "predicted_class",
    "confidence",
    "correct_prediction"
]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Missing column: {column}")


# =====================================================
# 3. CREATE FIGURE AND GRID
# =====================================================

print("Creating final comparison figure...")

fig = plt.figure(
    figsize=(18, 23),
    facecolor="white"
)

grid = fig.add_gridspec(
    nrows=8,
    ncols=4,
    width_ratios=[1.2, 2.2, 2.2, 2.2],
    height_ratios=[0.45, 1, 1, 1, 1, 1, 1, 1],
    left=0.045,
    right=0.98,
    top=0.91,
    bottom=0.035,
    hspace=0.18,
    wspace=0.12
)


# =====================================================
# 4. COLUMN HEADINGS
# =====================================================

for col, (_, title) in enumerate(IMAGE_TYPES, start=1):

    ax = fig.add_subplot(grid[0, col])

    ax.text(
        0.5,
        0.5,
        title,
        ha="center",
        va="center",
        fontsize=14,
        fontweight="bold"
    )

    ax.axis("off")


# =====================================================
# 5. PROCESS EACH CLASS
# =====================================================

processed_classes = 0

for row_index, class_name in enumerate(CLASS_ORDER):

    # Actual image row starts at 1.
    grid_row = row_index + 1

    class_rows = df[
        df["actual_class"].astype(str) == class_name
    ]

    if class_rows.empty:
        print("Warning: Missing class:", class_name)
        continue

    row = class_rows.iloc[0]

    image_id = str(row["image_id"])

    predicted_class = str(row["predicted_class"])

    confidence = float(row["confidence"])

    correct = predicted_class == class_name

    status = "CORRECT" if correct else "INCORRECT"

    print(f"Processing {class_name.upper()}: {image_id}")


    # -------------------------------------------------
    # CLASS INFORMATION
    # -------------------------------------------------

    info_ax = fig.add_subplot(grid[grid_row, 0])

    info_ax.axis("off")

    info_ax.text(
        0.02, 0.72,
        class_name.upper(),
        fontsize=15,
        fontweight="bold",
        va="center"
    )

    info_ax.text(
        0.02, 0.48,
        f"Predicted: {predicted_class}",
        fontsize=10,
        va="center"
    )

    info_ax.text(
        0.02, 0.27,
        f"Confidence: {confidence:.2f}%",
        fontsize=9,
        va="center"
    )

    info_ax.text(
        0.02, 0.06,
        status,
        fontsize=10,
        fontweight="bold",
        va="center"
    )


    # -------------------------------------------------
    # LOAD AND DISPLAY IMAGES
    # -------------------------------------------------

    class_dir = BASE_DIR / class_name

    for col_index, (image_type, _) in enumerate(
        IMAGE_TYPES,
        start=1
    ):

        image_path = (
            class_dir /
            f"{image_id}_{image_type}.png"
        )

        if not image_path.exists():
            raise FileNotFoundError(
                f"Missing image: {image_path}"
            )

        image = mpimg.imread(image_path)

        ax = fig.add_subplot(
            grid[grid_row, col_index]
        )

        ax.imshow(
            image,
            aspect="equal"
        )

        ax.set_axis_off()

    processed_classes += 1


# =====================================================
# 6. MAIN TITLE AND SUBTITLE
# =====================================================

fig.suptitle(
    "Grad-CAM Explainability Analysis",
    fontsize=21,
    fontweight="bold",
    y=0.985
)

fig.text(
    0.5,
    0.925,
    "Visual comparison across seven HAM10000 classes",
    ha="center",
    fontsize=10
)
# =====================================================
# 7. SAVE FIGURE
# =====================================================

print("\nSaving final figure...")

fig.savefig(
    OUTPUT_FILE,
    dpi=300,
    facecolor="white"
)

plt.show()

plt.close(fig)
fig.savefig(
    OUTPUT_FILE,
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)


# =====================================================
# 8. FINAL OUTPUT
# =====================================================

print("\n========== COMPLETED ==========")

print("Classes processed:", processed_classes)

print("Saved figure:", OUTPUT_FILE)

print("\nFinal Grad-CAM comparison generated!")
