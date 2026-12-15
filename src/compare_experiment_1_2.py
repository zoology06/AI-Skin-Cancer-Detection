
import os
import json
import numpy as np
import pandas as pd


# =====================================================
# EXPERIMENT 1 vs EXPERIMENT 2 COMPARISON
# =====================================================

REPORT_DIR = "reports"

E1_FILE = os.path.join(
    REPORT_DIR,
    "mobilenet_test_predictions.csv"
)

E2_FILE = os.path.join(
    REPORT_DIR,
    "mobilenet_v2_tempered_test_predictions.csv"
)

OUTPUT_DIR = REPORT_DIR

os.makedirs(OUTPUT_DIR, exist_ok=True)


# =====================================================
# 1. LOAD FILES
# =====================================================

print("\n========================================")
print("EXPERIMENT 1 vs EXPERIMENT 2")
print("PREDICTION COMPARISON")
print("========================================")

print("\nLoading prediction files...")

for file in [E1_FILE, E2_FILE]:

    if not os.path.exists(file):
        raise FileNotFoundError(
            f"Prediction file not found: {file}"
        )

e1 = pd.read_csv(E1_FILE)
e2 = pd.read_csv(E2_FILE)

print("Experiment 1 images:", len(e1))
print("Experiment 2 images:", len(e2))


# =====================================================
# 2. VERIFY REQUIRED COLUMNS
# =====================================================

required_columns = [
    "image_id",
    "dx",
    "predicted_label",
    "confidence",
    "correct_prediction"
]

for col in required_columns:

    if col not in e1.columns:
        raise ValueError(
            f"Column '{col}' missing in Experiment 1"
        )

    if col not in e2.columns:
        raise ValueError(
            f"Column '{col}' missing in Experiment 2"
        )

if len(e1) == 0 or len(e2) == 0:
    raise ValueError(
        "One or both prediction files are empty."
    )


# =====================================================
# 3. VALIDATE AND ALIGN IMAGE IDS
# =====================================================

print("\nChecking image IDs...")

if e1["image_id"].isna().any():
    raise ValueError(
        "Missing image IDs in Experiment 1."
    )

if e2["image_id"].isna().any():
    raise ValueError(
        "Missing image IDs in Experiment 2."
    )

if e1["image_id"].duplicated().any():
    raise ValueError(
        "Duplicate image IDs in Experiment 1."
    )

if e2["image_id"].duplicated().any():
    raise ValueError(
        "Duplicate image IDs in Experiment 2."
    )

e1["image_id"] = e1["image_id"].astype(str)
e2["image_id"] = e2["image_id"].astype(str)

e1 = (
    e1.sort_values("image_id")
    .reset_index(drop=True)
)

e2 = (
    e2.sort_values("image_id")
    .reset_index(drop=True)
)

if set(e1["image_id"]) != set(e2["image_id"]):

    missing_in_e2 = sorted(
        set(e1["image_id"]) - set(e2["image_id"])
    )

    missing_in_e1 = sorted(
        set(e2["image_id"]) - set(e1["image_id"])
    )

    raise ValueError(
        "Test image IDs do not match.\n"
        f"Missing in E2: {len(missing_in_e2)}\n"
        f"Missing in E1: {len(missing_in_e1)}"
    )

if not e1["image_id"].equals(e2["image_id"]):
    raise ValueError(
        "Image alignment failed."
    )

if not e1["dx"].astype(str).equals(
    e2["dx"].astype(str)
):
    raise ValueError(
        "Ground-truth labels differ between experiments."
    )

print("Same test images: YES")
print("Same ground-truth labels: YES")


# =====================================================
# 4. VALIDATE PREDICTIONS AND CONFIDENCE
# =====================================================

print("\nValidating predictions...")

for name, df in [
    ("Experiment 1", e1),
    ("Experiment 2", e2)
]:

    if df["predicted_label"].isna().any():
        raise ValueError(
            f"Missing predicted labels in {name}."
        )

    df["confidence"] = pd.to_numeric(
        df["confidence"],
        errors="coerce"
    )

    if not np.all(
        np.isfinite(df["confidence"].to_numpy())
    ):
        raise ValueError(
            f"Invalid confidence values in {name}."
        )

    if (
        (df["confidence"] < 0).any()
        or (df["confidence"] > 1).any()
    ):
        raise ValueError(
            f"Confidence outside [0, 1] in {name}."
        )


# =====================================================
# 5. COMPARE PREDICTED LABELS
# =====================================================

same_predictions = (
    e1["predicted_label"].astype(str).to_numpy()
    ==
    e2["predicted_label"].astype(str).to_numpy()
)

total = len(e1)

identical_count = int(
    same_predictions.sum()
)

different_count = int(
    total - identical_count
)

identical_percentage = (
    identical_count / total * 100
)

print("\n========================================")
print("PREDICTION COMPARISON")
print("========================================")

print("Total images:", total)

print("Identical predictions:", identical_count)

print("Different predictions:", different_count)

print(
    f"Identical prediction rate: "
    f"{identical_percentage:.2f}%"
)


# =====================================================
# 6. COMPARE CONFIDENCE
# =====================================================

confidence_e1 = e1["confidence"].to_numpy(
    dtype=float
)

confidence_e2 = e2["confidence"].to_numpy(
    dtype=float
)

confidence_difference = np.abs(
    confidence_e1 - confidence_e2
)

mean_confidence_difference = float(
    confidence_difference.mean()
)

max_confidence_difference = float(
    confidence_difference.max()
)

print("\n========================================")
print("CONFIDENCE COMPARISON")
print("========================================")

print(
    "Mean absolute confidence difference:",
    f"{mean_confidence_difference:.10f}"
)

print(
    "Maximum confidence difference:",
    f"{max_confidence_difference:.10f}"
)


# =====================================================
# 7. COMPARE PROBABILITY OUTPUTS
# =====================================================

print("\n========================================")
print("PROBABILITY COMPARISON")
print("========================================")

probability_columns_e1 = [
    col for col in e1.columns
    if col.startswith("probability_")
]

probability_columns_e2 = [
    col for col in e2.columns
    if col.startswith("probability_")
]

common_probability_columns = sorted(
    set(probability_columns_e1).intersection(
        probability_columns_e2
    )
)

mean_probability_difference = None
max_probability_difference = None

probability_comparison_status = "UNAVAILABLE"

print(
    "E1 probability columns:",
    len(probability_columns_e1)
)

print(
    "E2 probability columns:",
    len(probability_columns_e2)
)

print(
    "Common probability columns:",
    len(common_probability_columns)
)

if common_probability_columns:

    e1_probs = e1[
        common_probability_columns
    ].apply(
        pd.to_numeric,
        errors="coerce"
    ).to_numpy(dtype=float)

    e2_probs = e2[
        common_probability_columns
    ].apply(
        pd.to_numeric,
        errors="coerce"
    ).to_numpy(dtype=float)

    if not np.all(np.isfinite(e1_probs)):
        raise ValueError(
            "Invalid probability values in Experiment 1."
        )

    if not np.all(np.isfinite(e2_probs)):
        raise ValueError(
            "Invalid probability values in Experiment 2."
        )

    if (
        np.any(e1_probs < 0)
        or np.any(e1_probs > 1)
        or np.any(e2_probs < 0)
        or np.any(e2_probs > 1)
    ):
        raise ValueError(
            "Probability values must be between 0 and 1."
        )

    probability_difference = np.abs(
        e1_probs - e2_probs
    )

    mean_probability_difference = float(
        probability_difference.mean()
    )

    max_probability_difference = float(
        probability_difference.max()
    )

    probability_comparison_status = "COMPLETED"

    print(
        "Mean absolute probability difference:",
        f"{mean_probability_difference:.10f}"
    )

    print(
        "Maximum probability difference:",
        f"{max_probability_difference:.10f}"
    )

else:

    print(
        "Probability comparison unavailable."
    )

    print(
        "Reason: No common probability columns."
    )

    print(
        "This does not affect label/confidence comparison."
    )


# =====================================================
# 8. VALIDATE CORRECT PREDICTION FLAGS
# =====================================================

def convert_boolean_column(series, experiment_name):

    if pd.api.types.is_bool_dtype(series):
        return series.to_numpy(dtype=bool)

    normalized = (
        series.astype(str)
        .str.strip()
        .str.lower()
    )

    mapping = {
        "true": True,
        "1": True,
        "yes": True,
        "false": False,
        "0": False,
        "no": False
    }

    converted = normalized.map(mapping)

    if converted.isna().any():
        raise ValueError(
            f"Invalid correct_prediction values "
            f"in {experiment_name}."
        )

    return converted.to_numpy(dtype=bool)


e1_correct = convert_boolean_column(
    e1["correct_prediction"],
    "Experiment 1"
)

e2_correct = convert_boolean_column(
    e2["correct_prediction"],
    "Experiment 2"
)

# Independently verify correctness using ground truth.

e1_actual_correct = (
    e1["predicted_label"].astype(str).to_numpy()
    ==
    e1["dx"].astype(str).to_numpy()
)

e2_actual_correct = (
    e2["predicted_label"].astype(str).to_numpy()
    ==
    e2["dx"].astype(str).to_numpy()
)

if not np.array_equal(
    e1_correct,
    e1_actual_correct
):
    raise ValueError(
        "Experiment 1 correct_prediction flags "
        "do not match actual predictions."
    )

if not np.array_equal(
    e2_correct,
    e2_actual_correct
):
    raise ValueError(
        "Experiment 2 correct_prediction flags "
        "do not match actual predictions."
    )


# =====================================================
# 9. CREATE DETAILED COMPARISON
# =====================================================

comparison = pd.DataFrame({

    "image_id": e1["image_id"],

    "true_label": e1["dx"],

    "experiment_1_prediction":
        e1["predicted_label"],

    "experiment_2_prediction":
        e2["predicted_label"],

    "experiment_1_confidence":
        confidence_e1,

    "experiment_2_confidence":
        confidence_e2,

    "same_prediction":
        same_predictions,

    "confidence_difference":
        confidence_difference,

    "e1_correct":
        e1_correct,

    "e2_correct":
        e2_correct

})

comparison["both_correct"] = (
    comparison["e1_correct"]
    &
    comparison["e2_correct"]
)

comparison["both_wrong"] = (
    ~comparison["e1_correct"]
    &
    ~comparison["e2_correct"]
)

comparison["e1_only_correct"] = (
    comparison["e1_correct"]
    &
    ~comparison["e2_correct"]
)

comparison["e2_only_correct"] = (
    ~comparison["e1_correct"]
    &
    comparison["e2_correct"]
)


# =====================================================
# 10. SAVE PROBABILITY DIFFERENCES IF AVAILABLE
# =====================================================

if common_probability_columns:

    for i, col in enumerate(
        common_probability_columns
    ):

        comparison[
            f"e1_{col}"
        ] = e1_probs[:, i]

        comparison[
            f"e2_{col}"
        ] = e2_probs[:, i]

        comparison[
            f"difference_{col}"
        ] = probability_difference[:, i]


# =====================================================
# 11. SAVE DETAILED COMPARISON
# =====================================================

comparison_file = os.path.join(
    OUTPUT_DIR,
    "experiment_1_2_prediction_comparison.csv"
)

comparison.to_csv(
    comparison_file,
    index=False
)


# =====================================================
# 12. SAVE DIFFERENT PREDICTIONS
# =====================================================

different = comparison[
    ~comparison["same_prediction"]
].copy()

different_file = os.path.join(
    OUTPUT_DIR,
    "experiment_1_2_different_predictions.csv"
)

different.to_csv(
    different_file,
    index=False
)


# =====================================================
# 13. SUMMARY METRICS
# =====================================================

summary = {

    "experiment_1": E1_FILE,

    "experiment_2": E2_FILE,

    "total_test_images": int(total),

    "same_test_images": True,

    "same_ground_truth_labels": True,

    "identical_predictions": identical_count,

    "different_predictions": different_count,

    "identical_prediction_percentage":
        float(identical_percentage),

    "mean_confidence_difference":
        mean_confidence_difference,

    "max_confidence_difference":
        max_confidence_difference,

    "e1_probability_column_count":
        len(probability_columns_e1),

    "e2_probability_column_count":
        len(probability_columns_e2),

    "common_probability_column_count":
        len(common_probability_columns),

    "probability_comparison_status":
        probability_comparison_status,

    "mean_probability_difference":
        mean_probability_difference,

    "max_probability_difference":
        max_probability_difference,

    "both_correct": int(
        comparison["both_correct"].sum()
    ),

    "both_wrong": int(
        comparison["both_wrong"].sum()
    ),

    "experiment_1_only_correct": int(
        comparison["e1_only_correct"].sum()
    ),

    "experiment_2_only_correct": int(
        comparison["e2_only_correct"].sum()
    )

}


# =====================================================
# 14. SAVE SUMMARY JSON
# =====================================================

summary_file = os.path.join(
    OUTPUT_DIR,
    "experiment_1_2_comparison_summary.json"
)

with open(
    summary_file,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        summary,
        f,
        indent=4,
        allow_nan=False
    )


# =====================================================
# 15. FINAL OUTPUT
# =====================================================

print("\n========================================")
print("FINAL COMPARISON SUMMARY")
print("========================================")

for key, value in summary.items():

    print(f"{key}: {value}")

print("\n========================================")
print("GENERATED FILES")
print("========================================")

print(
    "1.",
    comparison_file
)

print(
    "2.",
    different_file
)

print(
    "3.",
    summary_file
)

print("\n========================================")
print("EXPERIMENT 1 vs 2 COMPARISON COMPLETED!")
print("========================================")
