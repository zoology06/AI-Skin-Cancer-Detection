
import pandas as pd
import numpy as np
from pathlib import Path

# =====================================================
# 1. LOAD PREDICTION FILES
# =====================================================

cnn_path = "reports/mobilenet_test_predictions.csv"
mobile_path = "reports/mobilenet_v2_tempered_test_predictions.csv"

cnn = pd.read_csv(cnn_path)
mobile = pd.read_csv(mobile_path)

# =====================================================
# 2. STANDARDIZE COLUMN NAMES
# =====================================================

cnn = cnn.rename(columns={
    "actual_class": "true_label",
    "predicted_class": "prediction_cnn"
})

mobile = mobile.rename(columns={
    "label": "true_label",
    "predicted_label": "prediction_mobile"
})

# =====================================================
# 3. CLASS LABEL MAPPING
# =====================================================

class_mapping = {
    0: "akiec",
    1: "bcc",
    2: "bkl",
    3: "df",
    4: "mel",
    5: "nv",
    6: "vasc"
}

def normalize_label(value):
    if pd.isna(value):
        return "missing"

    try:
        numeric_value = int(float(value))

        if numeric_value in class_mapping:
            return class_mapping[numeric_value]

    except (ValueError, TypeError):
        pass

    return str(value).strip().lower()


# Normalize labels in both files
for col in ["true_label", "prediction_cnn"]:
    cnn[col] = cnn[col].apply(normalize_label)

for col in ["true_label", "prediction_mobile"]:
    mobile[col] = mobile[col].apply(normalize_label)

# Probability columns
prob_cols = [
    "probability_akiec",
    "probability_bcc",
    "probability_bkl",
    "probability_df",
    "probability_mel",
    "probability_nv",
    "probability_vasc"
]

# =====================================================
# 4. CHECK REQUIRED COLUMNS
# =====================================================

required_cnn = [
    "image_id", "true_label", "prediction_cnn", "confidence"
] + prob_cols

required_mobile = [
    "image_id", "true_label", "prediction_mobile", "confidence"
] + prob_cols

for col in required_cnn:
    if col not in cnn.columns:
        raise ValueError(f"Missing CNN column: {col}")

for col in required_mobile:
    if col not in mobile.columns:
        raise ValueError(f"Missing MobileNet column: {col}")

# Convert confidence and probabilities to numeric
for col in ["confidence"] + prob_cols:
    cnn[col] = pd.to_numeric(cnn[col], errors="coerce")
    mobile[col] = pd.to_numeric(mobile[col], errors="coerce")

# =====================================================
# 5. DUPLICATE ID CHECK
# =====================================================

print("\n========== DUPLICATE CHECK ==========")

print("CNN duplicate IDs:", cnn["image_id"].duplicated().sum())
print("MobileNet duplicate IDs:", mobile["image_id"].duplicated().sum())

if cnn["image_id"].duplicated().any() or mobile["image_id"].duplicated().any():
    raise ValueError("Duplicate image IDs found. Resolve before comparison.")

# =====================================================
# 6. MERGE BY IMAGE ID
# =====================================================

merged = cnn.merge(
    mobile,
    on="image_id",
    how="outer",
    suffixes=("_cnn", "_mobile"),
    indicator=True,
    validate="one_to_one"
)

print("\n========== IMAGE ID CHECK ==========")

print("CNN rows:", len(cnn))
print("MobileNet rows:", len(mobile))
print("Merged rows:", len(merged))
print("Both matched:", (merged["_merge"] == "both").sum())
print("CNN only:", (merged["_merge"] == "left_only").sum())
print("MobileNet only:", (merged["_merge"] == "right_only").sum())

matched = merged[merged["_merge"] == "both"].copy()

if len(matched) == 0:
    raise ValueError("No matching image IDs found.")

# =====================================================
# 7. GROUND TRUTH COMPARISON
# =====================================================

label_match = (
    matched["true_label_cnn"] == matched["true_label_mobile"]
)

print("\n========== GROUND TRUTH CHECK ==========")

print("Matching labels:", label_match.sum())
print("Different labels:", (~label_match).sum())

# =====================================================
# 8. PREDICTION COMPARISON
# =====================================================

prediction_match = (
    matched["prediction_cnn"] == matched["prediction_mobile"]
)

print("\n========== PREDICTION COMPARISON ==========")

print("Identical predictions:", prediction_match.sum())
print("Different predictions:", (~prediction_match).sum())

# =====================================================
# 9. CONFIDENCE COMPARISON
# =====================================================

confidence_diff = np.abs(
    matched["confidence_cnn"].to_numpy()
    - matched["confidence_mobile"].to_numpy()
)

print("\n========== CONFIDENCE COMPARISON ==========")

print("Mean absolute difference:", np.nanmean(confidence_diff))
print("Maximum absolute difference:", np.nanmax(confidence_diff))

print(
    "Exactly identical confidence:",
    np.isclose(
        matched["confidence_cnn"],
        matched["confidence_mobile"],
        atol=1e-10,
        rtol=0,
        equal_nan=False
    ).sum()
)

# =====================================================
# 10. PROBABILITY COMPARISON
# =====================================================

print("\n========== PROBABILITY COMPARISON ==========")

for col in prob_cols:

    diff = np.abs(
        matched[f"{col}_cnn"].to_numpy()
        - matched[f"{col}_mobile"].to_numpy()
    )

    print(
        f"{col}: mean difference = "
        f"{np.nanmean(diff):.10f}"
    )

# =====================================================
# 11. CLASS DISTRIBUTION
# =====================================================

print("\n========== CLASS DISTRIBUTION ==========")

print("\nCNN:")
print(matched["true_label_cnn"].value_counts().sort_index())

print("\nExperiment 2:")
print(matched["true_label_mobile"].value_counts().sort_index())

# =====================================================
# 12. LABEL MISMATCH DIAGNOSTIC
# =====================================================

print("\n========== LABEL MISMATCH DIAGNOSTIC ==========")

print("\nFirst 20 mismatched images:")

mismatch = matched[~label_match]

if len(mismatch) > 0:

    print(
        mismatch[
            [
                "image_id",
                "true_label_cnn",
                "true_label_mobile",
                "prediction_cnn",
                "prediction_mobile"
            ]
        ].head(20).to_string(index=False)
    )

else:
    print("No ground-truth label mismatches found.")

# =====================================================
# 13. SAVE COMPARISON REPORT
# =====================================================

output_dir = Path("reports")
output_dir.mkdir(parents=True, exist_ok=True)

matched.to_csv(
    output_dir / "cnn_vs_tempered_comparison.csv",
    index=False
)

mismatch.to_csv(
    output_dir / "ground_truth_mismatches.csv",
    index=False
)

# =====================================================
# 14. FINAL SUMMARY
# =====================================================

print("\n========== FINAL VERIFICATION SUMMARY ==========")

print("Total matched images:", len(matched))
print("Ground-truth matches:", label_match.sum())
print("Ground-truth mismatches:", (~label_match).sum())
print("Identical predictions:", prediction_match.sum())
print("Different predictions:", (~prediction_match).sum())

if len(matched) == 1502 and label_match.all():
    print("\nSUCCESS: All 1502 image IDs and ground-truth labels match.")

else:
    print("\nWARNING: Verification is incomplete. Check the mismatches.")

print("\nReports saved:")
print("reports/cnn_vs_tempered_comparison.csv")
print("reports/ground_truth_mismatches.csv")
