
from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
REPORT_DIR = BASE_DIR / "reports"
OUTPUT_DIR = BASE_DIR / "assets" / "results"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. EXPERIMENT FILES
# --------------------------------------------------

EXPERIMENTS = {
    "Original CNN": "mobilenet_metrics.json",
    "Tempered Class Weights": "mobilenet_v2_tempered_metrics.json",
    "Focal Loss": "mobilenet_v3_focal_metrics.json",
    "Class-Balanced Focal": "mobilenet_v4_cb_focal_metrics.json",
    "Balanced Sampling": "mobilenet_v5_balanced_metrics.json",
    "Sqrt-Balanced Sampling": "mobilenet_v6_sqrt_balanced_metrics.json",
}


# --------------------------------------------------
# 3. METRIC KEYS
# --------------------------------------------------

METRICS = {
    "Accuracy": "test_accuracy",
    "Macro F1": "macro_f1",
    "Weighted F1": "weighted_f1",
    "Balanced Accuracy": "balanced_accuracy",
}


# --------------------------------------------------
# 4. LOAD AND VALIDATE JSON FILES
# --------------------------------------------------

results = []

print("\nLoading experiment results...\n")

for experiment_name, filename in EXPERIMENTS.items():

    file_path = REPORT_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(
            f"Missing file: {file_path}"
        )

    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    row = {
        "Experiment": experiment_name
    }

    for metric_name, json_key in METRICS.items():

        if json_key not in data:
            raise KeyError(
                f"'{json_key}' not found in {filename}"
            )

        row[metric_name] = data[json_key] * 100

    results.append(row)

    print(f"Loaded: {filename}")


# --------------------------------------------------
# 5. CREATE COMPARISON DATAFRAME
# --------------------------------------------------

df = pd.DataFrame(results)

df = df.set_index("Experiment")

print("\n" + "=" * 75)
print("ALL EXPERIMENTS PERFORMANCE COMPARISON")
print("=" * 75)

print(df.round(2).to_string())

print("\nAll six experiment files loaded successfully.")


# --------------------------------------------------
# 6. SAVE COMPARISON CSV
# --------------------------------------------------

csv_path = OUTPUT_DIR / "all_experiments_comparison.csv"

df.round(4).to_csv(csv_path)

print(f"\nCSV saved: {csv_path}")


# --------------------------------------------------
# 7. INDIVIDUAL METRIC COMPARISON CHARTS
# --------------------------------------------------

fig, axes = plt.subplots(
    2, 2,
    figsize=(16, 11)
)

axes = axes.flatten()

for ax, metric in zip(axes, METRICS.keys()):

    values = df[metric]

    bars = ax.bar(
        df.index,
        values
    )

    ax.set_title(
        f"{metric} Comparison",
        fontsize=13,
        fontweight="bold"
    )

    ax.set_ylabel("Score (%)")

    ax.set_ylim(0, 100)

    ax.tick_params(
        axis="x",
        rotation=25
    )

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.4
    )

    for bar, value in zip(bars, values):

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"{value:.2f}%",
            ha="center",
            va="bottom",
            fontsize=8
        )

fig.suptitle(
    "Performance Comparison of Six Skin Lesion Classification Experiments",
    fontsize=15,
    fontweight="bold"
)

plt.tight_layout(rect=[0, 0, 1, 0.95])

individual_chart_path = (
    OUTPUT_DIR / "all_experiments_metric_comparison.png"
)

plt.savefig(
    individual_chart_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(f"Individual metric charts saved: {individual_chart_path}")


# --------------------------------------------------
# 8. COMBINED PERFORMANCE COMPARISON
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(16, 8))

x = np.arange(len(df.index))

number_of_metrics = len(METRICS)

bar_width = 0.18

for i, metric in enumerate(METRICS.keys()):

    offset = (
        i - (number_of_metrics - 1) / 2
    ) * bar_width

    bars = ax.bar(
        x + offset,
        df[metric],
        width=bar_width,
        label=metric
    )

    for bar, value in zip(bars, df[metric]):

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.8,
            f"{value:.1f}",
            ha="center",
            va="bottom",
            fontsize=7,
            rotation=90
        )

ax.set_title(
    "Overall Performance Comparison of Six Experiments",
    fontsize=15,
    fontweight="bold"
)

ax.set_ylabel("Score (%)")

ax.set_xlabel("Experiments")

ax.set_xticks(x)

ax.set_xticklabels(
    df.index,
    rotation=20,
    ha="right"
)

ax.set_ylim(0, 100)

ax.legend()

ax.grid(
    axis="y",
    linestyle="--",
    alpha=0.4
)

plt.tight_layout()

combined_chart_path = (
    OUTPUT_DIR / "all_experiments_combined_comparison.png"
)

plt.savefig(
    combined_chart_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(f"Combined chart saved: {combined_chart_path}")


# --------------------------------------------------
# 9. BEST EXPERIMENT FOR EACH METRIC
# --------------------------------------------------

print("\n" + "=" * 75)
print("BEST EXPERIMENT FOR EACH METRIC")
print("=" * 75)

for metric in METRICS.keys():

    best_experiment = df[metric].idxmax()

    best_score = df[metric].max()

    print(
        f"{metric}: {best_experiment} "
        f"({best_score:.2f}%)"
    )


# --------------------------------------------------
# 10. FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 75)
print("COMPARISON COMPLETED SUCCESSFULLY")
print("=" * 75)

print(f"Experiments compared: {len(df)}")
print(f"Test images per experiment: 1502")

print("\nGenerated files:")

print(f"1. {csv_path}")
print(f"2. {individual_chart_path}")
print(f"3. {combined_chart_path}")

print("\nDone!")
