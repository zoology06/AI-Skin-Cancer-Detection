
# AI Skin Cancer Detection

An end-to-end deep learning research project for classifying dermoscopic skin lesion images into seven categories using the HAM10000 dataset.

This project investigates six different training approaches to understand how class weighting, loss functions, and sampling strategies affect skin lesion classification performance.

> **Disclaimer:** This is an educational and research project, not a clinically validated diagnostic tool. It cannot replace professional dermatological examination or medical advice.

---

## 1. About the Project

Skin lesions can have different visual characteristics, making their classification a challenging task. Deep learning provides an opportunity to investigate image patterns and develop computer-assisted classification systems.

This project uses Convolutional Neural Networks (CNNs) and transfer learning to classify dermoscopic images into seven skin lesion categories.

### Project Objectives

1. Load and preprocess dermoscopic images from HAM10000.
2. Prepare training, validation, and test datasets.
3. Train and evaluate six deep learning experiments.
4. Investigate the impact of class imbalance.
5. Compare models using multiple evaluation metrics.
6. Analyze class-wise performance, particularly melanoma classification.
7. Explore model behavior using Grad-CAM visualizations.

## 2. Dataset

**Dataset:** HAM10000 – Human Against Machine with 10,000 training images.

HAM10000 is a publicly available collection of dermoscopic images used for academic research in skin lesion classification.

The dataset contains seven categories:

| Label | Skin Lesion Category |
|---|---|
| AKIEC | Actinic Keratoses and Intraepithelial Carcinoma |
| BCC | Basal Cell Carcinoma |
| BKL | Benign Keratosis-like Lesions |
| DF | Dermatofibroma |
| MEL | Melanoma |
| NV | Melanocytic Nevi |
| VASC | Vascular Lesions |

**Important:** Dataset images are not included in this GitHub repository. Download HAM10000 separately and place the files in the following structure.

### Expected Dataset Structure

```text
data/
└── raw/
    ├── HAM10000_metadata.csv
    ├── HAM10000_images_part_1/
    └── HAM10000_images_part_2/
```

The metadata CSV contains image information and corresponding class labels.

## 3. Experimental Approaches

Six different training approaches were implemented and evaluated.

| Experiment | Model / Training Strategy |
|---|---|
| 1 | Custom CNN Baseline |
| 2 | MobileNetV2 with Tempered Class Weights |
| 3 | MobileNetV2 with Focal Loss |
| 4 | MobileNetV2 with Class-Balanced Focal Loss |
| 5 | MobileNetV2 with Balanced Sampling |
| 6 | MobileNetV2 with Square-Root Balanced Sampling |

### Why Multiple Experiments?

HAM10000 contains an unequal distribution of images across its seven classes. This is known as **class imbalance**.

Different approaches were investigated to understand how training strategies affect classification performance.

- **Class Weights:** Increase the contribution of underrepresented classes during training.
- **Focal Loss:** Places greater emphasis on difficult-to-classify examples.
- **Class-Balanced Focal Loss:** Combines class balancing with focal loss.
- **Balanced Sampling:** Samples classes with equal probability during training.
- **Square-Root Balanced Sampling:** Uses square-root inverse-frequency sampling as a less aggressive alternative to fully balanced sampling.

## 4. Experimental Results and Evaluation

All six experiments were evaluated using the same test set of **1,502 images**.

### 4.1 Overall Performance Comparison

| Experiment | Accuracy | Macro F1 | Weighted F1 | Balanced Accuracy |
|---|---:|---:|---:|---:|
| Original CNN | 48.67% | 0.2434 | 0.5165 | 32.23% |
| Tempered Class Weights | **74.77%** | **0.5477** | **0.7440** | 53.29% |
| Focal Loss | 68.24% | 0.5016 | 0.7039 | 51.64% |
| Class-Balanced Focal | 72.97% | 0.5380 | 0.7332 | 54.51% |
| Balanced Sampling | 65.65% | 0.5151 | 0.6853 | **58.34%** |
| Square-Root Balanced Sampling | 60.25% | 0.4985 | 0.6414 | 56.18% |

### 4.2 Visual Performance Comparison

The following figures visualize the performance of all six experiments across four evaluation metrics.

**Individual Metric Comparison**

![Individual Metric Comparison](assets/results/all_experiments_metric_comparison.png)

**Combined Performance Comparison**

![Combined Performance Comparison](assets/results/all_experiments_combined_comparison.png)

Both figures were generated from the evaluation results using the same 1,502-image test set.

### 4.3 Primary Benchmark Model

**MobileNetV2 – Experiment 2: Tempered Class Weights**

Model file:

`models/mobilenet_v2_tempered_final.keras`

| Evaluation Metric | Result |
|---|---:|
| Accuracy | **74.77%** |
| Macro F1-score | 0.5477 |
| Weighted F1-score | 0.7440 |
| Balanced Accuracy | 53.29% |
| Correct Predictions | 1,123 |
| Incorrect Predictions | 379 |

Experiment 2 achieved the highest Accuracy, Macro F1 and Weighted F1 among the six experiments.

### 4.4 Secondary Research Candidate

**Experiment 5 – MobileNetV2 with Balanced Sampling**

Model file:

`models/mobilenet_v5_balanced_final.keras`

It achieved the highest Balanced Accuracy of **58.34%**, indicating the highest average recall across the seven classes among the evaluated experiments.

This highlights the difference between optimizing overall prediction performance and improving performance across underrepresented classes.

### 4.5 Class-Wise Sensitivity

| Class | Exp 1 | Exp 2 | Exp 3 | Exp 4 | Exp 5 | Exp 6 |
|---|---:|---:|---:|---:|---:|---:|
| AKIEC | 1.92% | 34.62% | 34.62% | 32.69% | **48.08%** | 38.46% |
| BCC | 49.30% | 53.52% | 56.34% | 54.93% | **63.38%** | 60.56% |
| BKL | 5.39% | 40.72% | **60.48%** | 38.32% | 38.92% | 56.29% |
| DF | 0.00% | 45.00% | 30.00% | **55.00%** | **55.00%** | 45.00% |
| MEL | 76.05% | 47.90% | 46.11% | 52.69% | **59.28%** | **59.28%** |
| NV | 54.88% | **89.34%** | 76.79% | 86.06% | 72.31% | 62.25% |
| VASC | 38.10% | 61.90% | 57.14% | 61.90% | **71.43%** | **71.43%** |

### 4.6 Melanoma Performance Analysis

Melanoma classification requires particular attention because false-negative predictions may be especially concerning in a medical research context.

| Experiment | Sensitivity | Precision | F1-score |
|---|---:|---:|---:|
| Original CNN | 76.05% | 20.58% | 0.324 |
| Tempered Class Weights | 47.90% | 40.82% | **0.441** |
| Focal Loss | 46.11% | 31.69% | 0.376 |
| Class-Balanced Focal | 52.69% | 35.48% | 0.424 |
| Balanced Sampling | **59.28%** | 28.95% | 0.389 |
| Square-Root Sampling | **59.28%** | 26.83% | 0.369 |

Experiment 5 achieved the highest melanoma sensitivity among the MobileNetV2 experiments. However, its melanoma precision was lower than Experiment 2.

The results demonstrate that improvements in one metric do not necessarily translate into improvements in every other metric.

**None of these experiments is sufficiently validated for clinical melanoma screening.**

### 4.7 Detailed Evaluation Report

For additional experiment configurations, class-wise metrics and evaluation details, see:

**[FINAL_MODEL_EVALUATION.md](FINAL_MODEL_EVALUATION.md)**

### 4.8 Understanding the Evaluation Metrics

- **Accuracy:** Percentage of total predictions that were correct.
- **Precision:** Proportion of predicted class samples that were actually correct.
- **Recall / Sensitivity:** Proportion of actual class samples correctly identified.
- **F1-score:** Harmonic mean of precision and recall.
- **Macro F1-score:** Average F1-score across all seven classes, giving each class equal importance.
- **Weighted F1-score:** Average F1-score weighted by the number of samples in each class.
- **Balanced Accuracy:** Average recall across all classes.

A high overall accuracy does not necessarily mean that every skin lesion category is classified equally well. Therefore, class-wise metrics are important when evaluating imbalanced medical image datasets.

## 5. Prediction Comparison and Verification

The prediction comparison analysis compares the Original CNN and MobileNetV2 Experiment 2 using matching image IDs.

The comparison covered 1,502 matching test images.

| Comparison | Images |
|---|---:|
| Both Models Correct | 628 |
| Only Original CNN Correct | 103 |
| Only MobileNetV2 Correct | 495 |
| Both Models Wrong | 276 |
| Same Predicted Labels | 744 |
| Different Predicted Labels | 758 |

These results demonstrate that the two models produce different predictions on the same test images.

Experiment 2 achieved better overall accuracy on this test set. This comparison does not establish independent clinical validation.

## 6. Grad-CAM Explainability

Grad-CAM (Gradient-weighted Class Activation Mapping) was used to visualize image regions that influenced model predictions.

The project includes:

- Grad-CAM heatmaps.
- Original dermoscopic images.
- Heatmap overlays.
- Selected class-wise visualization examples.

These visualizations provide an exploratory way to inspect model behavior.

**Important:** Grad-CAM highlights regions influencing a model prediction. It does not prove that the model is focusing on medically correct features or that its prediction is clinically reliable.

## 7. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| TensorFlow / Keras | Deep learning and model training |
| MobileNetV2 | Transfer learning architecture |
| NumPy | Numerical operations |
| Pandas | Dataset and CSV processing |
| Scikit-learn | Evaluation metrics |
| Matplotlib | Data visualization |
| Seaborn | Confusion matrix visualization |
| Pillow / OpenCV | Image processing |

## 8. Project Structure

```text
AI-Skin-Cancer-Detection/
│
├── assets/
│   ├── diagrams/
│   ├── screenshots/
│   └── results/
│       ├── gradcam/
│       ├── all_experiments_comparison.csv
│       ├── all_experiments_metric_comparison.png
│       └── all_experiments_combined_comparison.png
│
├── data/
│   ├── raw/
│   └── splits/
│
├── models/
│   ├── best_model.keras
│   ├── mobilenet_v2_tempered_final.keras
│   ├── mobilenet_v3_focal_final.keras
│   ├── mobilenet_v4_cb_focal_final.keras
│   ├── mobilenet_v5_balanced_final.keras
│   ├── mobilenet_v6_sqrt_balanced_final.keras
│   └── class_names.json
│
├── notebooks/
│
├── reports/
│   ├── experiment metrics
│   ├── confusion matrices
│   ├── classification reports
│   └── model_prediction_comparison.csv
│
├── src/
│   ├── analyze_dataset.py
│   ├── split_dataset.py
│   ├── train_model.py
│   ├── train_mobilenet.py
│   ├── train_mobilenet_focal.py
│   ├── train_mobilenet_cb_focal.py
│   ├── train_mobilenet_v5_balanced.py
│   ├── train_mobilenet_v6.py
│   ├── evaluate_model.py
│   ├── compare_all_experiments.py
│   ├── gradcam.py
│   └── gradcam_comparison.py
│
├── FINAL_MODEL_EVALUATION.md
├── requirements.txt
├── .gitignore
└── README.md
```

*Note: The actual repository may contain additional scripts, reports and model files. Some dataset and model artifacts are excluded from GitHub.*

## 9. Getting Started

Follow these steps to run the project on your computer.

### Step 1: Clone the Repository

```bash
git clone https://github.com/zoology06/AI-Skin-Cancer-Detection.git
```

Move into the project directory:

```bash
cd AI-Skin-Cancer-Detection
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Download the Dataset

Download the HAM10000 dataset separately, extract the image folders and metadata CSV, and place them inside `data/raw/` using the structure described in Section 2.

### Step 5: Prepare the Dataset

```bash
python src/split_dataset.py
```

This creates the training, validation and test CSV files.

### Step 6: Train a Model

For example, to train the original CNN baseline:

```bash
python src/train_model.py
```

Other experiment scripts are available in the `src/` directory. Use the corresponding script to train a particular experiment.

### Step 7: Evaluate a Trained Model

For the original CNN baseline:

```bash
python src/evaluate_model.py
```

Each experiment also has its own evaluation script where available.

**Tip:** You do not need to train every model just to explore the existing project. Training requires the dataset and can take time depending on your computer.

## 10. Limitations

- The models are trained using the HAM10000 dataset.
- The dataset contains class imbalance.
- Classification performance varies across lesion categories.
- Performance may vary on images from different devices or populations.
- The models have not been clinically validated.
- Grad-CAM visualizations do not establish clinical explainability.
- Predictions must not be used to make medical decisions.

The models were evaluated on a test set from the same dataset. Independent external validation is required to assess generalization to other datasets and clinical settings.

If you notice a changing, unusual or concerning skin lesion, consult a qualified dermatologist.

## 11. Future Improvements

- Extend Grad-CAM analysis across more test samples.
- Improve minority-class classification.
- Investigate approaches to reduce melanoma false negatives.
- Develop an interactive image-upload and prediction interface.
- Test the models on independent skin lesion datasets.
- Improve generalization to images from different sources.
- Explore lightweight deployment options.

## 12. Author

**Subha**

GitHub: [@zoology06](https://github.com/zoology06)

---

**Project Status:** Research and Development

**Disclaimer:** This project is intended only for educational and research purposes. It is not a substitute for professional medical advice, diagnosis or treatment.
