# AI Skin Cancer Detection

An end-to-end deep learning project that explores the classification of skin lesion images into seven categories using the HAM10000 dataset.

This project compares six different deep learning approaches to understand how model architectures, loss functions, and sampling strategies affect skin lesion classification.

> **Note:** This is an educational and research project, not a clinically validated diagnostic tool. It cannot replace a dermatologist's examination.

---

## 1. About the Project

Skin lesions can have different appearances, and distinguishing between them can be challenging. Deep learning can help researchers explore patterns in medical images and develop computer-assisted classification systems.

In this project, convolutional neural networks (CNNs) are trained to recognize patterns in dermoscopic skin lesion images and classify them into seven categories.

### What does this project do?

1. Loads skin lesion images from the HAM10000 dataset.
2. Prepares and processes images for deep learning.
3. Trains different CNN-based models.
4. Evaluates the trained models using a separate test dataset.
5. Compares their performance using accuracy, precision, recall, F1-score, and confusion matrices.

## 2. Dataset

**Dataset:** HAM10000 (Human Against Machine with 10,000 training images)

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

**Important:** The dataset images are not included in this GitHub repository. You need to download the dataset separately and place the files in the correct folders before running the project.

### Expected Dataset Structure

```text
data/
└── raw/
    ├── HAM10000_metadata.csv
    ├── HAM10000_images_part_1/
    └── HAM10000_images_part_2/
```

The metadata CSV contains image information and their corresponding class labels.

## 3. Experiments

Six different training approaches were implemented and evaluated.

| Experiment | Approach |
|---|---|
| 1 | Custom CNN Baseline |
| 2 | MobileNetV2 with Tempered Class Weights |
| 3 | MobileNetV2 with Focal Loss |
| 4 | MobileNetV2 with Class-Balanced Focal Loss |
| 5 | MobileNetV2 with Balanced Sampling |
| 6 | MobileNetV2 with Square-Root Balanced Sampling |

### Why were different experiments performed?

HAM10000 contains an unequal number of images across its seven classes. Some categories have many more images than others.

This is known as **class imbalance**.

To investigate this problem, different training strategies were tested:

- **Class Weights:** Give more importance to underrepresented classes during training.
- **Focal Loss:** Focus more on difficult-to-classify examples.
- **Class-Balanced Focal Loss:** Combines class balancing with focal loss.
- **Balanced Sampling:** Samples classes more evenly during training.
- **Square-Root Balanced Sampling:** Uses a less aggressive sampling strategy than fully balanced sampling.

## 4. Final Model Evaluation

All six experiments were evaluated using the same test set of 1,502 images.

### Overall Performance Comparison

| Experiment | Accuracy | Macro F1 | Weighted F1 | Balanced Accuracy |
|---|---:|---:|---:|---:|
| Original CNN | 48.67% | 0.2434 | 0.5165 | 32.23% |
| Tempered Class Weights | **74.77%** | **0.5477** | **0.7440** | 53.29% |
| Focal Loss | 68.24% | 0.5016 | 0.7039 | 51.64% |
| Class-Balanced Focal | 72.97% | 0.5380 | 0.7332 | 54.51% |
| Balanced Sampling | 65.65% | 0.5151 | 0.6853 | **58.34%** |
| Square-Root Sampling | 60.25% | 0.4985 | 0.6414 | 56.18% |

### Primary Benchmark Model

**MobileNetV2 – Experiment 2: Tempered Class Weights**

Model file:

`models/mobilenet_v2_tempered_final.keras`

| Evaluation Metric | Result |
|---|---:|
| Accuracy | **74.77%** |
| Macro F1-score | 0.5477 |
| Weighted F1-score | 0.7440 |
| Balanced Accuracy | 53.29% |
| Correct predictions | 1,123 |
| Incorrect predictions | 379 |

Experiment 2 achieved the highest accuracy, Macro F1 and Weighted F1 among the six experiments.

### Secondary Research Candidate

**Experiment 5 – MobileNetV2 with Balanced Sampling**

Model file:

`models/mobilenet_v5_balanced_final.keras`

It achieved the highest balanced accuracy of 58.34%, indicating better average sensitivity across the seven classes than the other experiments.

### Class-Wise Sensitivity

| Class | Exp 1 | Exp 2 | Exp 3 | Exp 4 | Exp 5 | Exp 6 |
|---|---:|---:|---:|---:|---:|---:|
| AKIEC | 1.92% | 34.62% | 34.62% | 32.69% | **48.08%** | 38.46% |
| BCC | 49.30% | 53.52% | 56.34% | 54.93% | **63.38%** | 60.56% |
| BKL | 5.39% | 40.72% | **60.48%** | 38.32% | 38.92% | 56.29% |
| DF | 0.00% | 45.00% | 30.00% | **55.00%** | **55.00%** | 45.00% |
| MEL | 76.05% | 47.90% | 46.11% | 52.69% | **59.28%** | **59.28%** |
| NV | 54.88% | **89.34%** | 76.79% | 86.06% | 72.31% | 62.25% |
| VASC | 38.10% | 61.90% | 57.14% | 61.90% | **71.43%** | **71.43%** |

### Melanoma Performance

Melanoma detection requires particular attention.

| Experiment | Sensitivity | Precision | F1-score |
|---|---:|---:|---:|
| Original CNN | 76.05% | 20.58% | 0.324 |
| Tempered Class Weights | 47.90% | 40.82% | **0.441** |
| Focal Loss | 46.11% | 31.69% | 0.376 |
| Class-Balanced Focal | 52.69% | 35.48% | 0.424 |
| Balanced Sampling | **59.28%** | 28.95% | 0.389 |
| Square-Root Sampling | **59.28%** | 26.83% | 0.369 |

Experiment 5 achieved the highest melanoma sensitivity among the MobileNetV2 experiments. However, its melanoma precision was lower than Experiment 2.

None of the experiments is sufficiently validated for clinical melanoma screening.

### Detailed Evaluation Report

For the complete experiment configurations, class-wise metrics, model comparison and limitations, see:

**[FINAL_MODEL_EVALUATION.md](FINAL_MODEL_EVALUATION.md)**

### Understanding the Metrics

- **Accuracy:** Percentage of total predictions that were correct.
- **Precision:** How many predictions for a class were actually correct.
- **Recall / Sensitivity:** How many actual images of a class were correctly identified.
- **F1-score:** Balance between precision and recall.
- **Macro F1-score:** Average F1-score across all seven classes, giving each class equal importance.
- **Weighted F1-score:** Average F1-score that accounts for the number of images in each class.
- **Balanced Accuracy:** Average recall across all classes.

A high overall accuracy does not necessarily mean that every skin lesion category is classified equally well. Therefore, class-wise metrics are also important.

## 5. Technologies Used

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

## 6. Project Structure

```text
AI-Skin-Cancer-Detection/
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
│   ├── confusion matrices
│   ├── classification reports
│   ├── experiment metrics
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
│   └── compare_predictions.py
│
├── FINAL_MODEL_EVALUATION.md
├── requirements.txt
├── .gitignore
└── README.md
```

*Note: The actual repository may contain additional scripts, reports and model files. Some dataset and model artifacts are excluded from GitHub.*

## 7. Getting Started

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

Download the HAM10000 dataset separately, extract the image folders and metadata CSV, and place them inside `data/raw/` using the structure described above.

### Step 5: Prepare the Dataset

```bash
python src/split_dataset.py
```

This creates the training, validation, and test CSV files.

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

## 8. Prediction Comparison and Verification

The prediction comparison script compares the Original CNN and MobileNetV2 Experiment 2 using matching image IDs.

The comparison covered 1,502 matching test images.

| Comparison | Images |
|---|---:|
| Both models correct | 628 |
| Only Original CNN correct | 103 |
| Only MobileNetV2 correct | 495 |
| Both models wrong | 276 |
| Same predicted labels | 744 |
| Different predicted labels | 758 |

This comparison demonstrates that the two models produce different predictions on the same test images.

The results support the better overall accuracy of Experiment 2 on this test set. They do not establish independent clinical validation.

## 9. Can You Test Your Own Skin Images?

The current project is trained and evaluated using dermoscopic images from HAM10000.

A prediction interface for uploading arbitrary personal skin photographs has not yet been implemented.

Ordinary mobile-phone photographs can differ significantly from dermoscopic images in lighting, magnification, background, and image quality. Therefore, the existing model should not be assumed to work reliably on ordinary skin photographs.

A future version could include an image-upload interface and a carefully evaluated prediction pipeline. Any such feature would remain a research demonstration, not a medical diagnosis.

## 10. Limitations

- The model is trained on the HAM10000 dataset.
- The dataset has class imbalance.
- Performance varies between different lesion classes.
- Performance may vary on images from different devices or populations.
- The model has not been clinically validated.
- Predictions must not be used to make medical decisions.

If you notice a changing, unusual, or concerning skin lesion, consult a qualified dermatologist.

## 11. Future Improvements

- Improve minority-class classification.
- Add Grad-CAM for model explainability.
- Develop an interactive image-upload and prediction interface.
- Test the model on independent skin lesion datasets.
- Improve generalization to images from different sources.
- Explore lightweight deployment options.

## 12. Author

**Subha**

GitHub: [@zoology06](https://github.com/zoology06)

---

**Project Status:** Research and Development

**Disclaimer:** This project is intended only for educational and research purposes. It is not a substitute for professional medical advice, diagnosis, or treatment.
