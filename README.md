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

| Label | Skin Lesion Category          |
| ----- | ----------------------------- |
| AKIEC | Actinic Keratoses             |
| BCC   | Basal Cell Carcinoma          |
| BKL   | Benign Keratosis-like Lesions |
| DF    | Dermatofibroma                |
| MEL   | Melanoma                      |
| NV    | Melanocytic Nevi              |
| VASC  | Vascular Lesions              |

**Important:** The dataset images are not included in this GitHub repository. You need to download the dataset separately and place the files in the correct folders before running the project.

### Expected Dataset Structure

After downloading and extracting HAM10000, arrange the files like this:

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

| Experiment | Approach                                       |
| ---------- | ---------------------------------------------- |
| 1          | Custom CNN Baseline                            |
| 2          | MobileNetV2 with Tempered Class Weights        |
| 3          | MobileNetV2 with Focal Loss                    |
| 4          | MobileNetV2 with Class-Balanced Focal Loss     |
| 5          | MobileNetV2 with Balanced Sampling             |
| 6          | MobileNetV2 with Square-Root Balanced Sampling |

### Why were different experiments performed?

HAM10000 contains an unequal number of images across its seven classes. Some categories have many more images than others.

This is known as **class imbalance**.

To investigate this problem, different training strategies were tested:

- **Class Weights:** Give more importance to underrepresented classes during training.
- **Focal Loss:** Focus more on difficult-to-classify examples.
- **Class-Balanced Focal Loss:** Combines class balancing with focal loss.
- **Balanced Sampling:** Samples classes more evenly during training.
- **Square-Root Balanced Sampling:** Uses a less aggressive sampling strategy than fully balanced sampling.

## 4. Best Reported Results

Among the six experiments, Experiment 2 currently has the best reported overall performance.

**Best reported model: MobileNetV2 – Experiment 2**

| Evaluation Metric | Result |
| ----------------- | -----: |
| Accuracy          | 74.77% |
| Macro F1-score    | 0.5477 |
| Weighted F1-score | 0.7440 |
| Balanced Accuracy | 0.5329 |

All six experiments were evaluated using the same 1,502-image test set.

### Understanding the Metrics

- **Accuracy:** Percentage of total predictions that were correct.
- **Precision:** How many predictions for a class were actually correct.
- **Recall:** How many actual images of a class were correctly identified.
- **F1-score:** Balance between precision and recall.
- **Macro F1-score:** Average F1-score across all seven classes, giving each class equal importance.
- **Weighted F1-score:** Average F1-score that accounts for the number of images in each class.
- **Balanced Accuracy:** Average recall across all classes.

A high overall accuracy does not necessarily mean that every skin lesion category is classified equally well. Therefore, class-wise metrics are also important.

## 5. Technologies Used

| Technology         | Purpose                          |
| ------------------ | -------------------------------- |
| Python             | Main programming language        |
| TensorFlow / Keras | Deep learning and model training |
| MobileNetV2        | Transfer learning architecture   |
| NumPy              | Numerical operations             |
| Pandas             | Dataset and CSV processing       |
| Scikit-learn       | Evaluation metrics               |
| Matplotlib         | Data visualization               |
| Seaborn            | Confusion matrix visualization   |
| Pillow / OpenCV    | Image processing                 |

## 6. Project Structure

```text
AI-Skin-Cancer-Detection/
│
├── data/
│   ├── raw/
│   │   ├── HAM10000_metadata.csv
│   │   ├── HAM10000_images_part_1/
│   │   └── HAM10000_images_part_2/
│   │
│   └── splits/
│       ├── train.csv
│       ├── validation.csv
│       └── test.csv
│
├── models/
│   ├── best_model.keras
│   ├── final_model.keras
│   └── class_names.json
│
├── notebooks/
│
├── reports/
│   ├── confusion_matrix.png
│   ├── classification_report.txt
│   └── experiment evaluation files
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
│   └── other verification scripts
│
├── requirements.txt
├── .gitignore
└── README.md
```

*Note: Some model and report filenames may vary depending on the experiment.*

## 7. Getting Started

Follow these steps to run the project on your computer.

### Step 1: Clone the Repository

Open your terminal and run:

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

The dataset splitting script is:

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

## 8. Reproducibility and Verification

The saved Experiment 2 model was evaluated again using the test images.

The verification process reported:

- 1,502 matching image IDs.
- 1,502 identical predicted labels.
- No different predicted labels.
- Matching probability arrays within the reported numerical precision.
- No ground-truth label mismatches.

This check supports reproducibility of the saved model's predictions on the same test set. It does not establish independent clinical validation.

## 9. Can You Test Your Own Skin Images?

The current project is trained and evaluated using dermoscopic images from HAM10000.

A prediction interface for uploading arbitrary personal skin photographs has not yet been implemented.

Ordinary mobile-phone photographs can differ significantly from dermoscopic images in lighting, magnification, background, and image quality. Therefore, the existing model should not be assumed to work reliably on ordinary skin photographs.

A future version could include an image-upload interface and a carefully evaluated prediction pipeline. Any such feature would remain a research demonstration, not a medical diagnosis.

## 10. Limitations

- The model is trained on the HAM10000 dataset.
- The dataset has class imbalance.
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
