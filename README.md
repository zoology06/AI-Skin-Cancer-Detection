# AI Skin Cancer Detection

An end-to-end deep learning project for classifying dermoscopic skin lesion images into seven categories using the HAM10000 dataset.

This project explores different deep learning approaches and compares their performance to understand how training strategies affect skin lesion classification.

## Project Overview

Skin cancer screening and early assessment are important areas of medical research. This project uses deep learning to classify dermoscopic images into seven skin lesion categories.

**Dataset:** HAM10000 (Human Against Machine with 10,000 training images)

**Number of classes:** 7

- AKIEC – Actinic Keratoses
- BCC – Basal Cell Carcinoma
- BKL – Benign Keratosis-like Lesions
- DF – Dermatofibroma
- MEL – Melanoma
- NV – Melanocytic Nevi
- VASC – Vascular Lesions

## Experiments

Six model-training approaches were implemented and evaluated:

| Experiment | Approach |
|---|---|
| 1 | Custom CNN Baseline |
| 2 | MobileNetV2 with Tempered Class Weights |
| 3 | MobileNetV2 with Focal Loss |
| 4 | MobileNetV2 with Class-Balanced Focal Loss |
| 5 | MobileNetV2 with Balanced Sampling |
| 6 | MobileNetV2 with Square-Root Balanced Sampling |

## Best Results

The current best result among the six experiments is:

- **Model:** MobileNetV2 – Experiment 2
- **Accuracy:** 74.77%
- **Macro F1-score:** 0.5477
- **Weighted F1-score:** 0.7440
- **Balanced Accuracy:** 0.5329

All experiments were evaluated on the same 1,502-image test set.

## Technologies Used

- Python
- TensorFlow / Keras
- MobileNetV2
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn

## Project Structure

```text
AI-Skin-Cancer-Detection/
│
├── data/
│   └── splits/
│
├── models/
│
├── notebooks/
│
├── reports/
│
├── src/
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Reproducibility and Verification

The saved Experiment 2 model was tested again using the original test images.

- 1,502 out of 1,502 image IDs matched.
- All 1,502 predicted labels matched.
- Probability differences were negligible (floating-point precision).
- No ground-truth label mismatches were found.

## Limitations

This is an educational and research project. It is not a clinically validated diagnostic system and must not be used to diagnose skin cancer or replace professional medical evaluation.

## Future Improvements

- Improve classification of minority classes.
- Explore model explainability using Grad-CAM.
- Develop an interactive image-prediction interface.
- Evaluate generalization on independent datasets.

## Author

**Subha**

GitHub: [zoology06](https://github.com/zoology06)
