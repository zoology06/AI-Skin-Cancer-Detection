# Final Model Evaluation – HAM10000 Skin Lesion Classification

## 1. Project Overview

This project evaluates deep learning approaches for classifying dermoscopic skin lesion images from the HAM10000 dataset.

The study compares six experiments using a baseline CNN and MobileNetV2 models with different class-imbalance handling strategies.

**Dataset:** HAM10000  
**Number of test images:** 1,502  
**Number of classes:** 7  
**Input image size (MobileNetV2 experiments):** 160 × 160 pixels

### Classification Classes

| Abbreviation | Class |
|---|---|
| AKIEC | Actinic keratoses and intraepithelial carcinoma |
| BCC | Basal cell carcinoma |
| BKL | Benign keratosis-like lesions |
| DF | Dermatofibroma |
| MEL | Melanoma |
| NV | Melanocytic nevi |
| VASC | Vascular lesions |

## 2. Experimental Approaches

Six experiments were conducted to investigate the impact of different model architectures and class-imbalance handling strategies.

| Experiment | Model | Training Strategy |
|---|---|---|
| 1 | Original CNN | Standard training |
| 2 | MobileNetV2 | Tempered Class Weights |
| 3 | MobileNetV2 | Focal Loss |
| 4 | MobileNetV2 | Class-Balanced Focal Loss |
| 5 | MobileNetV2 | Balanced Sampling |
| 6 | MobileNetV2 | Square-Root Balanced Sampling |

### Experiment Details

**Experiment 1 – Original CNN**

A custom convolutional neural network was trained as the baseline model.

**Experiment 2 – Tempered Class Weights**

MobileNetV2 was trained using tempered class weights while retaining the original training distribution.

**Experiment 3 – Focal Loss**

Focal Loss was applied to emphasize difficult training examples.

**Experiment 4 – Class-Balanced Focal Loss**

Class-balanced weighting was combined with Focal Loss using beta = 0.999 and gamma = 2.0.

**Experiment 5 – Balanced Sampling**

Training samples were selected with equal probability across classes.

**Experiment 6 – Square-Root Balanced Sampling**

A square-root inverse-frequency sampling strategy was used to reduce the imbalance between majority and minority classes.

## 3. Overall Performance Comparison

All experiments were evaluated using the test set of 1,502 images.

| Experiment | Accuracy | Macro F1 | Weighted F1 | Balanced Accuracy |
|---|---:|---:|---:|---:|
| Original CNN | 48.67% | 0.2434 | 0.5165 | 32.23% |
| Tempered Class Weights | **74.77%** | **0.5477** | **0.7440** | 53.29% |
| Focal Loss | 68.24% | 0.5016 | 0.7039 | 51.64% |
| Class-Balanced Focal | 72.97% | 0.5380 | 0.7332 | 54.51% |
| Balanced Sampling | 65.65% | 0.5151 | 0.6853 | **58.34%** |
| Square-Root Sampling | 60.25% | 0.4985 | 0.6414 | 56.18% |

### Key Observations

- Experiment 2 achieved the highest overall accuracy of 74.77%.
- Experiment 2 also achieved the highest Macro F1 and Weighted F1 scores.
- Experiment 5 achieved the highest balanced accuracy of 58.34%.
- Experiment 4 provided a competitive overall result with 72.97% accuracy.
- The Original CNN baseline performed substantially worse than the MobileNetV2 approaches.

## 4. Class-Wise Sensitivity Comparison

Sensitivity measures the proportion of actual samples of a particular class that were correctly identified.

| Class | Exp 1 | Exp 2 | Exp 3 | Exp 4 | Exp 5 | Exp 6 |
|---|---:|---:|---:|---:|---:|---:|
| AKIEC | 1.92% | 34.62% | 34.62% | 32.69% | **48.08%** | 38.46% |
| BCC | 49.30% | 53.52% | 56.34% | 54.93% | **63.38%** | 60.56% |
| BKL | 5.39% | 40.72% | **60.48%** | 38.32% | 38.92% | 56.29% |
| DF | 0.00% | 45.00% | 30.00% | **55.00%** | **55.00%** | 45.00% |
| MEL | **76.05%** | 47.90% | 46.11% | 52.69% | **59.28%** | **59.28%** |
| NV | 54.88% | **89.34%** | 76.79% | 86.06% | 72.31% | 62.25% |
| VASC | 38.10% | 61.90% | 57.14% | 61.90% | **71.43%** | **71.43%** |

## 5. Melanoma Performance Analysis

Melanoma detection is an important evaluation area because missed melanoma cases can have serious consequences.

The test set contained 167 melanoma images.

| Experiment | True Positives | False Negatives | Sensitivity | Precision | F1-score |
|---|---:|---:|---:|---:|---:|
| Original CNN | 127 | 40 | 76.05% | 20.58% | 0.324 |
| Tempered Class Weights | 80 | 87 | 47.90% | 40.82% | 0.441 |
| Focal Loss | 77 | 90 | 46.11% | 31.69% | 0.376 |
| Class-Balanced Focal | 88 | 79 | 52.69% | 35.48% | 0.424 |
| Balanced Sampling | 99 | 68 | 59.28% | 28.95% | 0.389 |
| Square-Root Sampling | 99 | 68 | 59.28% | 26.83% | 0.369 |

### Observations

- The Original CNN achieved the highest melanoma sensitivity, but had poor overall performance and low precision.
- Balanced Sampling achieved 59.28% melanoma sensitivity among the MobileNetV2 experiments.
- Tempered Class Weights achieved the highest melanoma F1-score among the six experiments.
- None of the experiments achieved sufficiently reliable melanoma detection for clinical use.

These findings demonstrate the importance of evaluating class-wise performance rather than relying only on overall accuracy.

## 6. Final Model Selection

### Primary Benchmark: Experiment 2 – MobileNetV2 with Tempered Class Weights

**Model file:**

`models/mobilenet_v2_tempered_final.keras`

Experiment 2 was selected as the primary benchmark based on its overall performance.

Reasons for selection:

1. Highest test accuracy: 74.77%.
2. Highest Macro F1: 0.5477.
3. Highest Weighted F1: 0.7440.
4. Strong performance on the majority NV class.
5. Better overall performance than the other MobileNetV2 experiments across the selected aggregate metrics.

### Secondary Candidate: Experiment 5 – Balanced Sampling

**Model file:**

`models/mobilenet_v5_balanced_final.keras`

Experiment 5 is retained as a secondary research candidate because it achieved the highest balanced accuracy of 58.34% and improved sensitivity for several minority classes.

The primary selection is based on benchmark performance, not clinical suitability.

## 7. Limitations

1. The dataset has a highly imbalanced class distribution.
2. Performance varies considerably between different lesion classes.
3. Melanoma sensitivity remains limited across the experiments.
4. The models were evaluated on dermoscopic images.
5. Performance on ordinary smartphone photographs has not been established.
6. Results from this dataset do not establish clinical diagnostic reliability.
7. Independent external validation and clinical evaluation are required before considering real-world medical applications.

## 8. Future Improvements

Potential future research directions include:

- Evaluation using independent external dermoscopic datasets.
- Improving minority-class representation.
- Exploring additional augmentation strategies.
- Investigating ensemble learning.
- Evaluating class-wise calibration and confidence reliability.
- Testing robustness across different imaging devices and image conditions.
- Conducting validation on appropriately collected smartphone images before developing a mobile-photo screening workflow.

## 9. Conclusion

Six deep learning experiments were evaluated for seven-class skin lesion classification using the HAM10000 dataset.

MobileNetV2 with Tempered Class Weights achieved the highest overall accuracy of 74.77%, while MobileNetV2 with Balanced Sampling achieved the highest balanced accuracy of 58.34%.

The experiments demonstrate that different class-imbalance handling strategies produce different performance trade-offs.

Experiment 2 is retained as the primary benchmark, while Experiment 5 is retained as a secondary candidate for further research.

**This project is an educational and research prototype. It is not a clinically validated diagnostic system and must not be used to diagnose or rule out skin cancer.**
