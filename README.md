# Breast Cancer Diagnosis using K-Nearest Neighbors (KNN)

A machine learning assignment that classifies breast tumors as **malignant (M)** or **benign (B)** from 30 cell-nucleus measurements, using a K-Nearest Neighbors classifier (scikit-learn). It also tests whether balancing the training data with **SMOTE** improves results.

## Project Overview

1. **Data loading and cleaning**: reads `Cancer_Data.csv`, drops the `id` column and the empty `Unnamed: 32` column
2. **Target encoding**: Malignant → 1, Benign → 0
3. **Exploratory data analysis**: histograms with KDE for every feature, class distribution plot
4. **Preprocessing**: feature scaling with `StandardScaler`
5. **Train/test split**: 80% train / 20% test (`random_state=42`)
6. **Choosing K**: error rate computed for K = 1 to 30 and plotted; K = 9 selected
7. **Evaluation**: accuracy, recall and classification report
8. **Class imbalance**: SMOTE applied to the training set only, then the model is retrained and re-evaluated

## Dataset

`Cancer_Data.csv` (place it in the `data/` folder): 569 samples and 30 numeric features (mean, standard error and worst values of radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry and fractal dimension).

| Class | Count |
|---|---|
| Benign (0) | 357 |
| Malignant (1) | 212 |

## Results

Test set: 114 samples, KNN with K = 9.

| Model | Accuracy | Malignant precision | Malignant recall |
|---|---|---|---|
| KNN (original training data) | 0.965 | 0.95 | 0.95 |
| KNN + SMOTE (balanced training data) | 0.956 | 0.93 | 0.95 |

SMOTE balanced the training set from 286 benign / 169 malignant to 286 / 286, but did not improve accuracy on this dataset. The class imbalance is mild and KNN already performs well on the scaled features.

## Getting Started

### Prerequisites
- Python 3.8+
- Jupyter Notebook / JupyterLab, or Google Colab

### Installation

```bash
git clone https://github.com/Vishnubrah/knn-breast-cancer-classification.git
cd knn-breast-cancer-classification
pip install -r requirements.txt
```

### Run

```bash
jupyter notebook knn_asg.ipynb
```

> **Note:** The notebook was written in Google Colab and uses Google Drive paths
> (`/content/drive/MyDrive/knn_asg/...`).
> To run it locally, change the `pd.read_csv(...)` path to `data/Cancer_Data.csv`
> and remove the `%cd` line at the top.

## Repository Structure

```
.
├── knn_asg.ipynb          # Main notebook
├── data/
│   └── Cancer_Data.csv
├── requirements.txt
├── .gitignore
└── README.md
```

## Tech Stack

Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, imbalanced-learn

## Author

Vishnu Brahmam Nandyala
