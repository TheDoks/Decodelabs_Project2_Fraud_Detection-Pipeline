# Decolab Project 2 — Supervised Learning: Fraud Detection Pipeline

A leak-free fraud detection pipeline built on the Credit Card Fraud dataset (284,807 transactions, 0.17% fraud rate), as part of the DecodeLabs Data Science track.

**Goal:** build and tune a classification model that identifies fraudulent transactions in a highly imbalanced dataset — using SMOTE for class balancing, comparing Logistic Regression against Random Forest, and evaluating on Precision, Recall, and ROC-AUC instead of Accuracy.

## Dataset

`creditcard.csv` — 284,807 anonymized transactions: `Time`, `Amount`, 28 PCA-transformed features (`V1`–`V28`), and `Class` (0 = legitimate, 1 = fraud). Only 492 transactions (0.17%) are fraudulent.

## Pipeline

### 1. EDA
Class distribution, transaction amount by class, and fraud rate by hour of day — confirming the extreme imbalance and surfacing basic behavioral patterns before modeling.

### 2. Leak-free train/test split
Data is split into train/test **before** any scaling or resampling touches it. The test set is never seen by `StandardScaler` or `SMOTE`, and keeps the real-world 0.17% fraud rate throughout — so evaluation reflects genuine production conditions.

### 3. Logistic Regression pipeline
`StandardScaler` → `SMOTE` → `LogisticRegression`, wrapped in an **imblearn** `Pipeline` (not sklearn's) so SMOTE only ever resamples the training fold during cross-validation — never the validation fold. Tuned with `GridSearchCV` over the regularization strength `C`.

### 4. Random Forest pipeline
`SMOTE` → `RandomForestClassifier` (no scaler needed — tree splits are scale-invariant). Hyperparameter search runs on a stratified 10% subsample of the training set for compute efficiency, then the best parameters are refit on the full training set for the final model.

### 5. Evaluation
Accuracy is discarded — a model predicting "legitimate" every time would already score 99.83%. Models are compared on Precision, Recall, F1, and ROC-AUC for the fraud class, plus confusion matrices and ROC curves.

## Results

| Model | Precision (fraud) | Recall (fraud) | F1 | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.056 | 0.918 | 0.106 | 0.972 |
| Random Forest | 0.312 | 0.898 | 0.463 | 0.982 |

Both models catch roughly 90% of fraud cases (recall), but Random Forest is far more precise — fewer legitimate transactions get wrongly flagged. The choice between them depends on whether the priority is catching every possible fraud case or minimizing false declines.

## Tech Stack

- Python
- Pandas, NumPy
- Scikit-Learn, imbalanced-learn (SMOTE)
- Matplotlib, Seaborn
- Jupyter Notebook

## Files

| File | Description |
|---|---|
| `Project2_Fraud_Detection_Pipeline.ipynb` | Full pipeline, cell-by-cell with explanations, pre-executed |
| `project2_fraud_detection_pipeline.py` | Same pipeline as a standalone script |
| `creditcard.csv` | Raw input dataset (not included — see note below) |

> **Note:** `creditcard.csv` is not included in this repo due to file size / licensing. Download it from the [Kaggle Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it in the project root before running.

## How to Run

```bash
pip install pandas numpy scikit-learn imbalanced-learn matplotlib seaborn
python project2_fraud_detection_pipeline.py
```

Or open `Project2_Fraud_Detection_Pipeline.ipynb` in Jupyter and run all cells.

**Note on runtime:** Random Forest + SMOTE on the full training set is compute-intensive. The hyperparameter search deliberately runs on a 10% subsample to keep this tractable — expect the full notebook to take several minutes to run, depending on your machine.

## Author

**Adedokun Ibraheem Kolawole** — Brand Identity Designer & 3MTT Data Science Fellow
[Portfolio](https://doksstudio.netlify.app) · [Profile](https://hello.cv/ibraheem-adedokun)
