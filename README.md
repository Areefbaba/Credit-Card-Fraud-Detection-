# Credit Card Fraud Detection using Machine Learning

## Overview

This project detects fraudulent credit card transactions using supervised machine learning on the ULB (Université Libre de Bruxelles) Credit Card Fraud dataset. Because fraudulent transactions make up only **0.1727%** of all records, the workflow focuses on **leakage-free preprocessing**, **stratified train/test evaluation**, and **imbalance-aware metrics** (Precision, Recall, F1-Score, ROC-AUC, and PR-AUC).

---

## Dataset Summary

- **Source:** [Kaggle — Credit Card Fraud Detection (MLG-ULB)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Total Records:** 284,807 transactions across 31 columns (`Time`, `V1`–`V28` PCA components, `Amount`, `Class`)
- **Class Distribution:**
  - Normal (`Class = 0`): **284,315** (99.8273%)
  - Fraud (`Class = 1`): **492** (0.1727%)
- **Data Quality Checks:**
  - Missing values: **0** across all 31 columns (with explicit target-null guards in the notebook)
  - Exact duplicate rows: **1,081** (1,062 normal, 19 fraud), retained to keep canonical benchmark counts

---

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib & Seaborn
- Scikit-learn
- Imbalanced-learn (`RandomUnderSampler`, `SMOTE`, `Pipeline`)

---

## Machine Learning Models & Baselines

- **Baselines:** Majority-Class `DummyClassifier`, unresampled `LogisticRegression`
- **Tuned Classifiers (`StratifiedKFold`, 5 folds, `GridSearchCV` optimizing PR-AUC):**
  - Logistic Regression
  - Support Vector Machine (SVM)
  - Decision Tree
  - Random Forest
  - Gaussian Naive Bayes
  - K-Nearest Neighbors (KNN)

---

## Project Workflow

1. **Data Collection & Validation:** Load `creditcard.csv` (284,807 × 31), verify schema, audit missing values and duplicates.
2. **Exploratory Data Analysis:** Inspect class imbalance, transaction `Amount` distributions by class, and feature correlations.
3. **Stratified Train/Test Split (Before Resampling):**
   - Drop `Time` and split 80/20 with `stratify=y, random_state=42`:
     - Training set: **227,845** transactions (394 fraud, 227,451 normal)
     - Held-out test set: **56,962** transactions (98 fraud, 56,864 normal)
4. **Leakage-Free Preprocessing & Class Balancing (`imblearn.pipeline.Pipeline`):**
   - Fit `SimpleImputer(strategy='median')` and `StandardScaler()` strictly inside training folds.
   - Compare **Random Undersampling** (`RandomUnderSampler`, 1:1 on training folds: 394 normal / 394 fraud) across all 6 classifiers against **SMOTE** (`Logistic Regression (SMOTE)` and hybrid `Random Forest (SMOTE + RUS)` with `sampling_strategy=0.1` followed by `0.5`).
5. **Held-Out Evaluation:** Evaluate all models on the untouched stratified test set using Accuracy, Precision, Recall, F1-Score, ROC-AUC, PR-AUC (`average_precision_score`), ROC/PR curves, and Confusion Matrices.

---

## Held-Out Test Set Results (56,962 Transactions, 98 Frauds)

### Baselines

| Model | Accuracy | Fraud Precision | Fraud Recall | Fraud F1 |
| :--- | :---: | :---: | :---: | :---: |
| Majority Dummy (`most_frequent`) | 0.9983 | 0.0000 | 0.0000 | 0.0000 |
| Logistic Regression (No Resampling) | 0.9992 | 0.8289 | 0.6429 | 0.7241 |

### Resampled & Tuned Models (Sorted by PR-AUC)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | TP / FP / FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (SMOTE+RUS)** | **0.9989** | **0.6397** | 0.8878 | **0.7436** | 0.9783 | **0.8521** | 87 / 49 / 11 |
| Logistic Regression (SMOTE) | 0.9731 | 0.0558 | **0.9184** | 0.1051 | 0.9707 | 0.7223 | 90 / 1,524 / 8 |
| SVM (RUS) | 0.9566 | 0.0352 | **0.9184** | 0.0678 | 0.9717 | 0.7087 | 90 / 2,466 / 8 |
| Logistic Regression (RUS) | 0.9558 | 0.0346 | **0.9184** | 0.0668 | 0.9741 | 0.7056 | 90 / 2,508 / 8 |
| Random Forest (RUS) | 0.9694 | 0.0488 | 0.9082 | 0.0927 | **0.9788** | 0.7049 | 89 / 1,734 / 9 |
| K-Nearest Neighbors (RUS) | 0.9844 | 0.0903 | 0.8878 | 0.1640 | 0.9696 | 0.5185 | 87 / 876 / 11 |
| Gaussian Naive Bayes (RUS) | 0.9610 | 0.0375 | 0.8776 | 0.0719 | 0.9586 | 0.0547 | 86 / 2,209 / 12 |
| Decision Tree (RUS) | 0.9052 | 0.0162 | 0.9082 | 0.0319 | 0.9239 | 0.0290 | 89 / 5,393 / 9 |

### Key Takeaways

- **Random Forest (SMOTE+RUS)** achieved the strongest overall precision-recall balance on the untouched test set (**PR-AUC 0.8521**, **ROC-AUC 0.9783**, **F1-Score 0.7436**, **Recall 88.78%**, **Precision 63.97%**) while generating only **49 false positives** out of 56,864 normal transactions.
- **RandomUnderSampler** pipelines maximized fraud recall (**91.84%** for Logistic Regression and SVM, **90.82%** for Random Forest with **0.9788 ROC-AUC**), but 1:1 undersampling increases false positives at the default `0.50` probability threshold, lowering precision (`0.035–0.090`).

---

## Dataset Setup & How to Run

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Areefbaba/Credit-Card-Fraud-Detection-.git
   cd Credit-Card-Fraud-Detection-
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download the dataset (`creditcard.csv`):**
   - Download `creditcard.csv` (284,807 rows, 31 columns) from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) or via the Kaggle CLI:
     ```bash
     kaggle datasets download -d mlg-ulb/creditcardfraud
     unzip creditcardfraud.zip
     ```
   - Place `creditcard.csv` in the project root directory (it is excluded from version control via `.gitignore`).

4. **Run the notebook:**
   ```bash
   jupyter notebook notebook.ipynb
   ```

---

## Future Improvements

- Probability threshold optimization tuned to fraud investigation cost vs. false-positive cost
- Gradient-boosted trees (XGBoost / LightGBM) and anomaly detection baselines (Isolation Forest, Autoencoders)
- Deploy inference pipeline behind a FastAPI or Streamlit service

---

## Author

**Areef Baba**  
Aspiring Machine Learning Engineer
