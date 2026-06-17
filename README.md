# 🔍 Data Science Project 2 — Fraud Detection Pipeline
### DecodeLabs Industrial Training Kit | Batch 2026

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Scikit-Learn](https://img.shields.io/badge/ScikitLearn-1.0-orange)
![Imbalanced-Learn](https://img.shields.io/badge/Imbalanced--Learn-SMOTE-green)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

---

## 📌 Project Overview
This project is part of the **DecodeLabs Data Science Internship 2026**.
The goal is to build a **Fraud Detection Pipeline** using Supervised Learning
on a highly imbalanced e-commerce dataset.

> ⚠️ A model that classifies every transaction as legitimate achieves
> 95.8% accuracy — but catches **ZERO fraud**. This project solves that.

---

## 🎯 Objectives
- Engineer a fraud label using real business logic
- Handle 21.9:1 class imbalance using **SMOTE** (inside pipeline — zero leakage)
- Train **Logistic Regression** and **Random Forest** using `imblearn.Pipeline`
- Tune hyperparameters with **GridSearchCV** (scored by ROC-AUC)
- Evaluate strictly with **Precision, Recall, F1, ROC-AUC** — never Accuracy

---

## 🛠️ Tech Stack
| Tool | Purpose |
|------|---------|
| Python 3.10 | Core language |
| Pandas / NumPy | Data manipulation |
| Scikit-Learn | ML models + GridSearchCV |
| Imbalanced-Learn | SMOTE + imblearn Pipeline |
| Matplotlib / Seaborn | Visualizations |
| Jupyter Notebook | Development environment |

---

## 📁 Project Structure
Project2_FraudDetection/

├── data/

│   └── raw/                          # Original dataset

├── notebooks/

│   └── project2_fraud_detection.ipynb  # Main notebook

├── outputs/

│   ├── fraud_predictions.csv         # Model predictions

│   └── model_metrics.csv             # Evaluation metrics

├── screenshots/                      # All visualizations

└── README.md

---

## 🔄 Pipeline Architecture
Raw Data → Fraud Label Engineering → Stratified Split (80/20)

↓

imblearn Pipeline Loop:

[StandardScaler] → SMOTE → [LR / RF Classifier]

↓

GridSearchCV (5-Fold CV, ROC-AUC scoring)

↓

Final Evaluation on Untouched Test Set

### ⚠️ Key Rules Followed
- SMOTE applied **INSIDE** the pipeline — NEVER before the split
- Used `imblearn.pipeline.Pipeline` — NOT `sklearn.pipeline.Pipeline`
- Test set stays **raw and imbalanced** (reflects real world)
- **Accuracy discarded** — evaluated with Precision/Recall/ROC-AUC

---

## 📊 Results

| Model | Precision | Recall | F1-Score | ROC-AUC |
|-------|-----------|--------|----------|---------|
| Logistic Regression | 0.2308 | 0.9000 | 0.3673 | 0.9648 |
| **Random Forest** | **0.5714** | **0.8000** | **0.6667** | **0.9848** |

🥇 **Winner: Random Forest** — ROC-AUC 0.9848 (threshold: 0.85)

### 🔍 Top 3 Features for Fraud Detection
1. **TotalPrice** → 0.3584
2. **PaymentMethod** → 0.2971
3. **UnitPrice** → 0.1535

---

## 📸 Screenshots

### Class Imbalance — Why SMOTE is Required
![Class Imbalance](screenshots/01_class_imbalance.png)

### SMOTE Effect on Training Data
![SMOTE Effect](screenshots/03_smote_effect.png)

### Confusion Matrices
![Confusion Matrices](screenshots/05_confusion_matrices.png)

### ROC-AUC Curves
![ROC-AUC](screenshots/05_roc_auc_curves.png)

### Feature Importance
![Feature Importance](screenshots/06_feature_importance.png)

### Final Model Comparison
![Final Summary](screenshots/06_final_summary.png)

---

## ✅ Key Learnings
- Why Accuracy is misleading on imbalanced datasets
- How SMOTE generates synthetic minority samples (not duplication!)
- Why `imblearn.Pipeline` prevents data leakage during CV
- How GridSearchCV tunes SMOTE + model parameters simultaneously
- Precision vs Recall tradeoff in fraud detection

---

## 👩‍💻 Author
**Imen Hammami**
Data Science Intern @ DecodeLabs 2026
🔗 [Portfolio](https://loquacious-travesseiro-9ec5ba.netlify.app/)
🔗 [LinkedIn](https://www.linkedin.com/in/hammami-imen-939559221/)
🔗 [GitHub](https://github.com/imenhammami12)
