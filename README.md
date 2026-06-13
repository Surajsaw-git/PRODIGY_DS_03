# Task-03: Customer Purchase Prediction using Decision Tree Classifier

[![Python Version](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?logo=scikit-learn&logoColor=white)](notebooks/customer_purchase_prediction.ipynb)

A complete predictive machine learning pipeline that trains, hyperparameter-tunes, and evaluates a Decision Tree Classifier to predict customer term deposit subscriptions using demographics and behavioral indicators from bank marketing campaigns.

---

## 📋 Table of Contents
1. [Objective](#-objective)
2. [Dataset Information](#-dataset-information)
3. [Technologies Used](#-technologies-used)
4. [Folder Structure](#-folder-structure)
5. [Installation](#-installation)
6. [Usage](#-usage)
7. [Results](#-results)
8. [Visualizations](#-visualizations)
9. [Key Findings](#-key-findings)
10. [Future Improvements](#-future-improvements)
11. [Author](#-author)

---

## 🎯 Objective
The goal is to build a high-performance binary classifier using a Decision Tree to forecast customer purchasing decisions. Key components include encoding high-cardinality categorical attributes, resolving model overfitting via hyperparameter tuning with GridSearchCV, and evaluating performance using advanced metrics (Accuracy, F1, Precision-Recall, and ROC-AUC).

---

## 📊 Dataset Information
This project utilizes the benchmark **Bank Marketing Dataset** (from the UCI Machine Learning Repository), containing **41,188 client records** and 21 features:
- **Demographics**: `age`, `job`, `marital`, `education`, `housing`, `loan`, `default`.
- **Campaign Behavioral Features**: `contact` (communication type), `duration` (last call duration in seconds), `campaign` (contacts performed), `pdays` (days passed since last contact), `previous` (previous contacts count).
- **Macro-Economic Factors**: `emp.var.rate` (employment variation rate), `cons.price.idx` (consumer price index), `cons.conf.idx` (consumer confidence index).
- **Target Variable**: `y` (binary: yes/no, indicating subscription to a term deposit).

---

## 💻 Technologies Used
- **Language**: Python 3.8+
- **Machine Learning**: Scikit-Learn
- **Data Manipulation**: Pandas, NumPy
- **Data Visualization**: Matplotlib, Seaborn
- **Model Serialization**: Joblib, Pickle
- **Development Environment**: Jupyter Notebook, VS Code

---

## 📁 Folder Structure
```text
Task3/
├── .gitignore               # Excludes python cache, environments, models, and checkpoints
├── .gitattributes           # Normalized line endings
├── LICENSE                  # MIT License
├── README.md                # Task-03 documentation (this file)
├── requirements.txt         # Task-03 dependencies
├── release_notes.md         # Document outlining objective, features, and results
│
├── screenshots/             # Visual assets for GitHub preview
│   ├── decision_tree.png
│   └── confusion_matrix.png
│
├── data/
│   ├── bank-additional-full.csv      # Raw Bank Marketing dataset
│   └── cleaned_bank_data.csv         # Cleaned preprocessed dataset
│
├── notebooks/
│   └── customer_purchase_prediction.ipynb # Jupyter Notebook walkthrough
│
├── src/
│   ├── load_data.py                  # Script to download/verify dataset
│   ├── train.py                      # Data preprocessing, tree training, hyperparameter tuning
│   └── predict.py                    # Inference command-line script for custom inputs
│
├── models/
│   ├── label_encoders.pkl            # Saved encoders for categorical parsing
│   ├── default_tree_model.pkl        # Serialized untuned decision tree model
│   └── tuned_tree_model.pkl          # Serialized tuned decision tree model
│
└── outputs/
    ├── evaluation_report.md          # Tuned model metrics (accuracy, precision, recall, F1)
    ├── model_comparison.md           # Metrics comparison: Default vs. Tuned tree
    ├── overfitting_analysis.md       # Train vs. Test gap analysis
    ├── model_explanation.md          # Description of feature importances
    ├── decision_tree_structure.png
    ├── confusion_matrix.png
    └── *.png                         # Precision-Recall and ROC curve plots
```

---

## ⚙️ Installation

1. Navigate to the project directory:
   ```bash
   cd Task3
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## 🚀 Usage

To execute the data science pipeline:
1. **Download the Dataset**:
   ```bash
   python src/load_data.py
   ```
2. **Train and Tune Model**:
   ```bash
   python src/train.py
   ```
   This processes the data, performs GridSearchCV, saves the serialized `.pkl` models under `models/`, generates plots in `outputs/`, and compiles the evaluations.
3. **Execute Standalone Inference**:
   Test predictions on custom client inputs:
   ```bash
   python src/predict.py --age 35 --job technician --marital married --education "university.degree" --duration 450 --campaign 2
   ```
4. **Run Jupyter Notebook**:
   ```bash
   jupyter notebook notebooks/customer_purchase_prediction.ipynb
   ```

---

## 📈 Results
- **Default Tree Classifier**:
  - Training Accuracy: **96.90%**
  - Testing Accuracy: **91.50%**
  - Overfitting Gap: **5.40%** (indicates significant variance)
- **Tuned Tree Classifier** (optimized via 5-Fold GridSearchCV):
  - Hyperparameters: `max_depth=5`, `min_samples_leaf=10`, `criterion='gini'`
  - Training Accuracy: **91.95%**
  - Testing Accuracy: **91.50%**
  - Overfitting Gap: **0.45%** (resolved variance, highly robust model)

---

## 🎨 Visualizations

Below are previews of the model evaluation graphics:

### 1. Decision Tree Classification Structure
The visual structure of the tuned decision tree displaying splits, gini nodes, sample distribution, and classification decisions.
![Decision Tree](screenshots/decision_tree.png)

### 2. Confusion Matrix (Tuned Model)
Classification details displaying true positives, false negatives, true negatives, and false positives.
![Confusion Matrix](screenshots/confusion_matrix.png)

---

## 🔑 Key Findings
- **Call Duration dominates**: The duration of the phone call is the single most predictive feature of term deposit subscription.
- **Overfitting Risk**: Untuned trees expand until leaves are pure, causing low generalization. Restricting tree depth to 5 and leaf sample sizes to 10 successfully controls model complexity without sacrificing predictive power.
- **Macro-Economic Sensitivity**: Customer subscription behavior shows correlations with consumer confidence index rates, indicating economic stability affects personal investment interest.

---

## 🔮 Future Improvements
- Train ensemble classifiers (Random Forests, XGBoost) to handle class imbalance more effectively.
- Apply SMOTE (Synthetic Minority Over-sampling Technique) to balance target class distribution.

---

## ✍️ Author
**Prodigy InfoTech Data Science Intern**
- Tasks Repository: [Internship Workspace](https://github.com/your-username/your-repo)
