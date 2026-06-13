# Advanced Model Evaluation Report

This report documents the performance metrics of the tuned Decision Tree Classifier on the Bank Marketing test set.

## 1. Classification Metrics Summary
- **Overall Testing Accuracy**: 86.52%
- **Precision (Weighted)**: 86.63%
- **Recall (Weighted)**: 86.52%
- **F1 Score (Weighted)**: 86.58%
- **ROC-AUC Score**: 0.6742

---

## 2. Classification Report Details
```text
              precision    recall  f1-score   support

           0       0.92      0.92      0.92       801
           1       0.42      0.42      0.42       104

    accuracy                           0.87       905
   macro avg       0.67      0.67      0.67       905
weighted avg       0.87      0.87      0.87       905

```

---

## 3. Confusion Matrix Breakdown
- **True Negatives (TN)**: 739 (Predicted no purchase, client did not subscribe)
- **False Positives (FP)**: 62 (Predicted purchase, client did not subscribe)
- **False Negatives (FN)**: 60 (Predicted no purchase, client subscribed)
- **True Positives (TP)**: 44 (Predicted purchase, client subscribed)

---

## 4. 5-Fold Cross Validation Results
To verify generalization accuracy, a 5-Fold Stratified Cross-Validation was conducted across the entire preprocessed dataset:
- **CV Fold Scores**: 89.28%, 86.06%, 89.05%, 89.05%, 87.94%
- **Mean Generalization Accuracy**: **88.28%** (Standard Deviation: 1.20%)

*Verification Status: PASS. Generalization metrics match train-test performance limits, showing a robust classification model.*
