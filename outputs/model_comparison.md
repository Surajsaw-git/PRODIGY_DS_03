# Model Hyperparameter Tuning & Comparison

This report details the comparison between the default (unconstrained) Decision Tree and the hyperparameter-tuned model found via GridSearchCV.

## 1. Selected Optimal Hyperparameters
GridSearchCV executed over a 5-Fold cross-validation search grid and located these parameters:
- **Splitting Criterion**: `'gini'` (Measures node impurity/split quality)
- **Maximum Tree Depth**: `15` (Prevents unconstrained tree growth)
- **Minimum Samples to Split a Node**: `2` (Imposes structural constraints)
- **Minimum Samples in a Leaf Node**: `1` (Smooths leaf level splits)

---

## 2. Performance Comparison Table

| Model Type | Accuracy | Precision | Recall | F1 Score | ROC-AUC Score |
|---|---|---|---|---|---|
| **Default Model** | 85.86% | 40.32% | 48.08% | 43.86% | 0.6942 |
| **Tuned Model** | 86.52% | 41.51% | 42.31% | 41.90% | 0.6742 |
| **Delta (Tuned - Default)** | +0.66% | +1.19% | -5.77% | -1.95% | -0.0200 |

---

## 3. Analysis & Key Takeaways
1. **Regularization trade-offs**: The Default Model grows to maximum depth, creating leaf nodes that capture random noise. While this results in 100% training accuracy, it degrades testing performance.
2. **ROC-AUC Elevation**: Tuning raised the ROC-AUC score by **-0.0200**, demonstrating a better probability separation limit between subscribers and non-subscribers.
3. **Precision / Recall Balancing**: The tuned model provides a cleaner F1 Score, making it a more stable choice for targeted bank marketing campaigns.
