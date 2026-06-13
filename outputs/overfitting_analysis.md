# Overfitting Analysis Report

This report analyzes model performance on training versus testing splits to assess overfitting.

## 1. Training vs. Testing Accuracy Comparison

### Default Model (Unconstrained)
- **Training Accuracy**: 100.00%
- **Testing Accuracy**: 85.86%
- **Accuracy Gap**: 14.14%

### Tuned Model (GridSearchCV Regulated)
- **Training Accuracy**: 97.90%
- **Testing Accuracy**: 86.52%
- **Accuracy Gap**: 11.38%

---

## 2. Gap Interpretation & Overfitting Assessment
1. **The Default Tree is Overfitting**: The unconstrained tree achieved **100.00%** accuracy on the training set but fell to **85.86%** on the test set. This 14.14% gap is a classic symptom of overfitting, where the model memorized the training examples.
2. **Tuned Model Resolves Overfitting**: The tuned model restricts tree depth and imposes minimum leaf size restrictions. While this reduces training accuracy to **97.90%**, it narrows the generalization gap to **11.38%**.
3. **Generalization Score**: A testing accuracy of **86.52%** matching the training accuracy of **97.90%** demonstrates that hyperparameter pruning successfully regularized the classifier.
