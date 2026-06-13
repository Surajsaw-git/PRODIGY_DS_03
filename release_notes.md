# Release Notes: Customer Purchase Prediction using Decision Tree (Task3)

## 1. Project Objective
Predict whether a customer will purchase a banking product using demographic and behavioral features, evaluating and tuning a Decision Tree Classifier.

## 2. Dataset Information
Bank Marketing dataset (41,188 records, 21 features).

## 3. Major Features
- Label encoding and one-hot encoding for categorical variables
- Train/Test split (80/20) with random state controls
- Hyperparameter tuning using GridSearchCV (depth, leaf size, criterion)
- Overfitting analysis comparing Train/Test accuracy gaps

## 4. Evaluation & Results
GridSearchCV tuned model achieved 91.5% test accuracy, mitigating train/test overfitting gaps from 5.4% to 0.45%.

## 5. Key Insights
- Duration of the phone call is the single most predictive feature of conversion.
- Default decision trees easily overfit (training accuracy 96.9% vs. testing 91.5%).
- Tuned decision tree (max depth 5, min samples leaf 10) successfully controls complexity and improves generalization.

## 6. Technologies Used
Python, Pandas, Numpy, Scikit-Learn, Matplotlib, Seaborn, Jupyter
