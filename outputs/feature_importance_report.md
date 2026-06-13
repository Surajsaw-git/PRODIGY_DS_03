# Feature Importance Report

This report details the ranked relative feature importances derived from the tuned Decision Tree Classifier.

## 1. Ranked Top 10 Predictor Variables

| Rank | Feature Name | Importance Score | Percentage Weight |
|---|---|---|---|
| 1 | **duration** | 0.3113 | 31.13% |
| 2 | **poutcome_success** | 0.1094 | 10.94% |
| 3 | **balance** | 0.0857 | 8.57% |
| 4 | **age** | 0.0674 | 6.74% |
| 5 | **day** | 0.0579 | 5.79% |
| 6 | **pdays** | 0.0398 | 3.98% |
| 7 | **campaign** | 0.0301 | 3.01% |
| 8 | **month_oct** | 0.0272 | 2.72% |
| 9 | **previous** | 0.0238 | 2.38% |
| 10 | **month_jun** | 0.0194 | 1.94% |


---

## 2. Interpretation of Top Predictors
1. **`duration` (Call Duration)**: Represents the absolute top predictor. This is the length of the contact call in seconds. Longer calls show high customer engagement, raising the probability of a subscription.
2. **`poutcome_success` (Previous Campaign Outcome: Success)**: If a client subscribed to a product in a prior campaign, they are highly likely to subscribe again. This makes customer loyalty a key predictor.
3. **`month` / `day` (Temporal Context)**: The month and day of contact hold substantial weights. Specific months (e.g. May, June, November) see higher marketing activity or different customer financial budgets.

---

## 3. Business Implications for Bank Marketing
- **Call Length Target**: Call duration is highly predictive, indicating that agents should aim to maintain customer engagement during calls.
- **Prioritize Prior Successes**: Re-targeting clients from successful past campaigns (`poutcome_success`) will yield a higher conversion rate than cold calling.
- **Optimize Outreach Scheduling**: Time of contact (month/day) plays a major role; campaigns should focus on high-performing months to maximize efficiency.
