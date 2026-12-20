# Churn Risk Intelligence

Can we find the customers who are about to leave, early enough to keep them?
This project takes a messy customer table and goes all the way to a **business decision**: who to contact, and how sure the model must be before we do.

> **Note:** the dataset is **synthetic** (made-up) and used for learning. The results show the method, not real business performance.

![Project workflow](images/01_workflow.png)

## At a glance

| | |
|---|---|
| Data | 2,500 customers after cleaning, 12.4% churned (310) |
| Best model | Logistic regression (5-fold cross-validated recall 0.67) |
| Cut-off | 0.4, chosen by business cost (cheap SMS) |
| Result | Catches **49 of 62** churners while sending 263 SMS instead of 500 |

## 1. Cleaning the data

25 duplicates removed, messy labels fixed (`M`, `F`, `Male` became `male` / `female`), city spelling fixed, and 5 columns dropped for clear reasons.

![Data cleaning](images/02_cleaning.png)

## 2. Catching data leakage

`refund_issued` looked perfect: 78% of customers with a refund churned. But a refund is given **after** the customer leaves, so the model would be using information from the future. I dropped it.
Rule used: *would I know this value at prediction time?*

![Data leakage](images/03_leakage.png)

## 3. What is linked to churn?

![EDA findings](images/04_eda_findings.png)

Each column was tested with the right statistical test (chi-square, t-test, Mann-Whitney U).

![Statistical tests](images/05_stat_tests.png)

Contract type, support calls, tenure and late payments are strongly linked to churn. Gender, city and data usage are not.

## 4. A pipeline with no leakage

The data is split 80/20 (stratified, so both parts keep 12.4% churn). Every value that is learned from data (median, most common value, scaling, categories) is learned from the **train set only**, then applied to both train and test.

![Pipeline](images/06_pipeline.png)

## 5. Comparing models fairly

The first random forest memorised the training data (train recall 1.00, test recall 0.05). So models were compared with 5-fold cross-validation on the train set only, and the test set was kept for the final exam.
Tuning the regularisation setting `C` (0.01 to 10) made no real difference, so the default was kept.

![Model comparison](images/07_model_comparison.png)

## 6. Choosing the cut-off by business cost

With only 12% churners, accuracy is misleading, so I used recall and precision. The best cut-off depends on what the action costs:

- **Cheap action** (discount SMS): a lost customer costs more than a wasted SMS, so flag many (cut-off 0.4 to 0.5).
- **Expensive action** (agent phone call): flag only when very sure (cut-off 0.7).

I chose **0.4** for the SMS case.

![Cut-off choice](images/08_cutoff_choice.png)

## 7. Final result

![Confusion matrix](images/09_confusion_matrix.png)

![Model vs random](images/11_model_vs_random.png)

## 8. What drives churn

![Churn drivers](images/10_churn_drivers.png)

The model agrees with the statistical tests: monthly contracts, short tenure, many support calls and late payments push toward leaving. Longer contracts keep customers.

## Limitations

- The data is synthetic, so real-world performance is unknown.
- Precision is low (0.19): most flagged customers do not actually leave. This is fine for a cheap SMS, but not for an expensive action.
- The test set has only 62 churners, so small differences between models are noise.
- Model weights show association, not cause.
- The model is not deployed.

## Tools

Python, pandas, NumPy, SciPy, scikit-learn, Jupyter / Google Colab.

## Files

```
churn-risk-intelligence/
├── churn_risk_analysis.ipynb      (full analysis)
├── customer_churn_synthetic.csv
├── images/                        (charts used in this README)
└── README.md
```

## Run it

Tap **Open in Colab** at the top of the notebook, upload `customer_churn_synthetic.csv` to the Colab files panel, and run the cells in order.

---
Author: Poorni Pathirage
