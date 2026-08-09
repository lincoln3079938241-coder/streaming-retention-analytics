# Result Dictionary

- `headline_metrics.json` — canonical rerun metrics and limitations.
- `model_split_audit.json` — target, IDs, duplicates, class split, preprocessing, derived proxy, confusion matrix, and ablation.
- `churn_model_metrics.csv` — Logistic Regression and Random Forest holdout/CV metrics.
- `churn_confusion_matrix.csv` — primary 1,500-row holdout confusion matrix.
- `churn_behavior_ablation.csv` — Random Forest without watch hours/login recency/derived ratio.
- `churn_feature_importance.csv` and `churn_by_last_login.csv` — model reliance and aggregate diagnostics, not causal effects.
- Review/topic/catalog tables are descriptive and never joined to churn rows.
