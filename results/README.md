# Result Dictionary

These checked-in review tables are from the archived run. A new pipeline run exports Unassigned topic coverage in a separate output directory.

- `headline_metrics.json` — canonical rerun metrics and limitations.
- `model_split_audit.json` — target, IDs, duplicates, class split, preprocessing, derived proxy, confusion matrix, and ablation.
- `churn_model_metrics.csv` — Logistic Regression and Random Forest holdout/CV metrics.
- `churn_confusion_matrix.csv` — primary 1,500-row holdout confusion matrix.
- `churn_behavior_ablation.csv` — Random Forest without watch hours/login recency/derived ratio.
- `churn_feature_importance.csv` and `churn_by_last_login.csv` — model reliance and aggregate diagnostics, not causal effects.
- `sentiment_summary.json` / `sentiment_confusion_matrix.csv` — VADER text sentiment, rating-proxy agreement, and limitations.
- `sentiment_disagreement_examples.csv` — ten anonymized, truncated disagreement excerpts; no usernames or IDs.
- `topic_model_comparison.csv` / `topic_model_selection.json` — LDA-vs-NMF k=4–10 evidence, stability, and transparent selection.
- `topic_model_topics.csv` / `topic_sentiment_summary.csv` — selected topics and Topic × Sentiment evidence.
- `topic_sentiment_significance.json` — chi-square test and Cramér's V; association, not causal effect.
- `monthly_topic_sentiment.csv` — monthly topic diagnostics with a minimum-n flag.
- Review/topic/catalog tables are descriptive and never joined to churn rows.
