# Netflix / Streaming Churn Model Audit

## Verdict

No implementation leakage was found, but there is a **structural validity risk**: the source describes the data as synthetic and engineered for churn modeling, while no observation timestamp defines whether engagement features precede cancellation. The score is publishable only as a synthetic benchmark with this warning visible.

## Fifteen checks

1. **Target construction:** pipeline reads the provided binary `churned`; it does not construct the label.
2. **Direct target fields:** `churned` is removed before modeling.
3. **Target variables reused:** none constructed in code; source generator is undocumented locally.
4. **Post-outcome information:** cannot be ruled out because no observation/cancellation cutoff is supplied.
5. **Future predicts past:** no dated fields exist; temporal direction cannot be verified.
6. **Preprocessing before split:** no; all transforms are inside sklearn Pipelines and fitted on training folds.
7. **Scaler/encoder/imputer scope:** train-only in holdout and each CV fold.
8. **Same user in train/test:** no; all 5,000 IDs are unique and each appears once.
9. **Duplicate/near-duplicate records:** 0 exact rows and 0 exact feature duplicates excluding ID/target.
10. **ID fields:** `customer_id` is excluded.
11. **Label proxy:** `avg_watch_time_per_day` is a deterministic/redundant engagement ratio in 98.58% of rows and is excluded. Watch hours/login recency remain potential generator proxies.
12. **Class imbalance:** 50.3% positive; no extreme imbalance.
13. **Random vs group/temporal:** group split adds no value with one row per unique entity; temporal split is impossible without timestamps.
14. **Feature engineering before split:** no population aggregates or fitted transformations are created before split; the excluded ratio comes from the source.
15. **NLP target information:** reviews are never joined to churn rows or used as model features.

## Recomputed result

Train: 3,500 (1,739 negative / 1,761 positive). Test: 1,500 (746 negative / 754 positive). Random Forest: accuracy 0.9753, precision 0.9748, recall 0.9761, F1 0.9755, ROC-AUC 0.9975, PR-AUC 0.9977. Confusion matrix: TN 727, FP 19, FN 18, TP 736.

Removing `watch_hours` and `last_login_days` as well as the derived ratio reduces ROC-AUC to 0.649 and accuracy to 0.611. Therefore the near-perfect ranking is explained by intentionally strong engagement separation in a synthetic dataset, not by real-world model superiority.

## Release language

Allowed: “achieved 0.998 ROC-AUC on an explicitly synthetic 5,000-row benchmark and documented the resulting external-validity risk.”  
Not allowed: “predicted Netflix churn with production-grade accuracy,” “improved retention,” or “identified causal churn drivers.”
