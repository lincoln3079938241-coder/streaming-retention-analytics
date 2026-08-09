# Streaming Retention Analytics

A model-audit-first case combining an explicitly synthetic 5,000-row churn benchmark with a separate 140,433-review diagnostic. After excluding a redundant engagement ratio, Random Forest still reaches 0.998 ROC-AUC and 0.975 F1 on 1,500 held-out rows; removing watch hours and login recency reduces AUC to 0.649, showing that the synthetic generator drives the easy separation. No temporal validity, Netflix production performance, retention uplift, or user-level review/churn join is claimed.
