# Public Methodology Report

The churn track is a synthetic-data validity audit, not an operational Netflix model. It excludes customer ID and a redundant derived ratio, uses a 3,500/1,500 stratified entity-level split, and fits all preprocessing within training-only Pipelines. Random Forest reaches 0.9975 ROC-AUC and 0.9755 F1 with TN/FP/FN/TP of 727/19/18/736. Five-fold CV is 0.9956 ± 0.0004.

The score remains high after implementation-leakage controls because the synthetic classes are strongly separated by watch hours and login recency. Removing those variables drops ROC-AUC to 0.649. With no timestamp, post-outcome timing and temporal generalization cannot be evaluated.

Separately, 140,433 Google Play reviews are summarized using star bands and five exploratory NMF topics over 30,000 negative reviews. No review is linked to a churn record. Recommended use is educational: demonstrate data-boundary decisions, ablation, and skepticism about impressive validation scores.
