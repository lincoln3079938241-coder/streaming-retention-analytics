# Public Methodology Report

The churn track is a synthetic-data validity audit, not an operational Netflix model. It excludes customer ID and a redundant derived ratio, uses a 3,500/1,500 stratified entity-level split, and fits all preprocessing within training-only Pipelines. Random Forest reaches 0.9975 ROC-AUC and 0.9755 F1 with TN/FP/FN/TP of 727/19/18/736. Five-fold CV is 0.9956 ± 0.0004.

The score remains high after implementation-leakage controls because the synthetic classes are strongly separated by watch hours and login recency. Removing those variables drops ROC-AUC to 0.649. With no timestamp, post-outcome timing and temporal generalization cannot be evaluated.

Separately, 140,433 Google Play reviews receive VADER compound scores and three-class labels. VADER agrees with the 1–2/3/4–5-star proxy on 61.20% of rows (Cohen's κ=0.357); the proxy is not treated as human truth. Anonymized excerpts document mixed and contradictory cases.

Topic modeling uses a fixed sample of 30,000 from 67,358 non-empty 1–2-star reviews. LDA and NMF are both fit for k=4–10 and compared on NPMI coherence, topic separation, and matched top-term stability. NMF k=7 is selected (0.163 coherence, 0.938 separation, 1.000 stability) over LDA k=10 (0.103, 0.752, 0.326). Billing/subscription contributes 23.33% of VADER-negative reviews in the issue corpus. Topic × VADER label association is statistically detectable (χ²=2,596.23, Cramér's V=0.139) but observational and non-causal.

No review is linked to a churn record. The highest-scale negative topic informs an experiment design, not an experiment result. Recommended use is educational: demonstrate data-boundary decisions, ablation, NLP model comparison, and evidence restraint.
