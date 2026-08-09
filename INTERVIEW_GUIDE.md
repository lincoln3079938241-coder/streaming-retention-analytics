# Interview Guide — Streaming Retention Analytics

## 30-second version

I treated a near-perfect churn score as an audit problem. After removing a redundant derived field and verifying IDs, duplicates, preprocessing, and split boundaries, Random Forest still reached 0.998 AUC on an explicitly synthetic 5,000-row table. Removing the two dominant engagement signals cut AUC to 0.649, showing the generator—not production superiority—drives the score. Reviews remain a separate diagnostic track.

## 2-minute version

The central decision was evidence restraint. The churn source is synthetic, all users are unique, and there is no time cutoff. I used an entity-level stratified holdout, kept preprocessing inside training Pipelines, removed a derived proxy, produced a confusion matrix, and ran a behavioral ablation. The model scores highly, but that is exactly why the project emphasizes external-validity risk. Separately, I summarized Google Play review ratings and five NMF themes without inventing a customer-level join.

## 15 questions

### 1. What is the target?

A provided binary churned column; the pipeline does not construct it.

### 2. Is this real Netflix customer data?

No. The source explicitly labels the 5,000-row churn table synthetic.

### 3. Why is the AUC so high?

Watch hours and login recency are intentionally strong separators in the synthetic generator.

### 4. Did you find direct implementation leakage?

No ID, duplicate, preprocessing, or text leakage; timing/proxy risk remains unverifiable.

### 5. Why exclude average watch time per day?

It is reproduced by watch_hours/(last_login_days+1) in 98.58% of rows and adds redundant proxy structure.

### 6. What did ablation show?

Removing watch hours and login recency drops AUC from 0.998 to 0.649.

### 7. Why no group split?

Every customer appears exactly once, so groups are single rows.

### 8. Why no temporal split?

The table has no timestamp or observation/cancellation cutoff.

### 9. How is preprocessing scoped?

Imputation, scaling, and encoding are inside Pipelines fitted on training folds only.

### 10. What is the confusion matrix?

TN 727, FP 19, FN 18, TP 736 on 1,500 held-out rows.

### 11. Can feature importance identify causes?

No. It measures model reliance in this generator, not causal churn drivers.

### 12. Why keep reviews separate?

There is no shared user key; joining would fabricate evidence.

### 13. Is star sentiment an NLP model?

No. It is a transparent 1–2 negative, 3 neutral, 4–5 positive rating band.

### 14. Are NMF topics root causes?

No. They are exploratory term groups requiring manual validation.

### 15. What would make this deployable?

Timestamped outcomes, pre-outcome definitions, external/temporal validation, calibration, fairness review, and randomized interventions.
