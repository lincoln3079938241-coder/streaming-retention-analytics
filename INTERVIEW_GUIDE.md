# Interview Guide — Streaming Retention Analytics

## 30-second version

I treated a near-perfect churn score as an audit problem. Random Forest reached 0.998 AUC on an explicitly synthetic table, while behavior ablation cut it to 0.649. Separately, I ran VADER on 140,433 real reviews, measured 61.20% agreement with the rating proxy, and genuinely compared LDA with NMF. NMF k=7 won on coherence, stability, and separation; billing/subscription contributed 23.33% of VADER-negative issue reviews and informed an experiment design—not an experiment result.

## 2-minute version

The central decision was evidence restraint. The churn source is synthetic, all users are unique, and there is no time cutoff, so the model is a generator audit rather than production evidence. The review track is completely separate. VADER text labels are compared with star bands as a proxy, not truth. On a fixed low-star sample I fit LDA and NMF for k=4–10, then selected using NPMI coherence, separation, and top-term stability. A Topic × Sentiment test includes effect size, and the highest-scale issue becomes a pre-registered payment-recovery experiment framework. Nothing is joined at user level and no uplift is claimed.

## 20 questions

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

No. It is a transparent 1–2 negative, 3 neutral, 4–5 positive comparison proxy.

### 14. What NLP sentiment did you implement?

VADER compound sentiment on all 140,433 review texts, using ±0.05 thresholds for positive/negative and the middle band for neutral.

### 15. How well did VADER match star bands?

Exact three-class agreement was 61.20% and Cohen's kappa 0.357. Neither side is treated as human-annotated truth.

### 16. Why VADER instead of a large transformer?

It is lightweight, deterministic, appropriate for a reproducible portfolio baseline, and its lexicon limitations are easy to explain. Complexity was not the objective.

### 17. Did you actually run LDA?

Yes. I fit LDA and NMF for every k from 4 through 10 on the same fixed 30,000-row issue sample.

### 18. Why did NMF win?

NMF k=7 achieved NPMI 0.163, separation 0.938, and stability 1.000 versus LDA k=10 at 0.103, 0.752, and 0.326.

### 19. What did Topic × Sentiment show?

Billing/subscription contributed 23.33% of VADER-negative reviews, while a smaller bad-experience theme had the highest negative rate at 87.26%. Rate and volume imply different priorities.

### 20. Was the topic association statistically significant?

The chi-square p-value was below 0.001, but Cramer's V was only 0.139. Large samples make small associations detectable; this is not causality.

### Appendix: Are NMF topics root causes?

No. They are exploratory term groups requiring manual validation.

### Appendix: What is the A/B test claim?

Only that I designed a user-level payment-recovery experiment with a 24-hour primary metric, 7-day secondary metrics, guardrails, and a roughly 21K-user planning sample. It has not run.

### Appendix: What would make this deployable?

Timestamped outcomes, pre-outcome definitions, external/temporal validation, calibration, fairness review, and randomized interventions.
