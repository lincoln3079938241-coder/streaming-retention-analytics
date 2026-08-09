# Resume Evidence Matrix — Streaming Wave 1

| Claim | Evidence | Status | Resume boundary |
|---|---|---|---|
| Synthetic churn benchmark | 5,000 rows; holdout AUC 0.9975, F1 0.9755 | GREEN | Dataset benchmark, not Netflix production |
| Behavior feature analysis | AUC 0.6490 after watch/login ablation | GREEN | Generator reliance, not causal churn drivers |
| NLP sentiment | VADER scores/labels for 140,433 reviews | GREEN | Lexicon model, not human truth |
| Sentiment agreement | 61.20% agreement, κ=0.357, confusion matrix/examples | GREEN | Rating bands are a proxy |
| LDA | k=4–10 genuinely run; best k=10 metrics exported | GREEN | Compared model, not selected model |
| NMF | k=4–10 run; selected k=7 | GREEN | Exploratory issue themes |
| Topic modeling | NPMI, separation, stability and top terms exported | GREEN | Corpus summary, not root cause |
| Negative feedback | Billing contributes 23.33%; highest-rate theme 87.26% | GREEN | Low-star issue corpus only |
| Topic × Sentiment × Time | 67,358 rows; 86 months; minimum-n flag | GREEN | No unsupported trend claim |
| Significance testing | χ²=2,596.23; p<0.001; Cramér's V=0.139 | GREEN | Association, not causality |
| A/B experiment design | Metrics, MDE, power, sample and guardrails specified | GREEN | Design only; no result/uplift |
| Retention uplift | No real experiment or longitudinal cohort | RED | Do not claim |
| Text-enhanced churn / user join | No shared user key | RED | Permanently prohibited |

Every technical term recommended in `RESUME_BULLETS_V3.md` is GREEN.
