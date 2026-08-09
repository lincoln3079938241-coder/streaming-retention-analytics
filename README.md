# Streaming Retention Analytics

**What:** a deliberately separated synthetic-churn benchmark and public-review diagnostic.  
**Why:** demonstrate how to audit a suspiciously high classifier score without fabricating a join between unrelated datasets.  
**Method:** entity-level stratified holdout, train-only preprocessing, five-fold CV, feature ablation, confusion matrix, and NMF review topics.  
**Result:** Random Forest reached **0.998 ROC-AUC** and **0.975 F1** on the synthetic table; removing the dominant engagement signals reduced AUC to **0.649**.

> **Validity warning:** the 5,000-row churn dataset is explicitly synthetic and engineered for churn modeling. It contains no timestamp or outcome cutoff. These metrics are a dataset benchmark—not Netflix production evidence and not a deployable retention estimate.

![Holdout ROC curves](figures/01_churn_model_roc.png)

## Model audit summary

| Check | Result |
|---|---|
| Target | Provided `churned` binary field; not constructed by this pipeline |
| Entity/ID | 5,000 unique customer IDs; ID excluded; no repeated customers |
| Duplicates | 0 exact rows; 0 duplicate feature rows excluding ID/target |
| Class balance | 2,485 retained / 2,515 churn; no extreme imbalance |
| Split | 3,500 train / 1,500 test, stratified random entity-level split |
| Preprocessing | Imputer, scaler, and encoder inside sklearn Pipeline; fit on training folds only |
| Temporal validation | Not possible: no timestamp or observation cutoff exists |
| Derived proxy | `avg_watch_time_per_day` matches `watch_hours/(last_login_days+1)` in 98.58% of rows and is excluded |
| Text leakage | None; reviews never enter the churn classifier |

## Primary holdout result

| Metric | Value |
|---|---:|
| Accuracy | 0.9753 |
| Precision | 0.9748 |
| Recall | 0.9761 |
| F1 | 0.9755 |
| ROC-AUC | 0.9975 |
| PR-AUC | 0.9977 |
| Confusion matrix | TN 727 · FP 19 · FN 18 · TP 736 |

Five-fold training CV ROC-AUC is 0.9956 ± 0.0004. This stability does **not** establish external validity; it only shows that random partitions of the same synthetic generator remain easy.

![Holdout confusion matrix](figures/07_model_confusion_matrix.png)

## Why the task is so easy

Watch hours and days since last login account for most Random Forest importance. When both are removed—along with the already excluded derived ratio—ROC-AUC falls from 0.998 to 0.649 and accuracy from 0.975 to 0.611. This is strong evidence that the synthetic generator intentionally separates churn classes through engagement variables. Because timing semantics are undocumented, post-outcome/proxy risk cannot be ruled out.

## Review track

The review table remains separate: 140,433 parsed Google Play reviews, 47.97% rated 1–2 stars, with five exploratory NMF themes from a fixed sample of 30,000 negative reviews. Topic names summarize top terms and are not validated root causes. The 7,789-title catalog is descriptive only.

## Reproduce

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt
.venv/Scripts/python src/pipeline.py --data-dir "PATH/TO/DATA" --output-dir .
```

See [NETFLIX_MODEL_AUDIT.md](NETFLIX_MODEL_AUDIT.md) for all 15 leakage checks and [DATA_NOTE.md](DATA_NOTE.md) for source licences.

## Limitations

Synthetic, intentionally engineered churn data; no observation timestamp; possible label-proxy/post-outcome risk; no external or temporal validation; no shared key between churn and reviews; rating bands rather than learned sentiment; exploratory topics. No real retention, revenue, or intervention impact is claimed.
