# Streaming Retention Analytics

**What:** a deliberately separated synthetic-churn benchmark and public-review diagnostic.  
**Why:** demonstrate how to audit a suspiciously high classifier score without fabricating a join between unrelated datasets.  
**Method:** entity-level stratified holdout, train-only preprocessing, feature ablation, VADER text sentiment, LDA-vs-NMF topic selection, Topic × Sentiment, and an experiment design—not an experiment result.
**Result:** Random Forest reached **0.998 ROC-AUC** and **0.975 F1** on the synthetic table; removing dominant engagement signals reduced AUC to **0.649**. Across 140,433 public reviews, VADER agreed with the star-rating proxy **61.20%** of the time. NMF k=7 outperformed the best LDA candidate on the declared selection rule.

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

### Audit the 0.5 threshold

The [public decision audit](results/churn_decision_audit.json) recomputes accuracy, precision, recall, and F1 from the 1,500 published confusion counts and checks them against the model table. At the 0.5 decision threshold, recall is **97.61%** (736/754) and the false-positive rate is **2.55%** (19/746). Their 95% Wilson intervals are **96.26–98.48%** and **1.64–3.94%**. These intervals describe binomial uncertainty within the fixed synthetic holdout. Its positive-class prevalence is **50.27%**, the no-skill average-precision baseline. Average precision and ROC-AUC are taken from the ranking artifact because confusion counts alone cannot recover them.

Run `python src/audit_churn_report.py` to generate the report from the public CSVs. Add `--results-dir PATH/TO/RERUN/results` to check a new pipeline output. The script uses the Python standard library.

![Holdout confusion matrix](figures/07_model_confusion_matrix.png)

## Why the task is so easy

Watch hours and days since last login account for most Random Forest importance. When both are removed—along with the already excluded derived ratio—ROC-AUC falls from 0.998 to 0.649 and accuracy from 0.975 to 0.611. This is strong evidence that the synthetic generator intentionally separates churn classes through engagement variables. Because timing semantics are undocumented, post-outcome/proxy risk cannot be ruled out.

## Review sentiment track

The review table remains separate: 140,433 parsed Google Play reviews, 47.97% rated 1–2 stars. VADER scores review text independently of the rating-band proxy. Exact three-class agreement is **61.20%** and Cohen's κ is **0.357**. This is model-to-proxy comparison—not accuracy against human labels. Anonymized disagreement excerpts show why star ratings, multilingual text, emoji, sarcasm, and mixed sentiment need manual review.

![Text sentiment versus rating proxy](figures/08_sentiment_agreement.png)

## LDA vs NMF topic selection

Topic discovery uses a fixed 30,000-row sample from 67,358 non-empty 1–2-star reviews. Candidate k=4–10 is compared on NPMI coherence, topic separation, and matched top-term stability across random seeds.

| Best candidate | k | NPMI coherence | Separation | Stability |
|---|---:|---:|---:|---:|
| LDA | 10 | 0.103 | 0.752 | 0.326 |
| **NMF** | **7** | **0.163** | **0.938** | **1.000** |

NMF k=7 produced stronger coherence, higher stability and clearer separation, which supports using its themes in the diagnostic.

## Topic × Sentiment × Time

The archived run assigns all 67,358 low-star reviews to seven issue themes. It applied the top-weight rule to every row, including rows without usable topic evidence. **Billing & subscription value** is the largest contributor to VADER-negative feedback: 7,962 negative reviews, **23.33%** of all VADER-negative reviews in the issue corpus, with a **54.90%** negative share. A smaller “bad experience” theme has the highest negative rate (**87.26%**) but contributes only **5.78%**, so scale and rate lead to different priorities.

In that archived run, a chi-square test finds topic assignment associated with VADER label (χ²=2,596.23, p<0.001), but effect size is modest (Cramér's V=0.139) and does not imply causality. Monthly Topic × Sentiment is exported for 2018-09 to 2025-10; topic-months below 30 reviews are flagged and no manufactured trend is claimed.

![Topic sentiment diagnostic](figures/09_topic_sentiment.png)

The review evidence supports a **payment-recovery experiment design** with a pre-specified 24-hour recovery metric and guardrails. No experiment was run and no uplift is reported. The 7,789-title catalog remains descriptive only.

### Unassigned topic coverage

The updated pipeline reports a review as **Unassigned** when its text has no model-vocabulary hits,
when its topic weights have no positive finite signal, or when the eligible corpus cannot support model fitting.
For a new run, topic and Unassigned review shares use all eligible non-empty 1–2-star reviews. Negative contribution
shares use all VADER-negative reviews in that same corpus. The association test uses assigned reviews only.

A new run writes overall counts and reasons to `results/topic_assignment_coverage.json` and monthly coverage to
`results/monthly_topic_coverage.csv`. Monthly counts use parsed UTC review timestamps. The overall report counts
the rows excluded from the monthly breakdown. The archived figures and metrics above are from the original run.
The original review snapshot is needed to quantify how many of those rows would now be unassigned.

The synthetic regression tests fit both LDA and NMF. They check vocabulary misses, zero-weight predictions,
count conservation, missing timestamps, and the association test denominator.

## Reproduce

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt
.venv/Scripts/python src/pipeline.py --data-dir "PATH/TO/DATA" --output-dir rerun
.venv/Scripts/python -m unittest discover -s tests -v
```

See [NETFLIX_MODEL_AUDIT.md](NETFLIX_MODEL_AUDIT.md) for all 15 leakage checks, [EXPERIMENT_DESIGN.md](EXPERIMENT_DESIGN.md) for the unexecuted A/B design, and [DATA_NOTE.md](DATA_NOTE.md) for source licences.

## Limitations

Synthetic, intentionally engineered churn data; no churn observation timestamp; possible label-proxy/post-outcome risk; no external or temporal churn validation; no shared key between churn and reviews; VADER is lexicon-based and not human truth; topics and significance tests are exploratory associations. No real retention, revenue, experiment result, or intervention impact is claimed.
