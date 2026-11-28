from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.api.types import is_datetime64_any_dtype
from scipy.stats import chi2_contingency


UNASSIGNED = "Unassigned"


def assign_topics(texts: pd.Series, vectorizer, model, labels: list[str]) -> pd.DataFrame:
    """Use a topic only when a review has vocabulary hits and a positive model weight."""
    size = len(texts)
    topic_ids = np.zeros(size, dtype=int)
    strengths = np.zeros(size, dtype=float)
    status = np.full(size, "model_unavailable" if model is None else "no_vocabulary", dtype=object)
    if size and model is not None:
        features = vectorizer.transform(texts)
        matched = np.flatnonzero(np.asarray(features.getnnz(axis=1)).ravel())
        # A zero row can yield a positive prior in LDA, so never pass it to the model.
        if matched.size:
            weights = model.transform(features[matched])
            strongest = weights.max(axis=1)
            status[matched] = "no_topic_weight"
            usable = np.isfinite(weights).all(axis=1) & (strongest > 0)
            assigned = matched[usable]
            topic_ids[assigned] = weights[usable].argmax(axis=1) + 1
            strengths[assigned] = strongest[usable]
            status[assigned] = "assigned"

    return pd.DataFrame({
        "topic_id": topic_ids,
        "topic_label": np.asarray([UNASSIGNED, *labels])[topic_ids],
        "topic_strength": strengths,
        "topic_assignment_status": status,
    }, index=texts.index)


def topic_coverage(reviews: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    assigned = reviews["topic_id"].ne(0)
    eligible = len(reviews)
    counts = reviews["topic_assignment_status"].value_counts()
    summary = {
        "eligible_reviews": eligible,
        "assigned_reviews": int(assigned.sum()),
        "unassigned_reviews": int((~assigned).sum()),
        "assignment_coverage": float(assigned.mean()) if eligible else None,
        "unassigned_by_reason": {str(reason): int(count) for reason, count in counts.items() if reason != "assigned"},
        "vader_negative_reviews": int(reviews["text_sentiment_label"].eq("Negative").sum()),
        "vader_negative_unassigned_reviews": int((~assigned & reviews["text_sentiment_label"].eq("Negative")).sum()),
    }

    # The main pipeline parses source timestamps to UTC with errors="coerce".
    # Ignore raw date strings, fabricated months and rows with unparseable dates.
    at = reviews.get("at")
    if at is not None and is_datetime64_any_dtype(at.dtype):
        month = at.dt.strftime("%Y-%m")
    else:
        month = pd.Series(None, index=reviews.index, dtype=object)
    timestamped = month.notna()
    monthly = (
        pd.DataFrame({"month": month[timestamped], "assigned": assigned[timestamped]})
        .groupby("month", as_index=False)
        .agg(eligible_reviews=("assigned", "size"), assigned_reviews=("assigned", "sum"))
    )
    monthly["unassigned_reviews"] = monthly["eligible_reviews"] - monthly["assigned_reviews"]
    monthly["assignment_coverage"] = monthly["assigned_reviews"] / monthly["eligible_reviews"]
    summary["reviews_with_parsed_timestamp"] = int(timestamped.sum())
    summary["reviews_excluded_from_monthly_coverage"] = int((~timestamped).sum())
    return summary, monthly


def topic_sentiment_association(reviews: pd.DataFrame) -> dict:
    """Limit the Topic × VADER test to reviews with an assigned model topic."""
    assigned = reviews.loc[reviews["topic_id"].ne(0)]
    contingency = pd.crosstab(assigned["topic_label"], assigned["text_sentiment_label"])
    rows = int(contingency.to_numpy().sum())
    report = {
        "test": "chi-square test of association: assigned model topic × VADER sentiment label",
        "rows": rows,
        "unassigned_excluded": len(reviews) - len(assigned),
        "chi_square": None,
        "degrees_of_freedom": None,
        "p_value": None,
        "cramers_v": None,
        "interpretation": "Descriptive association in scored public reviews. Statistical significance does not imply a causal product effect.",
    }
    if min(contingency.shape) < 2:
        report["status"] = "insufficient_assigned_topics_or_sentiment_classes"
        return report
    chi2, p_value, dof, _ = chi2_contingency(contingency)
    report.update(
        status="ok",
        chi_square=float(chi2),
        degrees_of_freedom=int(dof),
        p_value=float(p_value),
        cramers_v=float(np.sqrt((chi2 / rows) / (min(contingency.shape) - 1))),
    )
    return report

