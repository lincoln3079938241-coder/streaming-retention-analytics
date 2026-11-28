from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    cohen_kappa_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.decomposition import LatentDirichletAllocation, NMF
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from scipy.optimize import linear_sum_assignment
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from pandas.api.types import is_datetime64_any_dtype

if __package__:
    from .topic_assignment import assign_topics, topic_coverage, topic_sentiment_association
else:
    from topic_assignment import assign_topics, topic_coverage, topic_sentiment_association


COLORS = ["#E50914", "#221F1F", "#B81D24", "#F5F5F1", "#6C5CE7", "#2D9CDB"]
RANDOM_STATE = 42


def ensure_dirs(output_dir: Path) -> tuple[Path, Path]:
    figures = output_dir / "figures"
    results = output_dir / "results"
    figures.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    return figures, results


def savefig(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()


def model_metrics(y_true: pd.Series, pred: np.ndarray, prob: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, prob)),
        "pr_auc": float(average_precision_score(y_true, prob)),
    }


def build_preprocessor(frame: pd.DataFrame) -> ColumnTransformer:
    numeric = frame.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in frame.columns if c not in numeric]
    return ColumnTransformer(
        [
            ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
            ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), categorical),
        ],
        verbose_feature_names_out=True,
    )


def redact_excerpt(text: str, limit: int = 180) -> str:
    """Return a short anonymized excerpt without usernames or contact-like tokens."""
    value = re.sub(r"https?://\S+|www\.\S+", "[URL]", str(text), flags=re.IGNORECASE)
    value = re.sub(r"\b[\w.+-]+@[\w.-]+\.\w+\b", "[EMAIL]", value)
    value = re.sub(r"(?<!\w)@[A-Za-z0-9_]+", "[HANDLE]", value)
    value = re.sub(r"\b\d{6,}\b", "[NUMBER]", value)
    value = re.sub(r"\s+", " ", value).strip()
    return value[:limit] + ("…" if len(value) > limit else "")


def run_text_sentiment(reviews: pd.DataFrame, results: Path, figures: Path) -> tuple[pd.DataFrame, dict]:
    """Run VADER on real review text and compare it with rating-band proxies."""
    frame = reviews.copy()
    frame["content"] = frame["content"].fillna("").astype(str)
    analyzer = SentimentIntensityAnalyzer()
    compounds = [analyzer.polarity_scores(text)["compound"] if text.strip() else 0.0 for text in frame["content"]]
    frame["text_sentiment_score"] = np.asarray(compounds, dtype=float)
    frame["text_sentiment_label"] = np.select(
        [frame["text_sentiment_score"] <= -0.05, frame["text_sentiment_score"] >= 0.05],
        ["Negative", "Positive"],
        default="Neutral",
    )
    frame["sentiment_agreement"] = frame["text_sentiment_label"].eq(frame["rating_sentiment_proxy"])

    label_order = ["Negative", "Neutral", "Positive"]
    cm = pd.crosstab(
        pd.Categorical(frame["rating_sentiment_proxy"], categories=label_order, ordered=True),
        pd.Categorical(frame["text_sentiment_label"], categories=label_order, ordered=True),
        dropna=False,
    )
    cm.index.name = "rating_proxy"
    cm.columns.name = "vader_text"
    cm.to_csv(results / "sentiment_confusion_matrix.csv")
    agreement = float(frame["sentiment_agreement"].mean())
    kappa = float(cohen_kappa_score(frame["rating_sentiment_proxy"], frame["text_sentiment_label"], labels=label_order))

    examples = []
    example_specs = [
        ("High-star / negative text", "Positive", "Negative", True),
        ("Low-star / positive text", "Negative", "Positive", False),
    ]
    for kind, rating_label, text_label, ascending in example_specs:
        ascii_ratio = frame["content"].map(lambda text: sum(ord(ch) < 128 for ch in text) / max(1, len(text)))
        alpha_chars = frame["content"].str.count(r"[A-Za-z]")
        candidates = frame[
            frame["rating_sentiment_proxy"].eq(rating_label)
            & frame["text_sentiment_label"].eq(text_label)
            & frame["content"].str.len().between(30, 350)
            & (ascii_ratio >= 0.85)
            & (alpha_chars >= 25)
        ].sort_values("text_sentiment_score", ascending=ascending)
        for row in candidates.head(5).itertuples(index=False):
            examples.append({
                "pattern": kind,
                "star_score": float(row.score) if pd.notna(row.score) else None,
                "rating_sentiment_proxy": row.rating_sentiment_proxy,
                "text_sentiment_label": row.text_sentiment_label,
                "text_sentiment_score": float(row.text_sentiment_score),
                "anonymized_excerpt": redact_excerpt(row.content),
            })
    pd.DataFrame(examples).to_csv(results / "sentiment_disagreement_examples.csv", index=False)

    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    im = ax.imshow(cm.to_numpy(), cmap="Reds")
    for i in range(len(label_order)):
        for j in range(len(label_order)):
            value = int(cm.iloc[i, j])
            ax.text(j, i, f"{value:,}", ha="center", va="center",
                    color="white" if value > cm.to_numpy().max() / 2 else "#221F1F")
    ax.set_xticks(range(3), label_order)
    ax.set_yticks(range(3), label_order)
    ax.set_xlabel("VADER text sentiment")
    ax.set_ylabel("Star-rating sentiment proxy")
    ax.set_title(f"Text vs Rating Sentiment (agreement {agreement:.1%})")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    savefig(figures / "08_sentiment_agreement.png")

    text_shares = frame["text_sentiment_label"].value_counts(normalize=True)
    summary = {
        "method": "VADER compound sentiment on public review text",
        "thresholds": {"negative": "compound <= -0.05", "neutral": "-0.05 < compound < 0.05", "positive": "compound >= 0.05"},
        "reviews_scored": int(len(frame)),
        "agreement_with_rating_proxy": agreement,
        "cohen_kappa": kappa,
        "vader_label_share": {label: float(text_shares.get(label, 0)) for label in label_order},
        "rating_proxy_is_ground_truth": False,
        "limitations": [
            "Star bands are a comparison proxy, not human-annotated truth.",
            "VADER is lexicon-based and can miss sarcasm, context, mixed sentiment, and multilingual text.",
            "Disagreement examples are anonymized excerpts and retain the review source licence.",
        ],
    }
    (results / "sentiment_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return frame, summary


def topic_coherence_npmi(components: np.ndarray, matrix, top_n: int = 10) -> float:
    """Mean topic NPMI over top-term pairs using document co-occurrence."""
    binary = matrix.copy().tocsr()
    binary.data = np.ones_like(binary.data)
    n_docs = binary.shape[0]
    scores = []
    for component in components:
        indices = np.argsort(component)[-top_n:]
        sub = binary[:, indices]
        df = np.asarray(sub.sum(axis=0)).ravel()
        cooc = (sub.T @ sub).toarray()
        for i in range(len(indices)):
            for j in range(i + 1, len(indices)):
                if cooc[i, j] <= 0:
                    scores.append(-1.0)
                    continue
                p_i = df[i] / n_docs
                p_j = df[j] / n_docs
                p_ij = cooc[i, j] / n_docs
                scores.append(float(np.log(p_ij / (p_i * p_j)) / -np.log(p_ij)))
    return float(np.mean(scores)) if scores else float("nan")


def topic_separation(components: np.ndarray) -> float:
    normalized = components / np.linalg.norm(components, axis=1, keepdims=True).clip(min=1e-12)
    cosine = normalized @ normalized.T
    mask = ~np.eye(len(components), dtype=bool)
    return float(np.mean(1 - cosine[mask]))


def top_term_sets(components: np.ndarray, terms: np.ndarray, top_n: int = 10) -> list[set[str]]:
    return [set(terms[np.argsort(component)[-top_n:]]) for component in components]


def matched_topic_jaccard(reference: list[set[str]], candidate: list[set[str]]) -> float:
    similarity = np.zeros((len(reference), len(candidate)))
    for i, left in enumerate(reference):
        for j, right in enumerate(candidate):
            similarity[i, j] = len(left & right) / max(1, len(left | right))
    rows, cols = linear_sum_assignment(-similarity)
    return float(similarity[rows, cols].mean())


def label_topic(top_terms: list[str], topic_id: int) -> str:
    rules = [
        ("Overall negative experience", {"bad", "experience", "worst", "terrible", "poor", "hate"}),
        ("Playback & streaming", {"watch", "video", "play", "stream", "streaming", "download", "loading", "buffer", "quality"}),
        ("App reliability & updates", {"app", "update", "crash", "working", "work", "open", "error", "version", "device"}),
        ("Account access & support", {"account", "login", "sign", "password", "customer", "service", "support", "help"}),
        ("Billing & subscription value", {"pay", "payment", "subscription", "price", "money", "charge", "plan", "expensive", "free"}),
        ("Content catalog & discovery", {"movie", "movies", "series", "shows", "show", "content", "episodes", "season"}),
        ("Positive experience", {"good", "great", "love", "best", "amazing", "excellent", "nice"}),
    ]
    term_set = set(top_terms)
    label, overlap = "General review experience", 0
    for candidate, keywords in rules:
        score = len(term_set & keywords)
        if score > overlap:
            label, overlap = candidate, score
    return f"T{topic_id} · {label}"


def fit_topic_model(method: str, k: int, matrix, seed: int):
    if method == "NMF":
        model = NMF(n_components=k, init="nndsvdar", random_state=seed, max_iter=300)
    else:
        model = LatentDirichletAllocation(
            n_components=k, learning_method="online", max_iter=10,
            batch_size=1024, random_state=seed, n_jobs=-1,
        )
    weights = model.fit_transform(matrix)
    return model, weights


def write_topic_profiles(
    reviews: pd.DataFrame, topics: pd.DataFrame, results: Path, figures: Path
) -> tuple[pd.DataFrame, dict]:
    coverage, monthly_coverage = topic_coverage(reviews)
    (results / "topic_assignment_coverage.json").write_text(json.dumps(coverage, indent=2), encoding="utf-8")
    monthly_coverage.to_csv(results / "monthly_topic_coverage.csv", index=False)

    topic_sentiment = reviews.groupby(["topic_id", "topic_label"], as_index=False).agg(
        reviews=("content", "size"),
        mean_text_sentiment_score=("text_sentiment_score", "mean"),
        sentiment_score_std=("text_sentiment_score", "std"),
        vader_negative_share=("text_sentiment_label", lambda s: (s == "Negative").mean()),
        rating_text_disagreement_rate=("sentiment_agreement", lambda s: 1 - s.mean()),
        vader_negative_reviews=("text_sentiment_label", lambda s: int((s == "Negative").sum())),
        mean_topic_strength=("topic_strength", "mean"),
    )
    topic_sentiment["review_share"] = topic_sentiment["reviews"] / (len(reviews) or np.nan)
    topic_sentiment["negative_review_contribution"] = (
        topic_sentiment["vader_negative_reviews"] / (coverage["vader_negative_reviews"] or np.nan)
    )
    topic_sentiment = topic_sentiment.sort_values("vader_negative_share", ascending=False)
    topic_sentiment.to_csv(results / "topic_sentiment_summary.csv", index=False)

    significance = topic_sentiment_association(reviews)
    (results / "topic_sentiment_significance.json").write_text(json.dumps(significance, indent=2), encoding="utf-8")

    at = reviews.get("at")
    timestamped = (
        reviews.loc[at.notna()].assign(month=at.dt.strftime("%Y-%m"))
        if at is not None and is_datetime64_any_dtype(at.dtype)
        else reviews.iloc[:0].assign(month="")
    )
    monthly = timestamped.groupby(["month", "topic_id", "topic_label"], as_index=False).agg(
        reviews=("content", "size"),
        mean_text_sentiment_score=("text_sentiment_score", "mean"),
        vader_negative_share=("text_sentiment_label", lambda s: (s == "Negative").mean()),
    )
    monthly["meets_minimum_n"] = monthly["reviews"] >= 30
    monthly.to_csv(results / "monthly_topic_sentiment.csv", index=False)

    negative_topics = topic_sentiment[
        ["topic_label", "vader_negative_reviews", "negative_review_contribution", "topic_id"]
    ].merge(topics[["topic_id", "top_terms"]], on="topic_id", how="left")
    negative_topics.to_csv(results / "negative_review_topics.csv", index=False)

    for data, metric, filename, label, empty_message, color in (
        (
            negative_topics, "negative_review_contribution", "06_negative_review_topics.png",
            "Share of all VADER-negative reviews in eligible corpus (%)",
            "No VADER-negative reviews in the eligible corpus", COLORS[2],
        ),
        (
            topic_sentiment, "vader_negative_share", "09_topic_sentiment.png",
            "VADER-negative share within each group (%)",
            "No eligible reviews to profile", COLORS[0],
        ),
    ):
        plotted = data.dropna(subset=[metric]).sort_values(metric)
        fig, ax = plt.subplots(figsize=(9.2, 5.2))
        ax.set_title(f"Topic and Unassigned Reviews ({coverage['assigned_reviews']:,}/{len(reviews):,} assigned)")
        if plotted.empty:
            ax.text(0.5, 0.5, empty_message, ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
        else:
            colors = np.where(plotted["topic_id"].eq(0), "#686B76", color)
            ax.barh(plotted["topic_label"], plotted[metric] * 100, height=0.55, color=colors)
            ax.set_xlabel(label)
        savefig(figures / filename)

    return topic_sentiment, coverage


def report_unavailable_topics(
    reviews: pd.DataFrame, results: Path, figures: Path, sample_rows: int, reason: str
) -> tuple[pd.DataFrame, dict]:
    topics = pd.DataFrame(columns=["topic_id", "topic_label", "top_terms"])
    topics.to_csv(results / "topic_model_topics.csv", index=False)
    pd.DataFrame(columns=[
        "method", "k", "coherence_npmi", "topic_separation", "fit_metric", "fit_metric_name",
        "selection_score_within_method", "topic_stability", "portfolio_selected",
    ]).to_csv(results / "topic_model_comparison.csv", index=False)
    reviews = reviews.assign(**assign_topics(reviews["content"], None, None, []))
    profiles, coverage = write_topic_profiles(reviews, topics, results, figures)
    selection = {
        "status": "model_unavailable",
        "reason": reason,
        "winner_method": None,
        "winner_k": None,
        "eligible_topic_rows": len(reviews),
        "sample_rows": sample_rows,
        "assignment_coverage": coverage,
    }
    (results / "topic_model_selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    return profiles, selection


def run_topic_analysis(reviews: pd.DataFrame, results: Path, figures: Path) -> tuple[pd.DataFrame, dict]:
    """Compare LDA and NMF, select transparently, then profile Topic × Sentiment × Time."""
    all_valid = reviews[reviews["content"].str.strip().ne("")].copy()
    # Topic discovery stays focused on the pre-declared low-star issue corpus,
    # while VADER provides an independent text-sentiment dimension within it.
    valid = all_valid[all_valid["rating_sentiment_proxy"].eq("Negative")].copy()
    sample = valid.sample(min(30_000, len(valid)), random_state=RANDOM_STATE)
    vectorizer_kwargs = dict(stop_words="english", max_df=0.90, min_df=20, max_features=2500, ngram_range=(1, 2))
    count_vectorizer = CountVectorizer(**vectorizer_kwargs)
    tfidf_vectorizer = TfidfVectorizer(**vectorizer_kwargs)
    if sample.empty:
        return report_unavailable_topics(valid, results, figures, 0, "No eligible low-star reviews")
    try:
        X_count = count_vectorizer.fit_transform(sample["content"])
    except ValueError as exc:
        # With fixed vectorizer settings and normalized string input, this signals
        # an empty candidate vocabulary or impossible document-frequency cutoffs.
        return report_unavailable_topics(valid, results, figures, len(sample), str(exc))
    max_k = min(10, *X_count.shape)
    if max_k < 4:
        return report_unavailable_topics(valid, results, figures, len(sample), "Fewer than four eligible terms")
    candidate_k = range(4, max_k + 1)
    X_tfidf = tfidf_vectorizer.fit_transform(sample["content"])
    vectors = {"LDA": (count_vectorizer, X_count), "NMF": (tfidf_vectorizer, X_tfidf)}

    rows, fitted = [], {}
    for method in ["LDA", "NMF"]:
        vectorizer, matrix = vectors[method]
        terms = vectorizer.get_feature_names_out()
        binary_for_coherence = CountVectorizer(
            vocabulary=vectorizer.vocabulary_, binary=True, stop_words="english", ngram_range=(1, 2)
        ).transform(sample["content"])
        for k in candidate_k:
            model, weights = fit_topic_model(method, k, matrix, RANDOM_STATE)
            coherence = topic_coherence_npmi(model.components_, binary_for_coherence)
            separation = topic_separation(model.components_)
            fit_metric = float(model.perplexity(matrix)) if method == "LDA" else float(model.reconstruction_err_)
            rows.append({
                "method": method,
                "k": k,
                "coherence_npmi": coherence,
                "topic_separation": separation,
                "fit_metric": fit_metric,
                "fit_metric_name": "perplexity" if method == "LDA" else "reconstruction_error",
            })
            fitted[(method, k)] = (model, weights)
    comparison = pd.DataFrame(rows)
    comparison["selection_score_within_method"] = comparison["coherence_npmi"] + 0.25 * comparison["topic_separation"] - 0.005 * (comparison["k"] - 4)
    selected = comparison.sort_values(["method", "selection_score_within_method"], ascending=[True, False]).groupby("method", as_index=False).first()

    stability_by_method = {}
    for method in ["LDA", "NMF"]:
        selected_k = int(selected.loc[selected["method"] == method, "k"].iloc[0])
        vectorizer, matrix = vectors[method]
        terms = vectorizer.get_feature_names_out()
        base_model = fitted[(method, selected_k)][0]
        reference = top_term_sets(base_model.components_, terms)
        replicate_scores = []
        for seed in [52, 62]:
            model, _ = fit_topic_model(method, selected_k, matrix, seed)
            replicate_scores.append(matched_topic_jaccard(reference, top_term_sets(model.components_, terms)))
        stability_by_method[method] = float(np.mean(replicate_scores))
        comparison.loc[(comparison["method"] == method) & (comparison["k"] == selected_k), "topic_stability"] = stability_by_method[method]

    finalists = selected.copy()
    finalists["topic_stability"] = finalists["method"].map(stability_by_method)
    finalists["cross_method_score"] = (
        0.55 * ((finalists["coherence_npmi"] + 1) / 2)
        + 0.30 * finalists["topic_stability"]
        + 0.15 * finalists["topic_separation"]
    )
    winner = finalists.sort_values("cross_method_score", ascending=False).iloc[0]
    winner_method, winner_k = str(winner["method"]), int(winner["k"])
    comparison["selected_within_method"] = False
    for row in selected.itertuples(index=False):
        comparison.loc[(comparison["method"] == row.method) & (comparison["k"] == row.k), "selected_within_method"] = True
    comparison["portfolio_selected"] = (comparison["method"] == winner_method) & (comparison["k"] == winner_k)
    comparison.to_csv(results / "topic_model_comparison.csv", index=False)

    vectorizer, _ = vectors[winner_method]
    winner_model = fitted[(winner_method, winner_k)][0]
    terms = vectorizer.get_feature_names_out()
    topic_rows = []
    labels = []
    for idx, component in enumerate(winner_model.components_, 1):
        top_terms = terms[np.argsort(component)[-10:][::-1]].tolist()
        label = label_topic(top_terms, idx)
        labels.append(label)
        topic_rows.append({"topic_id": idx, "topic_label": label, "top_terms": ", ".join(top_terms)})
    topics = pd.DataFrame(topic_rows)
    topics.to_csv(results / "topic_model_topics.csv", index=False)

    valid = valid.assign(**assign_topics(valid["content"], vectorizer, winner_model, labels))
    topic_sentiment, coverage = write_topic_profiles(valid, topics, results, figures)

    selection = {
        "topic_corpus": "Reviews rated 1–2 stars with non-empty text; VADER labels are analyzed independently within this issue-focused corpus",
        "eligible_topic_rows": int(len(valid)),
        "sample_rows": int(len(sample)),
        "candidate_k": list(candidate_k),
        "assignment_coverage": coverage,
        "winner_method": winner_method,
        "winner_k": winner_k,
        "winner_coherence_npmi": float(winner["coherence_npmi"]),
        "winner_topic_separation": float(winner["topic_separation"]),
        "winner_topic_stability": float(winner["topic_stability"]),
        "winner_cross_method_score": float(winner["cross_method_score"]),
        "finalists": finalists.to_dict(orient="records"),
        "selection_rule": "Within each method: NPMI coherence + 0.25×separation with a small complexity penalty; across finalists: 55% rescaled coherence, 30% matched top-term stability, 15% separation.",
        "time_analysis": "Monthly topic/sentiment and assignment coverage use only parsed timestamps. Topic-months below 30 reviews are flagged.",
        "assignment_note": "Unassigned is included in corpus shares and excluded from the Topic × VADER association test.",
        "limitations": "Topics are exploratory summaries of the low-star issue corpus. VADER labels are model outputs, not human truth, and topic-sentiment association is not causal.",
    }
    (results / "topic_model_selection.json").write_text(json.dumps(selection, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    return topic_sentiment, selection


def main() -> None:
    parser = argparse.ArgumentParser(description="Netflix retention and review intelligence")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    data_dir = Path(args.data_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    figures, results = ensure_dirs(output_dir)
    plt.style.use("seaborn-v0_8-whitegrid")

    churn = pd.read_csv(data_dir / "netflix_customer_churn.csv")
    reviews = pd.read_csv(data_dir / "netflix_reviews.csv", low_memory=False)
    titles = pd.read_csv(data_dir / "Netflix Dataset.csv", low_memory=False)

    target = "churned"
    # avg_watch_time_per_day is a deterministic/redundant ratio of watch_hours and
    # last_login_days in this synthetic dataset. Excluding it makes the public
    # benchmark less dependent on an engineered label proxy.
    excluded_model_fields = [target, "customer_id", "avg_watch_time_per_day"]
    drop_cols = excluded_model_fields
    X = churn.drop(columns=[c for c in drop_cols if c in churn.columns])
    y = pd.to_numeric(churn[target], errors="coerce").astype(int)
    preprocessor = build_preprocessor(X)
    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=500,
            min_samples_leaf=4,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    metric_rows = []
    fitted = {}
    roc_payload = {}
    prediction_payload = {}
    for name, estimator in models.items():
        pipe = Pipeline([("prep", preprocessor), ("model", estimator)])
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        pipe.fit(X_train, y_train)
        prob = pipe.predict_proba(X_test)[:, 1]
        pred = (prob >= 0.5).astype(int)
        row = {"model": name, **model_metrics(y_test, pred, prob), "cv_roc_auc_mean": float(cv_auc.mean()), "cv_roc_auc_std": float(cv_auc.std())}
        metric_rows.append(row)
        fitted[name] = pipe
        roc_payload[name] = roc_curve(y_test, prob)
        prediction_payload[name] = {"prob": prob, "pred": pred}
    metrics = pd.DataFrame(metric_rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)
    metrics.to_csv(results / "churn_model_metrics.csv", index=False)
    best_name = metrics.loc[0, "model"]
    best = fitted[best_name]
    best_pred = prediction_payload[best_name]["pred"]
    best_prob = prediction_payload[best_name]["prob"]
    cm = confusion_matrix(y_test, best_pred, labels=[0, 1])
    pd.DataFrame(
        cm,
        index=["actual_0", "actual_1"],
        columns=["predicted_0", "predicted_1"],
    ).to_csv(results / "churn_confusion_matrix.csv")

    # Sensitivity check: remove the two dominant engagement signals. The sharp
    # performance drop documents how much this synthetic task is driven by its
    # engineered behavioral separation.
    ablation_drop = [c for c in ["watch_hours", "last_login_days"] if c in X.columns]
    X_train_ablation = X_train.drop(columns=ablation_drop)
    X_test_ablation = X_test.drop(columns=ablation_drop)
    ablation = Pipeline([
        ("prep", build_preprocessor(X_train_ablation)),
        ("model", RandomForestClassifier(
            n_estimators=500,
            min_samples_leaf=4,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )),
    ])
    ablation.fit(X_train_ablation, y_train)
    ablation_prob = ablation.predict_proba(X_test_ablation)[:, 1]
    ablation_pred = (ablation_prob >= 0.5).astype(int)
    ablation_metrics = {
        "model": "Random Forest without watch_hours, last_login_days, or derived avg_watch_time_per_day",
        **model_metrics(y_test, ablation_pred, ablation_prob),
    }
    pd.DataFrame([ablation_metrics]).to_csv(results / "churn_behavior_ablation.csv", index=False)

    derived_formula_match = float(
        (
            (churn["watch_hours"] / (churn["last_login_days"] + 1)).round(2)
            == churn["avg_watch_time_per_day"]
        ).mean()
    )
    split_audit = {
        "target": target,
        "target_source": "provided binary column; not constructed by this pipeline",
        "total_rows": int(len(churn)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "overall_class_counts": {str(k): int(v) for k, v in y.value_counts().sort_index().items()},
        "train_class_counts": {str(k): int(v) for k, v in y_train.value_counts().sort_index().items()},
        "test_class_counts": {str(k): int(v) for k, v in y_test.value_counts().sort_index().items()},
        "unique_customer_ids": int(churn["customer_id"].nunique()),
        "duplicate_customer_ids": int(churn["customer_id"].duplicated().sum()),
        "exact_duplicate_rows": int(churn.duplicated().sum()),
        "exact_duplicate_feature_rows_excluding_id_and_target": int(churn.drop(columns=["customer_id", target]).duplicated().sum()),
        "model_features": X.columns.tolist(),
        "excluded_fields": excluded_model_fields,
        "derived_avg_watch_time_formula_match_rate": derived_formula_match,
        "preprocessing_scope": "imputer, scaler, and encoder are inside sklearn Pipeline and fit on training folds only",
        "entity_split": "one row per unique customer; no repeated entity available for group split",
        "temporal_split": "not possible: churn table contains no timestamp or observation/cutoff date",
        "nlp_target_overlap": "none: review text is analyzed separately and never enters the churn classifier",
        "primary_confusion_matrix": {
            "tn": int(cm[0, 0]), "fp": int(cm[0, 1]), "fn": int(cm[1, 0]), "tp": int(cm[1, 1])
        },
        "behavior_ablation": ablation_metrics,
    }
    (results / "model_split_audit.json").write_text(
        json.dumps(split_audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    for color, (name, (fpr, tpr, _)) in zip(COLORS, roc_payload.items()):
        auc_value = metrics.loc[metrics["model"] == name, "roc_auc"].iloc[0]
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc_value:.3f})", color=color, linewidth=2)
    ax.plot([0, 1], [0, 1], "--", color="#888888")
    ax.set(title="Churn Model ROC Curves", xlabel="False positive rate", ylabel="True positive rate")
    ax.legend(frameon=False)
    savefig(figures / "01_churn_model_roc.png")

    feature_names = best.named_steps["prep"].get_feature_names_out()
    model = best.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        importance = model.feature_importances_
    else:
        importance = np.abs(model.coef_[0])
    importance_df = pd.DataFrame({"feature": feature_names, "importance": importance}).sort_values("importance", ascending=False)
    importance_df.to_csv(results / "churn_feature_importance.csv", index=False)
    top_imp = importance_df.head(15).sort_values("importance")
    fig, ax = plt.subplots(figsize=(8, 5.4))
    ax.barh(top_imp["feature"].str.replace(r"^(num|cat)__", "", regex=True), top_imp["importance"], color=COLORS[0])
    ax.set(title=f"Top Churn Signals: {best_name}", xlabel="Model importance", ylabel="")
    savefig(figures / "02_churn_feature_importance.png")

    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    im = ax.imshow(cm, cmap="Reds")
    for row in range(2):
        for col in range(2):
            ax.text(col, row, f"{cm[row, col]:,}", ha="center", va="center", fontsize=14,
                    color="white" if cm[row, col] > cm.max() / 2 else "#221F1F")
    ax.set_xticks([0, 1], ["Predicted retained", "Predicted churn"])
    ax.set_yticks([0, 1], ["Actual retained", "Actual churn"])
    ax.set_title(f"{best_name} Holdout Confusion Matrix")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    savefig(figures / "07_model_confusion_matrix.png")

    churn_plot = churn.copy()
    churn_plot["last_login_band"] = pd.cut(
        churn_plot["last_login_days"], bins=[-1, 3, 7, 14, 30, np.inf], labels=["0-3", "4-7", "8-14", "15-30", "31+"]
    )
    churn_by_login = churn_plot.groupby("last_login_band", observed=True)[target].agg(["mean", "count"]).reset_index()
    churn_by_login.to_csv(results / "churn_by_last_login.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.bar(churn_by_login["last_login_band"].astype(str), churn_by_login["mean"] * 100, color=COLORS[0])
    ax.set(title="Churn Rate by Days Since Last Login", xlabel="Days since last login", ylabel="Churn rate (%)")
    savefig(figures / "03_churn_by_last_login.png")

    reviews["score"] = pd.to_numeric(reviews["score"], errors="coerce")
    reviews["rating_sentiment_proxy"] = np.select(
        [reviews["score"] <= 2, reviews["score"] == 3, reviews["score"] >= 4],
        ["Negative", "Neutral", "Positive"],
        default="Unknown",
    )
    rating_counts = reviews["score"].value_counts().sort_index()
    rating_counts.rename_axis("score").reset_index(name="reviews").to_csv(results / "review_score_distribution.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4.4))
    ax.bar(rating_counts.index.astype(str), rating_counts.values, color=[COLORS[0], COLORS[2], "#888888", "#46A758", "#0B6E4F"])
    ax.set(title="Netflix App Review Score Distribution", xlabel="Star score", ylabel="Reviews")
    savefig(figures / "04_review_score_distribution.png")

    reviews["at"] = pd.to_datetime(reviews["at"], errors="coerce", utc=True)
    reviews["month"] = reviews["at"].dt.to_period("M").astype(str)
    monthly = (
        reviews.dropna(subset=["at"])
        .groupby("month")
        .agg(avg_score=("score", "mean"), review_count=("reviewId", "count"), negative_share=("rating_sentiment_proxy", lambda s: (s == "Negative").mean()))
        .reset_index()
    )
    monthly.to_csv(results / "monthly_review_trend.csv", index=False)
    recent_monthly = monthly.tail(36)
    fig, ax1 = plt.subplots(figsize=(10, 4.8))
    ax2 = ax1.twinx()
    ax1.plot(recent_monthly["month"], recent_monthly["avg_score"], color=COLORS[0], marker="o", label="Average score")
    ax2.bar(recent_monthly["month"], recent_monthly["review_count"], color="#D9D9D9", alpha=0.6, label="Review count")
    ax1.set(title="Monthly Review Quality and Volume", xlabel="Month", ylabel="Average score")
    ax2.set_ylabel("Review count")
    ax1.tick_params(axis="x", rotation=70)
    savefig(figures / "05_monthly_review_trend.png")

    reviews, sentiment_summary = run_text_sentiment(reviews, results, figures)
    topic_sentiment, topic_selection = run_topic_analysis(reviews, results, figures)

    content_mix = titles["Category"].fillna("Unknown").value_counts().rename_axis("category").reset_index(name="titles")
    content_mix.to_csv(results / "content_mix.csv", index=False)
    sentiment_counts = reviews["rating_sentiment_proxy"].value_counts(normalize=True)
    headline = {
        "dataset": {
            "churn_customers": int(len(churn)),
            "reviews": int(len(reviews)),
            "catalog_titles": int(len(titles)),
            "churn_rate": float(y.mean()),
        },
        "churn_model": {
            "best_model": best_name,
            "best_test_metrics": metrics.iloc[0].to_dict(),
            "confusion_matrix": split_audit["primary_confusion_matrix"],
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_class_counts": split_audit["train_class_counts"],
            "test_class_counts": split_audit["test_class_counts"],
            "excluded_derived_feature": "avg_watch_time_per_day",
            "behavior_ablation": ablation_metrics,
            "models_compared": int(len(metrics)),
            "validation": "stratified random entity-level 70/30 holdout plus 5-fold CV on training data; temporal validation unavailable because no timestamp exists",
        },
        "review_analytics": {
            "rating_proxy_negative_share": float(sentiment_counts.get("Negative", 0)),
            "rating_proxy_neutral_share": float(sentiment_counts.get("Neutral", 0)),
            "rating_proxy_positive_share": float(sentiment_counts.get("Positive", 0)),
            "vader_sentiment": sentiment_summary,
            "topic_model": topic_selection,
            "topic_sentiment_rows": int(len(topic_sentiment)),
        },
        "limitations": [
            "The churn table and review table have no shared user key and were not joined.",
            "VADER text sentiment is compared with star-rating bands, but neither is treated as human-annotated ground truth.",
            "LDA/NMF topics and Topic × Sentiment tests are exploratory corpus associations, not causal attribution.",
            "The 5,000-row churn dataset is synthetic and intentionally engineered for churn modeling; it does not represent Netflix internal production data.",
            "No observation timestamp exists, so post-outcome leakage and temporal generalization cannot be ruled out.",
            "The redundant avg_watch_time_per_day feature is excluded, yet watch_hours and last_login_days still make the synthetic classes unusually separable.",
        ],
    }
    (results / "headline_metrics.json").write_text(json.dumps(headline, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print(json.dumps(headline, indent=2, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
