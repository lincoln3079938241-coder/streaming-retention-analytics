from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.decomposition import NMF
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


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
    reviews["sentiment"] = np.select(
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
        .agg(avg_score=("score", "mean"), review_count=("reviewId", "count"), negative_share=("sentiment", lambda s: (s == "Negative").mean()))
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

    negative = reviews.loc[(reviews["sentiment"] == "Negative") & reviews["content"].notna(), "content"].astype(str)
    if len(negative) > 30_000:
        negative = negative.sample(30_000, random_state=42)
    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_df=0.90,
        min_df=20,
        max_features=2500,
        ngram_range=(1, 2),
    )
    X_text = vectorizer.fit_transform(negative)
    nmf = NMF(n_components=5, init="nndsvda", random_state=42, max_iter=400)
    weights = nmf.fit_transform(X_text)
    terms = vectorizer.get_feature_names_out()
    topic_rows = []
    assigned = weights.argmax(axis=1)
    for topic_id, component in enumerate(nmf.components_, 1):
        top_terms = terms[np.argsort(component)[-10:][::-1]].tolist()
        topic_rows.append({
            "topic": f"Topic {topic_id}",
            "top_terms": ", ".join(top_terms),
            "documents": int((assigned == topic_id - 1).sum()),
            "share_pct": float((assigned == topic_id - 1).mean() * 100),
        })
    topics = pd.DataFrame(topic_rows).sort_values("share_pct", ascending=False)
    topics.to_csv(results / "negative_review_topics.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    labels = [f"{r.topic}: {r.top_terms.split(', ')[0]}" for r in topics.itertuples()]
    ax.barh(labels[::-1], topics["share_pct"].to_numpy()[::-1], color=COLORS[2])
    ax.set(title="Negative Review Topic Prevalence", xlabel="Share of modeled negative reviews (%)", ylabel="")
    savefig(figures / "06_negative_review_topics.png")

    content_mix = titles["Category"].fillna("Unknown").value_counts().rename_axis("category").reset_index(name="titles")
    content_mix.to_csv(results / "content_mix.csv", index=False)
    sentiment_counts = reviews["sentiment"].value_counts(normalize=True)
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
            "negative_share": float(sentiment_counts.get("Negative", 0)),
            "neutral_share": float(sentiment_counts.get("Neutral", 0)),
            "positive_share": float(sentiment_counts.get("Positive", 0)),
            "negative_reviews_used_for_topic_model": int(len(negative)),
            "topics": int(len(topics)),
        },
        "limitations": [
            "The churn table and review table have no shared user key and were not joined.",
            "Review sentiment is defined from star scores; NMF is exploratory topic discovery, not causal attribution.",
            "The 5,000-row churn dataset is synthetic and intentionally engineered for churn modeling; it does not represent Netflix internal production data.",
            "No observation timestamp exists, so post-outcome leakage and temporal generalization cannot be ruled out.",
            "The redundant avg_watch_time_per_day feature is excluded, yet watch_hours and last_login_days still make the synthetic classes unusually separable.",
        ],
    }
    (results / "headline_metrics.json").write_text(json.dumps(headline, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print(json.dumps(headline, indent=2, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
