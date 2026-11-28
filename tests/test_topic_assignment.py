import unittest

import numpy as np
import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation, NMF
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from src.topic_assignment import UNASSIGNED, assign_topics, topic_coverage, topic_sentiment_association


TRAIN = [
    "stream playback buffering", "stream video playback", "video playback buffering",
    "billing charge refund", "billing payment charge", "payment refund billing",
]
LABELS = ["Topic 1", "Topic 2"]


class TopicAssignmentTests(unittest.TestCase):
    def test_fitted_models_leave_out_of_vocabulary_reviews_unassigned(self):
        texts = pd.Series(["xylophone zephyr", "video buffering", "billing refund"], index=[30, 10, 20])
        estimators = (
            (TfidfVectorizer(), NMF(n_components=2, init="nndsvda", random_state=42)),
            (CountVectorizer(), LatentDirichletAllocation(n_components=2, random_state=42)),
        )
        for vectorizer, model in estimators:
            with self.subTest(model=type(model).__name__):
                model.fit(vectorizer.fit_transform(TRAIN))
                assigned = assign_topics(texts, vectorizer, model, LABELS)
                self.assertEqual(assigned.index.to_list(), [30, 10, 20])
                self.assertEqual(assigned.loc[30, "topic_id"], 0)
                self.assertEqual(assigned.loc[30, "topic_label"], UNASSIGNED)
                self.assertEqual(assigned.loc[30, "topic_assignment_status"], "no_vocabulary")
                self.assertTrue(assigned.loc[[10, 20], "topic_id"].gt(0).all())

    def test_vocab_hit_with_no_positive_weight_stays_unassigned(self):
        class ZeroWeightModel:
            def transform(self, features):
                return np.zeros((features.shape[0], len(LABELS)))

        vectorizer = TfidfVectorizer().fit(TRAIN)
        assigned = assign_topics(pd.Series(["video playback"]), vectorizer, ZeroWeightModel(), LABELS)
        self.assertEqual(assigned["topic_assignment_status"].to_list(), ["no_topic_weight"])
        self.assertEqual(assigned["topic_id"].to_list(), [0])

    def test_empty_or_unfitted_model_never_calls_vectorizer(self):
        empty = assign_topics(pd.Series([], dtype=str), None, object(), LABELS)
        self.assertTrue(empty.empty)
        assigned = assign_topics(pd.Series(["video playback"]), None, None, [])
        self.assertEqual(assigned["topic_assignment_status"].to_list(), ["model_unavailable"])
        self.assertEqual(assigned["topic_label"].to_list(), [UNASSIGNED])

    def test_coverage_includes_every_eligible_review_and_only_parsed_months(self):
        reviews = pd.DataFrame({
            "topic_id": [1, 0, 2],
            "topic_assignment_status": ["assigned", "no_vocabulary", "assigned"],
            "text_sentiment_label": ["Positive", "Negative", "Negative"],
            "at": pd.to_datetime(["2024-01-01", "2024-01-02", "bad"], errors="coerce", utc=True),
        })
        summary, monthly = topic_coverage(reviews)
        self.assertEqual(summary["eligible_reviews"], 3)
        self.assertEqual(summary["assigned_reviews"] + summary["unassigned_reviews"], 3)
        self.assertAlmostEqual(summary["assignment_coverage"], 2 / 3)
        self.assertEqual(summary["unassigned_by_reason"], {"no_vocabulary": 1})
        self.assertEqual(summary["vader_negative_unassigned_reviews"], 1)
        self.assertEqual(summary["reviews_excluded_from_monthly_coverage"], 1)
        self.assertEqual(monthly["month"].to_list(), ["2024-01"])
        self.assertEqual(monthly["eligible_reviews"].to_list(), [2])
        self.assertEqual(monthly["assignment_coverage"].to_list(), [0.5])

    def test_missing_parsed_timestamps_and_empty_corpus(self):
        raw_timestamps = pd.DataFrame({
            "topic_id": [0], "topic_assignment_status": ["model_unavailable"],
            "text_sentiment_label": ["Neutral"], "at": ["2024-01-01"],
        })
        summary, monthly = topic_coverage(raw_timestamps)
        self.assertEqual(summary["reviews_with_parsed_timestamp"], 0)
        self.assertTrue(monthly.empty)
        summary, monthly = topic_coverage(raw_timestamps.iloc[:0])
        self.assertIsNone(summary["assignment_coverage"])
        self.assertEqual(summary["eligible_reviews"], 0)
        self.assertTrue(monthly.empty)

    def test_topic_sentiment_association_uses_only_assigned_reviews(self):
        reviews = pd.DataFrame({
            "topic_id": [1, 1, 2, 2, 0],
            "topic_label": ["Topic 1", "Topic 1", "Topic 2", "Topic 2", UNASSIGNED],
            "text_sentiment_label": ["Positive", "Negative", "Positive", "Negative", "Neutral"],
        })
        report = topic_sentiment_association(reviews)
        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["rows"], 4)
        self.assertEqual(report["unassigned_excluded"], 1)
        only_unassigned = topic_sentiment_association(reviews.iloc[[-1]])
        self.assertNotEqual(only_unassigned["status"], "ok")
        self.assertEqual(only_unassigned["rows"], 0)
        self.assertIsNone(only_unassigned["cramers_v"])

