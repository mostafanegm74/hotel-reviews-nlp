"""Train a TF-IDF + Logistic Regression sentiment model and print its scores.

Usage: python src/train.py [path/to/tripadvisor_hotel_reviews.csv]
"""
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from preprocess import build_stopwords, clean_review, download_nltk_data, rating_to_sentiment

ROOT = Path(__file__).resolve().parent.parent
LABELS = ["negative", "neutral", "positive"]


def load_data(path):
    download_nltk_data()
    stop_words = build_stopwords()
    data = pd.read_csv(path)
    data["clean"] = data["Review"].apply(lambda r: " ".join(clean_review(r, stop_words)))
    data["sentiment"] = data["Rating"].apply(rating_to_sentiment)
    return data


def build_model():
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50_000, sublinear_tf=True),
        LogisticRegression(max_iter=2000, class_weight="balanced"),
    )


def main():
    csv_path = sys.argv[1] if len(sys.argv) > 1 else ROOT / "data" / "tripadvisor_hotel_reviews.csv"
    data = load_data(csv_path)
    X_train, X_test, y_train, y_test = train_test_split(
        data["clean"], data["sentiment"], test_size=0.2, stratify=data["sentiment"], random_state=42
    )

    baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    model = build_model().fit(X_train, y_train)

    results = {}
    for name, clf in [("baseline (always positive)", baseline), ("tfidf_logreg", model)]:
        pred = clf.predict(X_test)
        results[name] = {
            "accuracy": round(accuracy_score(y_test, pred), 3),
            "macro_f1": round(f1_score(y_test, pred, average="macro"), 3),
        }
    print(json.dumps(results, indent=2))
    print(classification_report(y_test, model.predict(X_test), labels=LABELS, digits=3))


if __name__ == "__main__":
    main()
