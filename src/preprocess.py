"""Text cleaning for TripAdvisor hotel reviews."""
import re

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

NLTK_PACKAGES = {
    "stopwords": "corpora/stopwords",
    "punkt_tab": "tokenizers/punkt_tab",
    "wordnet": "corpora/wordnet",
}

# Negations flip a review's meaning, so they stay in the text.
KEEP_WORDS = {"not", "no", "nor"}


def download_nltk_data():
    """Download the NLTK data this project needs, skipping what is already installed."""
    for pkg, path in NLTK_PACKAGES.items():
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(pkg, quiet=True)


def build_stopwords():
    return set(stopwords.words("english")) - KEEP_WORDS


_lemmatizer = WordNetLemmatizer()


def clean_review(text, stop_words):
    """Lowercase, expand negations, drop stop words, turn * into 'star',
    strip punctuation, tokenize and lemmatize. Returns a list of tokens."""
    text = text.lower()
    # The data writes contractions as "ca n't", "did n't": turn them into "not".
    text = re.sub(r"\b(ca|wo)\s*n't", " not", text)
    text = re.sub(r"\s*n't\b", " not", text)
    text = " ".join(w for w in text.split() if w not in stop_words)
    text = re.sub(r"[*]", "star", text)
    text = re.sub(r"[^\w\s]", "", text)
    tokens = word_tokenize(text)
    return [_lemmatizer.lemmatize(t) for t in tokens]


def rating_to_sentiment(rating):
    """1-2 stars = negative, 3 = neutral, 4-5 = positive."""
    if rating <= 2:
        return "negative"
    if rating == 3:
        return "neutral"
    return "positive"
