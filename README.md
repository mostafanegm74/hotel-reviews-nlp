# Hotel Review Sentiment Analysis (NLP)

Classifies 20,491 TripAdvisor hotel reviews as negative, neutral or positive from their text, and shows which phrases drive good and bad reviews.

![Top bigrams in positive vs negative reviews](images/top_bigrams.png)

## Problem

Hotels get thousands of free-text reviews. Reading them by hand doesn't scale. This project cleans the raw text, finds the most common themes, and trains a model that classifies a review as positive, neutral or negative.

## Dataset

[Trip Advisor Hotel Reviews](https://www.kaggle.com/andrewmvd/trip-advisor-hotel-reviews) on Kaggle: 20K+ reviews, two columns, `Review` (text) and `Rating` (1 to 5 stars).
The data is not stored in this repo. Download it from Kaggle and place it at `data/tripadvisor_hotel_reviews.csv`.

## Pipeline

1. **Cleaning:** lowercase, turn split contractions ("did n't") into "not", remove stop words (keeping "not", "no" and "nor", since they flip meaning), turn `*` into "star", strip punctuation.
2. **Tokenizing:** NLTK `word_tokenize`.
3. **Normalizing:** WordNet lemmatization (compared with Porter stemming in the notebook).
4. **Exploration:** most frequent bigrams in negative vs positive reviews.
5. **Modeling:** TF-IDF (words and bigrams) with class-balanced Logistic Regression (scikit-learn). Ratings are grouped into negative (1-2 stars), neutral (3) and positive (4-5).
6. **Evaluation:** accuracy, macro F1 and a confusion matrix on a stratified 20% test set (4,099 reviews), compared with an always-positive baseline.

## Results

| Model | Accuracy | Macro F1 |
|---|---|---|
| Baseline (always "positive") | 0.737 | 0.283 |
| **TF-IDF + Logistic Regression** | **0.841** | **0.708** |

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Negative | 0.756 | 0.824 | 0.789 |
| Neutral | 0.382 | 0.449 | 0.413 |
| Positive | 0.943 | 0.901 | 0.922 |

![Confusion matrix](images/confusion_matrix.png)

**Key findings**

- Positive reviews talk about location and staff ("great location", "staff friendly", "walking distance").
- Negative reviews are full of negations ("room not", "not stay", "not work", "not recommend"), which is why keeping "not" during cleaning matters.
- Neutral (3-star) reviews are the hardest class: they mix praise and complaints ("ok", "nothing special", "not bad").

## Project structure

```
hotel-reviews-nlp/
├── data/               # put the CSV here (git-ignored)
├── notebooks/
│   └── hotel_reviews_nlp.ipynb
├── src/
│   ├── preprocess.py   # cleaning, tokenizing, lemmatizing
│   └── train.py        # TF-IDF + model, saves metrics
├── images/             # charts used in this README
├── requirements.txt
├── .gitignore
└── README.md
```

## How to run

```bash
git clone https://github.com/mostafanegm74/hotel-reviews-nlp.git
cd hotel-reviews-nlp
pip install -r requirements.txt
python -m nltk.downloader stopwords punkt_tab wordnet
mkdir data   # then save the Kaggle CSV as data/tripadvisor_hotel_reviews.csv
python src/train.py
```

Or open `notebooks/hotel_reviews_nlp.ipynb` in Google Colab.

## Tech stack

Python, pandas, NLTK, scikit-learn, matplotlib.

## Next steps

- Compare with a pretrained transformer (e.g. DistilBERT).
- Add a small Streamlit demo where you paste a review and get a predicted rating.

## Author

Mostafa Negm, AI Engineer. [GitHub](https://github.com/mostafanegm74)
