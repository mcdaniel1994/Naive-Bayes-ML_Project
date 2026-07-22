# Naive Bayes Google Play Sentiment Classifier

This project learns to classify a written Google Play review as **negative (`0`)** or **positive (`1`)**. It turns text into word-count features, compares three Naive Bayes assumptions, tunes the best one, and tests whether Random Forest or Logistic Regression can beat it.

The educational walkthrough is in [`src/explore.ipynb`](src/explore.ipynb). The same experiment can be repeated from the command line with [`src/app.py`](src/app.py).

## What this project teaches

- Supervised binary classification
- Natural language processing and Bag of Words
- Sparse word-count matrices
- Conditional probability and the Naive Bayes independence assumption
- Multinomial, Bernoulli, and Gaussian feature assumptions
- Laplace smoothing through the `alpha` parameter
- Stratified train/test splitting and five-fold cross-validation
- Data leakage prevention with scikit-learn pipelines
- Accuracy, precision, recall, macro F1, and confusion matrices
- Hyperparameter tuning and honest model comparison
- Saving preprocessing and a classifier as one reusable artifact

## Observed result

The downloaded dataset contains 891 raw rows. Light normalization reveals one duplicate, leaving 890 clean reviews: 584 negative and 306 positive.

| Experiment | Cross-validated macro F1 |
|---|---:|
| MultinomialNB baseline | 0.770 |
| GaussianNB baseline | 0.689 |
| BernoulliNB baseline | 0.651 |
| **Tuned MultinomialNB** | **0.790** |
| Logistic Regression | 0.757 |
| Random Forest | 0.751 |

The selected tuned MultinomialNB scored **0.817 macro F1** and **0.837 accuracy** on the untouched test set. Its confusion matrix was `[[104, 13], [16, 45]]`.

Scores can shift slightly across library versions, but fixed random seeds make the split and model behavior reproducible.

## Why MultinomialNB makes sense

`CountVectorizer` represents each review using nonnegative word counts. MultinomialNB is designed for this kind of frequency data. BernoulliNB reduces words to present/absent indicators, while GaussianNB assumes continuous bell-shaped features and therefore does not naturally match word counts.

The project still tests all three. Theory suggests a starting point; measured validation performance confirms or challenges it.

## Fair evaluation design

1. Clean the reviews before splitting so duplicates cannot cross the boundary.
2. Reserve 20% as a stratified test set.
3. Fit every vectorizer only inside training folds.
4. Compare and tune candidates using five-fold cross-validation on training data.
5. Select the winner using macro F1.
6. Evaluate the selected winner once on the untouched test set.

Macro F1 averages performance across both sentiment classes equally. That matters because negative reviews are more common in this dataset.

See the [application flow](APPLICATION_FLOW.md) and [data flow](data/DATA_FLOW.md) for visual explanations.

## Repository structure

```text
.
├── APPLICATION_FLOW.md
├── data/
│   ├── DATA_FLOW.md
│   ├── raw/playstore_reviews.csv
│   ├── interim/
│   └── processed/
│       ├── model_comparison.csv
│       └── playstore_reviews_clean.csv
├── models/sentiment_classifier.joblib
├── src/
│   ├── app.py
│   ├── explore.ipynb
│   └── utils.py
└── requirements.txt
```

Each project-content folder has its own README explaining its role.

## Setup

Python 3.11 or newer is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

In Codespaces, the template normally installs `requirements.txt` automatically.

## Learn through the notebook

Open `src/explore.ipynb`, select the project Python environment, and run the cells from top to bottom. The Markdown before each experiment explains what is happening and why.

The notebook intentionally fits a demonstration vectorizer with:

```python
X_train_counts = vectorizer.fit_transform(X_train)
X_test_counts = vectorizer.transform(X_test)
```

Notice that the test set calls only `transform`. Fitting on test text would leak information.

## Run the reproducible application

From the repository root:

```bash
python3 src/app.py
```

The script validates the local CSV, repeats model comparison and tuning, evaluates the winner, saves artifacts, reloads the model, and makes two demonstration predictions.

## Reuse the saved model

Run this example from the repository root so Python can locate the project helpers:

```python
import sys
from pathlib import Path

import joblib

sys.path.insert(0, str(Path("src").resolve()))
model = joblib.load("models/sentiment_classifier.joblib")
prediction = model.predict(["The latest update works perfectly!"])[0]
print("positive" if prediction == 1 else "negative")
```

The joblib file stores the complete pipeline. Raw text passes through the same fitted vocabulary used during training before reaching the classifier.

## Important limitations

Bag of Words mostly ignores context and word order. Sarcasm, negation, mixed opinions, slang, and unfamiliar terms can be difficult. This is a learning classifier, not a production moderation system. A future experiment could compare TF-IDF, character n-grams, Linear SVM, or transformer embeddings.

## Dataset

The source data is the 4Geeks Academy [`playstore_reviews.csv`](https://raw.githubusercontent.com/4GeeksAcademy/naive-bayes-project-tutorial/main/playstore_reviews.csv). The application reads the checked-in local copy so training remains reproducible without a network request.
