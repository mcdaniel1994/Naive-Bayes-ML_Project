# Saved Models

`sentiment_classifier.joblib` is the selected fitted scikit-learn pipeline.

The artifact stores both:

1. The `CountVectorizer` vocabulary learned from training reviews.
2. The trained sentiment classifier and its selected hyperparameters.

Keeping these steps together ensures new raw review strings receive the same preprocessing used during training. The current winner is tuned MultinomialNB. Recreate the file with `python3 src/app.py`; do not hand-edit the binary artifact.

Only load joblib files from trusted sources because deserialization can execute code.
