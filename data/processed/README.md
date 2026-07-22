# Processed Data

Files here are generated and can be recreated by running `python3 src/app.py`.

- `playstore_reviews_clean.csv` contains normalized review text and polarity after irrelevant columns, blank values, and duplicate text are removed.
- `model_comparison.csv` records cross-validated accuracy, precision, recall, macro F1 mean, and macro F1 standard deviation for baseline and final candidates.

The comparison CSV contains training-only validation results. The final held-out test metrics are printed by the application and explained in the root README and notebook.
