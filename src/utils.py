"""Reusable helpers for the Google Play sentiment-classification project.

The notebook uses these functions one step at a time for teaching. ``app.py``
uses the same functions to make the completed experiment reproducible.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.naive_bayes import BernoulliNB, GaussianNB, MultinomialNB
from sklearn.pipeline import Pipeline


RANDOM_STATE = 42
REQUIRED_COLUMNS = {"package_name", "review", "polarity"}


class DenseTransformer(BaseEstimator, TransformerMixin):
    """Convert a sparse word matrix to dense form only when a model requires it.

    CountVectorizer normally returns a memory-efficient sparse matrix. GaussianNB
    is the exception in this project: it requires a dense array. Keeping this
    conversion in its pipeline also prevents preprocessing leakage during CV.
    """

    def fit(self, X: Any, y: Any = None) -> "DenseTransformer":  # noqa: N803
        return self

    def transform(self, X: Any) -> np.ndarray:  # noqa: N803
        return X.toarray() if sparse.issparse(X) else np.asarray(X)


def load_reviews(csv_path: Path | str) -> pd.DataFrame:
    """Load the raw CSV and fail with a useful message when it is unavailable."""

    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Download playstore_reviews.csv into "
            "data/raw before running the project."
        )
    return pd.read_csv(path)


def validate_reviews(df: pd.DataFrame) -> None:
    """Validate the input contract before any data is silently discarded."""

    missing_columns = REQUIRED_COLUMNS.difference(df.columns)
    if missing_columns:
        raise ValueError(
            "Dataset is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    non_null_targets = set(df["polarity"].dropna().unique())
    if not non_null_targets.issubset({0, 1}):
        raise ValueError("The polarity column must contain only the labels 0 and 1.")


def clean_reviews(df: pd.DataFrame) -> pd.DataFrame:
    """Return model-ready review text and labels without mutating the raw data.

    We intentionally use light cleaning. CountVectorizer handles tokenization,
    while retaining most of the original language avoids removing sentiment cues.
    """

    validate_reviews(df)
    cleaned = df.loc[:, ["review", "polarity"]].copy()
    cleaned = cleaned.dropna(subset=["review", "polarity"])
    cleaned["review"] = cleaned["review"].astype(str).str.strip().str.lower()
    cleaned = cleaned.loc[cleaned["review"].ne("")]
    cleaned["polarity"] = cleaned["polarity"].astype(int)

    # Duplicate text can otherwise appear in both train and test and inflate scores.
    cleaned = cleaned.drop_duplicates(subset=["review", "polarity"])
    conflicting_reviews = cleaned.groupby("review")["polarity"].nunique()
    conflicting_reviews = conflicting_reviews[conflicting_reviews > 1].index
    if len(conflicting_reviews):
        warnings.warn(
            f"Removing {len(conflicting_reviews)} review(s) with conflicting labels.",
            stacklevel=2,
        )
        cleaned = cleaned.loc[~cleaned["review"].isin(conflicting_reviews)]

    if cleaned.empty:
        raise ValueError("No usable reviews remain after cleaning.")
    if cleaned["polarity"].nunique() != 2:
        raise ValueError("Both polarity classes must remain after cleaning.")

    return cleaned.reset_index(drop=True)


def make_cv(n_splits: int = 5) -> StratifiedKFold:
    """Create one repeatable stratified CV strategy shared by every model."""

    return StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=RANDOM_STATE,
    )


def make_vectorizer(**overrides: Any) -> CountVectorizer:
    """Create the common bag-of-words transformer used by candidate models."""

    settings: dict[str, Any] = {"stop_words": "english"}
    settings.update(overrides)
    return CountVectorizer(**settings)


def build_naive_bayes_pipelines() -> dict[str, Pipeline]:
    """Build all three required Naive Bayes implementations."""

    return {
        "MultinomialNB": Pipeline(
            [
                ("vectorizer", make_vectorizer()),
                ("classifier", MultinomialNB()),
            ]
        ),
        "BernoulliNB": Pipeline(
            [
                # BernoulliNB cares about presence/absence, so binary counts fit it.
                ("vectorizer", make_vectorizer(binary=True)),
                ("classifier", BernoulliNB()),
            ]
        ),
        "GaussianNB": Pipeline(
            [
                ("vectorizer", make_vectorizer()),
                ("to_dense", DenseTransformer()),
                ("classifier", GaussianNB()),
            ]
        ),
    }


def build_alternative_pipelines() -> dict[str, Pipeline]:
    """Build non-Naive-Bayes baselines suited to the assignment comparison."""

    return {
        "RandomForest": Pipeline(
            [
                ("vectorizer", make_vectorizer()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=200,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        # One process is portable across local, sandbox, and Codespace runtimes.
                        n_jobs=1,
                    ),
                ),
            ]
        ),
        "LogisticRegression": Pipeline(
            [
                ("vectorizer", make_vectorizer()),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=1_000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def evaluate_with_cross_validation(
    name: str,
    pipeline: Pipeline,
    X_train: pd.Series,
    y_train: pd.Series,
    cv: StratifiedKFold,
    stage: str,
) -> dict[str, float | str]:
    """Measure a candidate only on training folds, leaving test data untouched."""

    zero_safe_precision = make_scorer(precision_score, zero_division=0)
    zero_safe_recall = make_scorer(recall_score, zero_division=0)
    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring={
            "accuracy": "accuracy",
            "precision": zero_safe_precision,
            "recall": zero_safe_recall,
            "f1_macro": "f1_macro",
        },
        n_jobs=1,
        error_score="raise",
    )
    return {
        "stage": stage,
        "model": name,
        "cv_accuracy_mean": scores["test_accuracy"].mean(),
        "cv_precision_mean": scores["test_precision"].mean(),
        "cv_recall_mean": scores["test_recall"].mean(),
        "cv_f1_macro_mean": scores["test_f1_macro"].mean(),
        "cv_f1_macro_std": scores["test_f1_macro"].std(),
    }


def tune_naive_bayes(
    name: str,
    pipeline: Pipeline,
    X_train: pd.Series,
    y_train: pd.Series,
    cv: StratifiedKFold,
) -> GridSearchCV:
    """Tune the strongest baseline NB using parameters meaningful to its assumptions."""

    vectorizer_grid: dict[str, list[Any]] = {
        "vectorizer__ngram_range": [(1, 1), (1, 2)],
        "vectorizer__min_df": [1, 2],
    }
    if name in {"MultinomialNB", "BernoulliNB"}:
        parameter_grid = {
            **vectorizer_grid,
            "vectorizer__binary": [False, True],
            "classifier__alpha": [0.25, 0.5, 1.0, 2.0],
        }
    else:
        # GaussianNB has no alpha because it models a normal distribution instead.
        parameter_grid = {
            **vectorizer_grid,
            "classifier__var_smoothing": [1e-11, 1e-9, 1e-7],
        }

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=parameter_grid,
        scoring="f1_macro",
        cv=cv,
        refit=True,
        n_jobs=1,
        error_score="raise",
    )
    search.fit(X_train, y_train)
    return search


def evaluate_on_test(
    fitted_pipeline: Pipeline,
    X_test: pd.Series,
    y_test: pd.Series,
) -> tuple[dict[str, float], np.ndarray]:
    """Evaluate the selected winner once on reviews it never saw during selection."""

    predictions = fitted_pipeline.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1_macro": f1_score(y_test, predictions, average="macro"),
    }
    return metrics, confusion_matrix(y_test, predictions, labels=[0, 1])


def save_pipeline(fitted_pipeline: Pipeline, model_path: Path | str) -> Path:
    """Persist preprocessing and classifier together for reliable future inference."""

    path = Path(model_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted_pipeline, path)
    return path


def load_pipeline(model_path: Path | str) -> Pipeline:
    """Reload a previously fitted pipeline."""

    return joblib.load(Path(model_path))
