"""Train, compare, evaluate, and save the Google Play sentiment classifier.

Run from the repository root with: ``python3 src/app.py``
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import train_test_split

from utils import (
    RANDOM_STATE,
    build_alternative_pipelines,
    build_naive_bayes_pipelines,
    clean_reviews,
    evaluate_on_test,
    evaluate_with_cross_validation,
    load_pipeline,
    load_reviews,
    make_cv,
    save_pipeline,
    tune_naive_bayes,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "playstore_reviews.csv"
CLEAN_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "playstore_reviews_clean.csv"
COMPARISON_PATH = PROJECT_ROOT / "data" / "processed" / "model_comparison.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "sentiment_classifier.joblib"


def main() -> None:
    """Execute the complete experiment while protecting the held-out test set."""

    raw_reviews = load_reviews(RAW_DATA_PATH)
    reviews = clean_reviews(raw_reviews)
    CLEAN_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    reviews.to_csv(CLEAN_DATA_PATH, index=False)

    X = reviews["review"]
    y = reviews["polarity"]

    # Stratification preserves the original negative/positive ratio in both sets.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    cv = make_cv()

    print(f"Loaded {len(reviews)} clean reviews: {len(X_train)} train / {len(X_test)} test")
    print("\n1) Comparing the three Naive Bayes assumptions...")

    comparison_rows: list[dict[str, float | str]] = []
    naive_bayes_pipelines = build_naive_bayes_pipelines()
    for name, pipeline in naive_bayes_pipelines.items():
        result = evaluate_with_cross_validation(
            name, pipeline, X_train, y_train, cv, stage="NB baseline"
        )
        comparison_rows.append(result)
        print(f"   {name:<15} macro F1 = {result['cv_f1_macro_mean']:.3f}")

    best_nb_row = max(comparison_rows, key=lambda row: row["cv_f1_macro_mean"])
    best_nb_name = str(best_nb_row["model"])
    print(f"\n2) Tuning the strongest NB baseline: {best_nb_name}...")
    search = tune_naive_bayes(
        best_nb_name,
        naive_bayes_pipelines[best_nb_name],
        X_train,
        y_train,
        cv,
    )
    tuned_nb = search.best_estimator_
    tuned_nb_name = f"Tuned {best_nb_name}"
    tuned_nb_result = evaluate_with_cross_validation(
        tuned_nb_name,
        tuned_nb,
        X_train,
        y_train,
        cv,
        stage="Final candidates",
    )
    comparison_rows.append(tuned_nb_result)
    print(f"   Best parameters: {search.best_params_}")
    print(f"   Tuned macro F1: {tuned_nb_result['cv_f1_macro_mean']:.3f}")

    print("\n3) Comparing tuned NB with alternative models...")
    final_candidates = {tuned_nb_name: tuned_nb, **build_alternative_pipelines()}
    final_results = {tuned_nb_name: tuned_nb_result}
    for name, pipeline in final_candidates.items():
        if name == tuned_nb_name:
            continue
        result = evaluate_with_cross_validation(
            name, pipeline, X_train, y_train, cv, stage="Final candidates"
        )
        comparison_rows.append(result)
        final_results[name] = result
        print(f"   {name:<20} macro F1 = {result['cv_f1_macro_mean']:.3f}")

    comparison = pd.DataFrame(comparison_rows).sort_values(
        ["stage", "cv_f1_macro_mean"], ascending=[True, False]
    )
    comparison.to_csv(COMPARISON_PATH, index=False)

    # Model selection happens before touching X_test, keeping the final estimate honest.
    winner_name = max(
        final_results,
        key=lambda name: final_results[name]["cv_f1_macro_mean"],
    )
    winner = clone(final_candidates[winner_name]).fit(X_train, y_train)
    test_metrics, matrix = evaluate_on_test(winner, X_test, y_test)
    save_pipeline(winner, MODEL_PATH)

    print(f"\n4) Selected model: {winner_name}")
    print(
        "   Cross-validated macro F1: "
        f"{final_results[winner_name]['cv_f1_macro_mean']:.3f} "
        f"(+/- {final_results[winner_name]['cv_f1_macro_std']:.3f})"
    )
    print("   Held-out test metrics:")
    for metric, score in test_metrics.items():
        print(f"      {metric:<9} {score:.3f}")
    print("   Confusion matrix [[TN, FP], [FN, TP]]:")
    print(matrix)

    # Reloading proves that one file contains both vocabulary and classifier state.
    reloaded_model = load_pipeline(MODEL_PATH)
    examples = ["I love this app, it works perfectly!", "Awful update, it crashes every time."]
    example_predictions = reloaded_model.predict(examples)
    print("\n5) Reloaded-model examples:")
    for text, prediction in zip(examples, example_predictions):
        label = "positive" if prediction == 1 else "negative"
        print(f"   {label:<8} <- {text}")

    print("\nArtifacts saved:")
    print(f"   {CLEAN_DATA_PATH.relative_to(PROJECT_ROOT)}")
    print(f"   {COMPARISON_PATH.relative_to(PROJECT_ROOT)}")
    print(f"   {MODEL_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
