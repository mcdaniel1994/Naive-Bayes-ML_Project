# Application Flow

This diagram shows how `src/app.py` coordinates the complete experiment. The held-out test set stays outside the selection loop and is opened only after a winner is chosen.

```mermaid
flowchart TD
    A["User runs python3 src/app.py"] --> B["Resolve project artifact paths"]
    B --> C["Load local raw CSV"]
    C --> D{"Schema and labels valid?"}
    D -- "No" --> E["Stop with an explanatory error"]
    D -- "Yes" --> F["Clean reviews with reusable utils"]
    F --> G["Stratified 80/20 train-test split"]
    G --> H["Lock untouched test set"]
    G --> I["Build three Naive Bayes pipelines"]
    I --> J["Five-fold training-only cross-validation"]
    J --> K["Tune strongest Naive Bayes pipeline"]
    K --> L["Build final candidates"]
    L --> M["Tuned Naive Bayes"]
    L --> N["Random Forest"]
    L --> O["Logistic Regression"]
    M --> P["Compare cross-validated macro F1"]
    N --> P
    O --> P
    P --> Q["Select highest-scoring candidate"]
    H --> R["Evaluate winner once"]
    Q --> R
    R --> S["Report metrics and confusion matrix"]
    R --> T["Save complete fitted pipeline"]
    J --> U["Save model comparison CSV"]
    F --> V["Save cleaned review CSV"]
    T --> W["Reload model and predict new review text"]
```

The application delegates focused operations to `src/utils.py`. This keeps `main()` readable while allowing the notebook to reuse exactly the same validated logic.
