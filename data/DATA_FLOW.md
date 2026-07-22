# Data Flow

The critical boundary is between training and test data. The vectorizer learns vocabulary only inside training folds; test reviews are transformed with that already-learned vocabulary.

```mermaid
flowchart LR
    A["data/raw/playstore_reviews.csv<br/>891 source rows"] --> B["Schema, null, label, and duplicate checks"]
    B --> C["Select review and polarity<br/>remove package_name"]
    C --> D["Trim, lowercase, remove blank and duplicate text<br/>890 clean rows"]
    D --> E["data/processed/playstore_reviews_clean.csv"]
    D --> F["Stratified 80/20 split"]
    F --> G["Training text<br/>712 reviews"]
    F --> H["Untouched test text<br/>178 reviews"]
    G --> I["Five-fold CV training folds"]
    I --> J["CountVectorizer.fit_transform<br/>learn vocabulary and word counts"]
    I --> K["CV validation folds"]
    J --> L["Sparse training matrix"]
    K --> M["CountVectorizer.transform only"]
    M --> N["Sparse validation matrix"]
    L --> O["Train and tune candidate models"]
    N --> O
    O --> P["Cross-validated model comparison"]
    P --> Q["data/processed/model_comparison.csv"]
    P --> R["Select final pipeline"]
    R --> S["Fit on all training text"]
    H --> T["Transform with fitted vocabulary"]
    S --> U["Evaluate once on held-out test"]
    T --> U
    U --> V["Metrics and confusion matrix"]
    S --> W["models/sentiment_classifier.joblib"]
```

`fit_transform` learns from text; `transform` only applies what was learned. That distinction is the main defense against vocabulary leakage.
