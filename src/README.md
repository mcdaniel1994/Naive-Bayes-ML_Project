# Source Code

This folder contains the learning and execution layers of the project.

## Files

- `explore.ipynb` is the step-by-step lesson. Markdown cells explain the theory before each experiment, and code cells expose intermediate data, matrices, scores, and errors.
- `app.py` is the reproducible entry point. Run it from the repository root with `python3 src/app.py`.
- `utils.py` contains reusable data validation, cleaning, pipeline construction, cross-validation, tuning, evaluation, and persistence helpers.

The notebook and script intentionally call the same utilities. This prevents the common problem where an exploratory notebook and the final application quietly implement different preprocessing.

## Reading order

1. Work through `explore.ipynb` to understand each concept.
2. Read `app.py` to see how the complete workflow is orchestrated.
3. Read `utils.py` to study the smaller reusable building blocks.

Inline comments focus on reasoning—leakage prevention, model assumptions, sparse data, and reproducibility—rather than restating Python syntax.
