# Ridge Regression | Reproducible ML Pipeline

A scikit-learn learning project demonstrating regularized regression and leakage-aware evaluation on the built-in Diabetes dataset.

## Workflow

```mermaid
flowchart LR
 A[Diabetes dataset] --> B[5-fold cross-validation]
 B --> C[StandardScaler]
 C --> D[Ridge regression]
 D --> E[R² evaluation]
```

Scaling and regression are combined in a scikit-learn Pipeline so preprocessing is fitted separately within each training fold.

## Technical details

| Component | Configuration documented in the project |
|---|---|
| Dataset | sklearn.datasets.load_diabetes |
| Preprocessing | StandardScaler |
| Estimator | Ridge, alpha=1.0 |
| Evaluation | Five-fold cross-validation |
| Metric | R² |

## Getting started

```bash
git clone https://github.com/Sithu0077/AODS.git
cd AODS
pip install numpy scikit-learn
```

Run the Python script containing the pipeline. The entry-point filename has not been verified.

## Engineering concepts

- L2 regularization and the bias–variance tradeoff
- Leakage-aware preprocessing
- Cross-validation and reproducible evaluation

## Results and future work

The workflow reports fold-level and mean R². No numerical result is claimed without a verified run. Future work includes baseline comparisons, hyperparameter search and nested cross-validation. This is an educational regression example, not a clinical decision tool.

[Author profile](https://github.com/Sithu0077)
