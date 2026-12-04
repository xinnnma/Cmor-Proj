# Dataset access

Both teaching datasets are included with the locked scikit-learn installation. From the repository root, run `uv sync --locked --dev`. Then use the loaders below.

```python
from sklearn.datasets import load_breast_cancer, load_diabetes
specimens = load_breast_cancer(as_frame=True)
patients = load_diabetes(as_frame=True, scaled=False)
```

Use the raw diabetes measurements so the training split determines any centering or scaling. See [sources, feature definitions, reuse terms and sampling limitations](../docs/DATASETS.md).
