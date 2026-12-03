# Notebooks

This folder preserves the **seven earlier notebooks**. The current V2 package
has [fifteen teaching notebooks](../Update%20v2/notebooks/README.md), including
neighbors, neural networks, trees, ensembles, PCA, and clustering. Both sets
remain in the repository: **22 notebook files in total**. See the
[official homepage](../README.md) for the complete project.

These notebooks use the installed MLForge package and scikit-learn's bundled
datasets. The model implementations are imported from `mlforge`; they are not
copied into notebooks or replaced by scikit-learn estimators.

| Notebook | Purpose |
| --- | --- |
| [01_data_exploration.ipynb](01_data_exploration.ipynb) | Explore raw Diabetes features, inspect statistics and missing values, visualize relationships, and demonstrate training-only scaling. |
| [02_linear_regression.ipynb](02_linear_regression.ipynb) | Train MLForge Linear Regression on Diabetes; evaluate R², MSE, RMSE and MAE; inspect prediction and residual plots; compare with a training-mean baseline. |
| [03_logistic_regression.ipynb](03_logistic_regression.ipynb) | Train MLForge Logistic Regression on Breast Cancer; inspect probabilities, accuracy, class-level precision, recall, F1, the confusion matrix and training loss. |
| [04_cross_validation.ipynb](04_cross_validation.ipynb) | Evaluate both models with five-fold cross-validation on the training partition, fit preprocessing separately within each fold, and compare against simple baselines. |
| [05_model_mathematics.ipynb](05_model_mathematics.ipynb) | Examine least-squares geometry, feature scaling, coefficient interpretation, and numerical checks of logistic regression gradients. |
| [06_extended_evaluation.ipynb](06_extended_evaluation.ipynb) | Evaluate probability quality, ROC and calibration plots, threshold tradeoffs, and expanded cross-validation metrics. |
| [07_model_selection_and_optimization.ipynb](07_model_selection_and_optimization.ipynb) | Select Ridge alpha with nested cross-validation, show coefficient shrinkage, test logistic optimization sensitivity, and compare against independent scikit-learn references. |

## Install the environment

From the MLForge repository root, run:

```bash
uv sync --locked --dev
```

Use the **root `.venv`** for this folder. V2 notebooks use
`Update v2/.venv` and their own locked package installation; choosing the
matching environment prevents imports from silently using the other version.

The development group includes pandas, matplotlib, scikit-learn, nbconvert,
and the existing IPython kernel and pytest tools. NumPy remains the package's
only runtime dependency. No JupyterLab or browser server is needed for VS Code.
Installing dependencies initially needs package-index access; running the
notebooks afterward does not need internet or dataset downloads.

## Run in VS Code

1. Open the MLForge folder and use the Python and Jupyter extensions.
2. Open any of the seven notebooks.
3. In **Select Kernel**, choose **Python Environments** and the interpreter
   inside MLForge's `.venv` folder.
4. Restart the kernel and choose **Run All**. Save the notebook to retain
   updated outputs and figures.

Each notebook runs independently from top to bottom. Read them in numbered
order for the full workflow. If importing `mlforge` fails, rerun the setup
command and confirm that the selected kernel belongs to this project's `.venv`.
Do not add source directories to `sys.path` or copy model code into a notebook.

## Optional terminal execution

To make the environment explicit for Jupyter's command-line tools, register
the project kernel on your machine and then execute all seven notebooks:

```bash
uv run --locked python -m ipykernel install --user --name mlforge --display-name "Python (MLForge)"
uv run --locked jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.kernel_name=mlforge \
  --ExecutePreprocessor.timeout=180 notebooks/*.ipynb
```

Kernel registration is local to your machine. The execution command updates
the saved outputs in the seven notebook files. The same notebooks can also
be run interactively in VS Code without registering a command-line kernel.

## Reproducibility and data handling

- Install the locked environment with `uv sync --locked --dev`.
- Each original outer split uses 20% test data and `random_state=42`; classification also uses
  stratification to preserve class proportions.
- Diabetes uses raw features (`scaled=False`) rather than the loader's
  normalization over all observations.
- Exploration uses training rows. Scalers learn training means and standard
  deviations only, then transform the held-out features without refitting.
- MLForge models and scalers fit only the current fitting rows. Notebook 07
  chooses settings using development-fold validation; the original test rows
  are excluded from that search.
- Breast Cancer labels are **0 = malignant, 1 = benign**; probability columns
  follow that order. Both datasets are bundled with scikit-learn.
- Keep the saved metrics, concise tables, and figures for GitHub viewing.
  Exact plot appearance may vary by platform; numerical results should agree
  within ordinary floating-point tolerances in the locked environment.

Notebooks 01–03 use a fixed train/test split. Notebook 04 adds
five-fold cross-validation within the training partition, fitting
a fresh scaler and model in each fold. Notebook 05 examines model
mathematics using training data and synthetic examples.

Notebook 06 evaluates probability quality and fixed threshold examples
on an inner validation split, and expands the cross-validation metrics.
It excludes the original test observations from these new evaluations.
No hyperparameter or threshold is selected. The original holdout
results had already been viewed before these additions; they are not
a new independent test. These demonstrations do not establish
performance on new populations.

Notebook 07 compares the best selected score with a nested evaluation of the
selection procedure. Its saved Ridge improvement disappears under nested
cross-validation. Its optimization plots separate decreasing training loss
from validation probability quality, so the best grid result is not presented
as a fresh test score.

## Suggested reading paths

Read **01–04** for the end-to-end workflow: the data, a regression target,
binary diagnosis, and variation across folds. Read **05–07** for the numerical
checks, probability interpretation, and distinction between model selection
and evaluation. Every notebook can also be read independently with its saved
tables and figures.

The parallel [V2 guide](../Update%20v2/notebooks/README.md) explains its expanded
sequence and the different internal-check and unsupervised evaluation designs.

## Reading the saved results

The seven notebooks contain sixteen figures in total: three for data
exploration, three for Linear Regression, three for Logistic Regression,
one for cross-validation, two for extended evaluation, and four for model
selection and optimization.

| Notebook | Saved evaluation results |
| --- | --- |
| Linear Regression | R² **0.4526**, MSE **2900.1936**, RMSE **53.8534**, and MAE **42.7941** on 89 test rows. The training-mean baseline has MAE **64.0065** and RMSE **73.2225**. |
| Logistic Regression | Accuracy **96.49%** (110/114), macro F1 **0.9627**, and malignant-class recall **0.9762**. |
| Cross-validation | Diabetes validation R² **0.4804 ± 0.0457** versus mean baseline R² **−0.0273**; Breast Cancer validation accuracy **0.9780 ± 0.0110** versus majority baseline **0.6264**. Final holdout checks reproduce R² **0.4526** and accuracy **96.49%**. |

Cross-validation uses 353 Diabetes training rows (validation fold sizes
71, 71, 71, 70, 70) and 455 Breast Cancer training rows (91 per validation
fold). Each training row is validated exactly once, while the 89 and 114
outer test rows remain excluded from every fold. Each baseline uses its
fold's training labels only. The ± values are sample standard deviations
across folds (`ddof=1`), not confidence intervals.

R² and accuracy measure different tasks. R² compares regression squared error
with a test-mean baseline; accuracy counts correct binary labels. The Breast
Cancer confusion matrix is `[[41, 1], [3, 69]]`, with true labels as rows and
predicted labels as columns in the order malignant, benign. It includes one
malignant case classified as benign, so the overall accuracy does not describe
every kind of error. The training-loss plot shows optimization progress; it
does not measure performance on unseen data.
