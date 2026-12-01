"""MLForge — A Machine Learning Package Built from Scratch for a Rice University group project."""

from .linear_regression import LinearRegression
from .logistic_regression import LogisticRegression
from .ridge_regression import RidgeRegression

__all__ = ["LinearRegression", "LogisticRegression", "RidgeRegression"]


from .ridge_regression import RidgeRegression
from .preprocessing import StandardScaler
from .model_selection import cross_val_score, kfold_indices
