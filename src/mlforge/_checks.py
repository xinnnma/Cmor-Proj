"""Shared parameter checks for the NumPy estimators."""

from numbers import Integral, Real

import numpy as np


def integer(value: int, name: str, minimum: int = 1) -> int:
    """Validate an integer parameter against its inclusive lower bound."""
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Integral)
        or value < minimum
    ):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def positive(value: float, name: str) -> float:
    """Require a positive finite real parameter."""
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
        or not np.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be positive and finite")
    return float(value)


def seed(value: int | None) -> int | None:
    """Normalize a nonnegative random seed."""
    return None if value is None else integer(value, "random_state", 0)
