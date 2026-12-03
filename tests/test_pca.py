"""Analytical examples, reference comparisons and API contracts."""

import numpy as np
import pytest
from sklearn.decomposition import PCA as ReferencePCA

from mlforge import (
    PCA,
)


def test_pca_reconstruction_reference_and_out_of_sample_center():
    x = np.array([[0, 1], [1, 3], [2, 5], [3, 7]])
    p = PCA(1).fit(x)
    reference = ReferencePCA(1).fit(x)
    np.testing.assert_allclose(p.explained_variance_ratio_, [1])
    np.testing.assert_allclose(p.explained_variance_, reference.explained_variance_)
    np.testing.assert_allclose(p.inverse_transform(p.transform(x)), x, atol=1e-12)
    query = [[9, 7]]
    np.testing.assert_allclose(
        p.inverse_transform(p.transform(query)),
        reference.inverse_transform(reference.transform(query)),
    )
    with pytest.raises(ValueError):
        PCA(3).fit(x)


def test_component_orientation_and_inverse_contract():
    x = np.random.default_rng(11).normal(size=(30, 4))
    model = PCA(3)
    with pytest.raises(RuntimeError, match="fit"):
        model.inverse_transform([[1, 2, 3]])
    c = model.fit(x).components_
    np.testing.assert_allclose(c, PCA(3).fit(-x).components_)
    assert np.all(c[np.arange(3), np.abs(c).argmax(axis=1)] > 0)
    with pytest.raises(ValueError, match="component"):
        model.inverse_transform([[1, 2]])
