"""Analytical examples, reference comparisons and API contracts."""

import numpy as np
import pytest
from sklearn.cluster import DBSCAN as ReferenceDBSCAN
from sklearn.metrics import adjusted_rand_score

from mlforge import (
    DBSCAN,
    KMeans,
)


def test_kmeans_centers_inertia_and_seed():
    x = [[0], [2], [10], [12]]
    model = KMeans(2, random_state=4).fit(x)
    np.testing.assert_allclose(np.sort(model.cluster_centers_.ravel()), [1, 11])
    assert model.inertia_ == 4
    np.testing.assert_equal(model.predict(x), model.labels_)
    np.testing.assert_equal(model.labels_, KMeans(2, random_state=4).fit(x).labels_)
    with pytest.raises(ValueError):
        KMeans(3).fit([[0], [1], [1]])


def test_dbscan_core_border_noise_and_reference():
    x = np.array([0, 1, 2, 3, 10, 11, 12, 13, 30])[:, None]
    model = DBSCAN(1, 3).fit(x)
    np.testing.assert_equal(model.core_sample_indices_, [1, 2, 5, 6])
    np.testing.assert_equal(model.labels_, [0, 0, 0, 0, 1, 1, 1, 1, -1])
    assert (
        adjusted_rand_score(
            ReferenceDBSCAN(eps=1, min_samples=3).fit_predict(x), model.labels_
        )
        == 1
    )
    np.testing.assert_equal(model.fit_predict(x), model.labels_)
    np.testing.assert_equal(DBSCAN(0.1, 3).fit_predict(x), -np.ones(len(x)))
