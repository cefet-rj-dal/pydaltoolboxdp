"""Unit and quality tests for Spectral Clustering in pydaltoolboxdp."""
import numpy as np
import pytest

import pydaltoolbox as dal
from pydaltoolboxdp import SkcluSpectral


def _iris():
    iris = dal.datasets.iris()
    return iris.drop(columns="Species"), iris["Species"]


def test_skclu_spectral_fit_cluster_and_evaluate():
    x, species = _iris()
    model = SkcluSpectral(n_clusters=3, affinity="rbf", gamma=1.0, random_state=42).fit(x)
    labels = model.cluster(x)
    assert len(labels) == len(x)
    assert len(np.unique(labels)) == 3
    res = model.evaluate(labels, species)
    metrics = res["metrics"].set_index("metric")
    assert metrics.loc["purity", "value"] > 0.80
    assert metrics.loc["adjusted_rand_index", "value"] > 0.65


def test_skclu_spectral_deterministic_and_nearest_neighbors():
    x, _ = _iris()
    l1 = SkcluSpectral(n_clusters=3, affinity="nearest_neighbors", n_neighbors=10, random_state=42).fit(x).cluster(x)
    l2 = SkcluSpectral(n_clusters=3, affinity="nearest_neighbors", n_neighbors=10, random_state=42).fit(x).cluster(x)
    assert np.array_equal(l1, l2)


def test_skclu_spectral_validates_params():
    with pytest.raises(ValueError):
        SkcluSpectral(n_clusters=1)
    with pytest.raises(ValueError):
        SkcluSpectral(affinity="invalid")
    with pytest.raises(ValueError):
        SkcluSpectral(assign_labels="invalid")
