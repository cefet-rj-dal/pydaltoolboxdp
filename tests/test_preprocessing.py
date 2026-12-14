"""Unit tests for scikit-learn preprocessing extensions in pydaltoolboxdp."""
import numpy as np

import pydaltoolbox as dal
from pydaltoolboxdp import SkfsKbest, SkfsModel, SkfsRfe, SkimpKnn


def _iris_na():
    iris = dal.datasets.iris().copy()
    iris.loc[[1, 10, 25], "sepal_length"] = np.nan
    iris.loc[[5, 20], "petal_width"] = np.nan
    return iris


def test_skimp_knn_imputes_numeric_and_preserves_schema():
    iris = _iris_na()
    imp = SkimpKnn(n_neighbors=5, weights="uniform").fit(iris)
    out = imp.transform(iris)
    assert list(out.columns) == list(iris.columns)
    assert out["sepal_length"].notna().all()
    assert out["petal_width"].notna().all()
    assert (out["Species"] == iris["Species"]).all()


def test_skfs_kbest_selects_top_k_features():
    iris = dal.datasets.iris()
    fs = SkfsKbest(attribute="Species", k=2, score_func="f_classif").fit(iris)
    assert len(fs.features) == 2
    assert set(fs.features) == {"petal_length", "petal_width"}
    out = fs.transform(iris)
    assert list(out.columns) == fs.features + ["Species"]


def test_skfs_rfe_selects_requested_number_of_features():
    iris = dal.datasets.iris()
    fs = SkfsRfe(
        attribute="Species",
        n_features_to_select=2,
        estimator="random_forest",
        random_state=42,
    ).fit(iris)
    assert len(fs.features) == 2
    assert set(fs.features) == {"petal_length", "petal_width"}
    out = fs.transform(iris)
    assert list(out.columns) == fs.features + ["Species"]


def test_skfs_model_random_forest_and_lasso():
    iris = dal.datasets.iris()
    fs_rf = SkfsModel(
        attribute="Species",
        max_features=2,
        estimator="random_forest",
        random_state=42,
    ).fit(iris)
    assert len(fs_rf.features) == 2
    assert set(fs_rf.features) == {"petal_length", "petal_width"}

    fs_l1 = SkfsModel(
        attribute="Species",
        max_features=2,
        estimator="lasso",
        random_state=42,
    ).fit(iris)
    assert len(fs_l1.features) == 2
    out = fs_l1.transform(iris)
    assert "Species" in out.columns
