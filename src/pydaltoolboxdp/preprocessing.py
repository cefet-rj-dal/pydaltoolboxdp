"""Scikit-learn preprocessing extensions for the Deep ++ Python ecosystem."""
from __future__ import annotations

import functools
import re

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import (
    RFE,
    SelectFromModel,
    SelectKBest,
    f_classif,
    f_regression,
    mutual_info_classif,
    mutual_info_regression,
)
from sklearn.impute import KNNImputer
from sklearn.linear_model import Lasso, LogisticRegression

from pydaltoolbox.adjust import adjust_dataframe
from pydaltoolbox.base import DalTransform

__all__ = ["SkfsKbest", "SkfsModel", "SkfsRfe", "SkimpKnn"]

_SCORE_FUNCS = {
    "f_classif": (f_classif, "classification", False),
    "f_regression": (f_regression, "regression", False),
    "mutual_info_classif": (mutual_info_classif, "classification", True),
    "mutual_info_regression": (mutual_info_regression, "regression", True),
}


def _sklearn_version() -> tuple[int, int]:
    match = re.match(r"(\d+)\.(\d+)", sklearn.__version__)
    return (int(match.group(1)), int(match.group(2))) if match else (0, 0)


def _is_classification_target(series: pd.Series) -> bool:
    return bool(
        isinstance(series.dtype, pd.CategoricalDtype)
        or pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
        or pd.api.types.is_bool_dtype(series)
    )


def _resolve_feature_cols(
    data: pd.DataFrame, attribute: str, cols: list[str] | None
) -> list[str]:
    if attribute not in data.columns:
        raise ValueError(f"attribute '{attribute}' not found in data.")
    if cols is None:
        return [
            c
            for c in data.columns
            if c != attribute and pd.api.types.is_numeric_dtype(data[c])
        ]
    missing = [c for c in cols if c not in data.columns]
    if missing:
        raise ValueError(f"columns not found in data: {missing}")
    return [c for c in cols if c != attribute]


class SkimpKnn(DalTransform):
    """K-Nearest Neighbors imputation for numeric columns.

    Missing entries in each numeric column are imputed using the mean (uniform or
    distance-weighted) of the ``n_neighbors`` closest donor observations from the
    training set under the NaN-aware Euclidean metric. Columns that are entirely
    missing at ``fit`` time are left unchanged.

    Parameters:
        n_neighbors (int, default=5): Number of neighboring samples for imputation.
        weights (str, default="uniform"): Weight function used in prediction
            (``"uniform"`` or ``"distance"``).
        cols (list[str] | None, default=None): Optional numeric columns to impute
            (default: all numeric columns).

    References:
        Troyanskaya, O., et al. (2001). Missing value estimation methods for DNA
        microarrays. Bioinformatics, 17(6):520-525.

    Porting:
        Mirrors ``skimp_knn.R`` in ``daltoolboxdp``.
        Fidelity: exact scikit-learn ``KNNImputer`` mapping.
    """

    def __init__(
        self,
        n_neighbors: int = 5,
        weights: str = "uniform",
        cols: list[str] | None = None,
    ) -> None:
        if n_neighbors < 1:
            raise ValueError("skimp_knn: n_neighbors must be at least 1.")
        if weights not in ("uniform", "distance"):
            raise ValueError("skimp_knn: weights must be 'uniform' or 'distance'.")
        self.n_neighbors = int(n_neighbors)
        self.weights = weights
        self.cols = None if cols is None else list(cols)
        self.fitted_cols: list[str] | None = None
        self.model: KNNImputer | None = None

    def fit(self, data, **kwargs) -> SkimpKnn:
        df = adjust_dataframe(data)
        candidates = (
            [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
            if self.cols is None
            else list(self.cols)
        )
        missing = [c for c in candidates if c not in df.columns]
        if missing:
            raise ValueError(f"skimp_knn: columns not found in data: {missing}")
        self.fitted_cols = [c for c in candidates if df[c].notna().any()]
        if self.fitted_cols:
            x = df[self.fitted_cols].to_numpy(dtype=float)
            self.model = KNNImputer(
                n_neighbors=self.n_neighbors,
                weights=self.weights,
                keep_empty_features=True,
            ).fit(x)
        else:
            self.model = None
        return self

    def transform(self, data, **kwargs) -> pd.DataFrame:
        if self.fitted_cols is None:
            raise RuntimeError("skimp_knn: call fit() before transform().")
        df = adjust_dataframe(data).copy()
        if self.model is not None and self.fitted_cols:
            x = df[self.fitted_cols].to_numpy(dtype=float)
            imputed = self.model.transform(x)
            for idx, col in enumerate(self.fitted_cols):
                df[col] = imputed[:, idx]
        return df


class SkfsKbest(DalTransform):
    """Univariate statistical feature selection (SelectKBest).

    Scores each candidate numeric predictor independently against the target
    ``attribute`` using an ANOVA F-test, linear regression F-test, or mutual
    information, and retains the top ``k`` features.

    Parameters:
        attribute (str): Target column name.
        k (int | str, default=5): Number of top features to keep (or ``"all"``).
        score_func (str, default="f_classif"): Univariate scoring function
            (``"f_classif"``, ``"f_regression"``, ``"mutual_info_classif"``, or
            ``"mutual_info_regression"``).
        cols (list[str] | None, default=None): Optional candidate predictor columns.
        random_state (int | None, default=42): Seed for mutual information estimators.

    References:
        Guyon, I., & Elisseeff, A. (2003). An Introduction to Variable and Feature
        Selection. JMLR, 3:1157-1182.

    Porting:
        Mirrors ``skfs_kbest.R`` in ``daltoolboxdp``.
        Fidelity: exact scikit-learn ``SelectKBest`` mapping.
    """

    def __init__(
        self,
        attribute: str,
        k: int | str = 5,
        score_func: str = "f_classif",
        cols: list[str] | None = None,
        random_state: int | None = 42,
    ) -> None:
        if score_func not in _SCORE_FUNCS:
            raise ValueError(
                f"skfs_kbest: score_func must be one of {list(_SCORE_FUNCS)}."
            )
        if k != "all" and (not isinstance(k, (int, np.integer)) or int(k) < 1):
            raise ValueError("skfs_kbest: k must be a positive integer or 'all'.")
        self.attribute = attribute
        self.k = "all" if k == "all" else int(k)
        self.score_func = score_func
        self.cols = None if cols is None else list(cols)
        self.random_state = None if random_state is None else int(random_state)
        self.features: list[str] | None = None
        self.scores_: dict[str, float] | None = None
        self.model: SelectKBest | None = None

    def fit(self, data, **kwargs) -> SkfsKbest:
        df = adjust_dataframe(data)
        candidates = _resolve_feature_cols(df, self.attribute, self.cols)
        if not candidates:
            raise ValueError("skfs_kbest: no numeric candidate features found.")
        fn, task, takes_seed = _SCORE_FUNCS[self.score_func]
        scorer = (
            functools.partial(fn, random_state=self.random_state)
            if takes_seed
            else fn
        )
        k_eff = "all" if (self.k == "all" or self.k >= len(candidates)) else self.k
        x = df[candidates].to_numpy(dtype=float)
        y = df[self.attribute].to_numpy(dtype=float if task == "regression" else object)
        self.model = SelectKBest(score_func=scorer, k=k_eff).fit(x, y)
        mask = self.model.get_support()
        self.features = [c for c, keep in zip(candidates, mask) if keep]
        self.scores_ = {
            c: float(s) for c, s in zip(candidates, self.model.scores_)
        }
        return self

    def transform(self, data, **kwargs) -> pd.DataFrame:
        if self.features is None:
            raise RuntimeError("skfs_kbest: call fit() before transform().")
        df = adjust_dataframe(data)
        keep = list(self.features)
        if self.attribute in df.columns and self.attribute not in keep:
            keep.append(self.attribute)
        return df[keep].copy()


class SkfsRfe(DalTransform):
    """Recursive Feature Elimination (RFE).

    Iteratively fits a supervised estimator (Random Forest or Linear/Logistic
    model), ranks predictors by importance or coefficient magnitude, and prunes
    the weakest features until ``n_features_to_select`` remain.

    Parameters:
        attribute (str): Target column name.
        n_features_to_select (int | float | None, default=None): Number (or
            fraction) of features to select (default: half of candidate features).
        step (int | float, default=1): Number or fraction of features removed per
            iteration.
        estimator (str, default="random_forest"): Base estimator family
            (``"random_forest"`` or ``"linear"``).
        cols (list[str] | None, default=None): Optional candidate predictor columns.
        random_state (int | None, default=42): Seed for deterministic fitting.

    References:
        Guyon, I., Weston, J., Barnhill, S., & Vapnik, V. (2002). Gene Selection for
        Cancer Classification using Support Vector Machines. Machine Learning,
        46(1-3):389-422.

    Porting:
        Mirrors ``skfs_rfe.R`` in ``daltoolboxdp``.
        Fidelity: exact scikit-learn ``RFE`` mapping.
    """

    def __init__(
        self,
        attribute: str,
        n_features_to_select: int | float | None = None,
        step: int | float = 1,
        estimator: str = "random_forest",
        cols: list[str] | None = None,
        random_state: int | None = 42,
    ) -> None:
        if estimator not in ("random_forest", "linear"):
            raise ValueError("skfs_rfe: estimator must be 'random_forest' or 'linear'.")
        self.attribute = attribute
        self.n_features_to_select = n_features_to_select
        self.step = step
        self.estimator = estimator
        self.cols = None if cols is None else list(cols)
        self.random_state = None if random_state is None else int(random_state)
        self.features: list[str] | None = None
        self.ranking_: dict[str, int] | None = None
        self.model: RFE | None = None

    def _build_estimator(self, is_clf: bool):
        if self.estimator == "random_forest":
            cls = RandomForestClassifier if is_clf else RandomForestRegressor
            return cls(n_estimators=100, random_state=self.random_state)
        if is_clf:
            return LogisticRegression(max_iter=1000, random_state=self.random_state)
        return Lasso(alpha=0.01, random_state=self.random_state)

    def fit(self, data, **kwargs) -> SkfsRfe:
        df = adjust_dataframe(data)
        candidates = _resolve_feature_cols(df, self.attribute, self.cols)
        if not candidates:
            raise ValueError("skfs_rfe: no numeric candidate features found.")
        is_clf = _is_classification_target(df[self.attribute])
        x = df[candidates].to_numpy(dtype=float)
        y = df[self.attribute].to_numpy(dtype=object if is_clf else float)
        est = self._build_estimator(is_clf)
        n_sel = self.n_features_to_select
        if isinstance(n_sel, (int, np.integer)):
            n_sel = min(int(n_sel), len(candidates))
        self.model = RFE(
            estimator=est,
            n_features_to_select=n_sel,
            step=self.step,
        ).fit(x, y)
        mask = self.model.get_support()
        self.features = [c for c, keep in zip(candidates, mask) if keep]
        self.ranking_ = {
            c: int(r) for c, r in zip(candidates, self.model.ranking_)
        }
        return self

    def transform(self, data, **kwargs) -> pd.DataFrame:
        if self.features is None:
            raise RuntimeError("skfs_rfe: call fit() before transform().")
        df = adjust_dataframe(data)
        keep = list(self.features)
        if self.attribute in df.columns and self.attribute not in keep:
            keep.append(self.attribute)
        return df[keep].copy()


class SkfsModel(DalTransform):
    """Model-based feature selection (SelectFromModel).

    Fits a supervised estimator (Random Forest or L1-regularized Lasso/Logistic
    Regression) and retains predictors whose importance or coefficient magnitude
    meets ``threshold`` (and optionally up to ``max_features``).

    Parameters:
        attribute (str): Target column name.
        threshold (float | str | None, default=None): Importance threshold (e.g.
            ``"mean"``, ``"median"``, ``"1.25*mean"``, or numeric value).
        max_features (int | None, default=None): Optional cap on selected features.
        estimator (str, default="random_forest"): Base estimator family
            (``"random_forest"`` or ``"lasso"``).
        cols (list[str] | None, default=None): Optional candidate predictor columns.
        random_state (int | None, default=42): Seed for deterministic fitting.

    References:
        Tibshirani, R. (1996). Regression Shrinkage and Selection via the Lasso.
        JRSS-B, 58(1):267-288.
        Breiman, L. (2001). Random Forests. Machine Learning, 45(1):5-32.

    Porting:
        Mirrors ``skfs_model.R`` in ``daltoolboxdp``.
        Fidelity: exact scikit-learn ``SelectFromModel`` mapping.
    """

    def __init__(
        self,
        attribute: str,
        threshold: float | str | None = None,
        max_features: int | None = None,
        estimator: str = "random_forest",
        cols: list[str] | None = None,
        random_state: int | None = 42,
    ) -> None:
        if estimator not in ("random_forest", "lasso"):
            raise ValueError("skfs_model: estimator must be 'random_forest' or 'lasso'.")
        self.attribute = attribute
        self.threshold = threshold
        self.max_features = None if max_features is None else int(max_features)
        self.estimator = estimator
        self.cols = None if cols is None else list(cols)
        self.random_state = None if random_state is None else int(random_state)
        self.features: list[str] | None = None
        self.model: SelectFromModel | None = None

    def _build_estimator(self, is_clf: bool, n_classes: int):
        if self.estimator == "random_forest":
            cls = RandomForestClassifier if is_clf else RandomForestRegressor
            return cls(n_estimators=100, random_state=self.random_state)
        if not is_clf:
            return Lasso(alpha=0.01, random_state=self.random_state)
        if _sklearn_version() >= (1, 8):
            solver = "saga" if n_classes > 2 else "liblinear"
            return LogisticRegression(
                l1_ratio=1.0,
                solver=solver,
                max_iter=1000,
                random_state=self.random_state,
            )
        return LogisticRegression(
            penalty="l1",
            solver="liblinear",
            max_iter=1000,
            random_state=self.random_state,
        )

    def fit(self, data, **kwargs) -> SkfsModel:
        df = adjust_dataframe(data)
        candidates = _resolve_feature_cols(df, self.attribute, self.cols)
        if not candidates:
            raise ValueError("skfs_model: no numeric candidate features found.")
        is_clf = _is_classification_target(df[self.attribute])
        x = df[candidates].to_numpy(dtype=float)
        y = df[self.attribute].to_numpy(dtype=object if is_clf else float)
        n_classes = int(pd.Series(y).nunique()) if is_clf else 0
        est = self._build_estimator(is_clf, n_classes)
        max_f = (
            None
            if self.max_features is None
            else min(self.max_features, len(candidates))
        )
        thresh = -np.inf if (self.threshold is None and max_f is not None) else self.threshold
        self.model = SelectFromModel(
            estimator=est,
            threshold=thresh,
            max_features=max_f,
        ).fit(x, y)
        mask = self.model.get_support()
        self.features = [c for c, keep in zip(candidates, mask) if keep]
        return self

    def transform(self, data, **kwargs) -> pd.DataFrame:
        if self.features is None:
            raise RuntimeError("skfs_model: call fit() before transform().")
        df = adjust_dataframe(data)
        keep = list(self.features)
        if self.attribute in df.columns and self.attribute not in keep:
            keep.append(self.attribute)
        return df[keep].copy()
