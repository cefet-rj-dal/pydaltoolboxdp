"""Spectral clustering extension for the Deep ++ Python ecosystem."""
from __future__ import annotations

import numpy as np
from sklearn.cluster import SpectralClustering

from pydaltoolbox.clustering.base import Clusterer
from pydaltoolbox.clustering.metrics import (
    metric_adjusted_rand_index,
    metric_entropy,
    metric_purity,
)

__all__ = ["SkcluSpectral"]


class SkcluSpectral(Clusterer):
    """Spectral clustering via normalized graph Laplacian embedding.

    Spectral clustering constructs an affinity graph among observations, computes
    the leading eigenvectors of its normalized Laplacian, and partitions the low-
    dimensional spectral embedding into ``n_clusters`` groups. This enables discovery
    of non-convex and manifold-structured clusters where centroid-based methods fail.
    Does not support clustering unseen data after ``fit``.

    Parameters:
        n_clusters (int, default=3): Number of clusters to form.
        affinity (str, default="rbf"): How to construct the affinity matrix
            (``"rbf"`` or ``"nearest_neighbors"``).
        gamma (float, default=1.0): Kernel coefficient for the RBF affinity.
        n_neighbors (int, default=10): Number of neighbors when
            ``affinity="nearest_neighbors"``.
        assign_labels (str, default="kmeans"): Strategy to assign labels in the
            embedding space (``"kmeans"``, ``"discretize"``, or ``"cluster_qr"``).
        random_state (int | None, default=42): Optional seed for deterministic
            spectral embedding and label assignment.

    References:
        Ng, A. Y., Jordan, M. I., & Weiss, Y. (2001). On Spectral Clustering:
        Analysis and an Algorithm. NeurIPS 2001, 849-856.
        Von Luxburg, U. (2007). A Tutorial on Spectral Clustering. Statistics and
        Computing, 17(4):395-416.

    Porting:
        Mirrors ``skclu_spectral.R`` in ``daltoolboxdp``.
        Fidelity: exact scikit-learn ``SpectralClustering`` estimator and
        hyperparameter mapping; deterministic under fixed ``random_state``.
    """

    def __init__(
        self,
        n_clusters: int = 3,
        affinity: str = "rbf",
        gamma: float = 1.0,
        n_neighbors: int = 10,
        assign_labels: str = "kmeans",
        random_state: int | None = 42,
    ) -> None:
        super().__init__()
        if n_clusters < 2:
            raise ValueError("skclu_spectral: n_clusters must be at least 2.")
        if affinity not in ("rbf", "nearest_neighbors"):
            raise ValueError(
                "skclu_spectral: affinity must be 'rbf' or 'nearest_neighbors'."
            )
        if assign_labels not in ("kmeans", "discretize", "cluster_qr"):
            raise ValueError(
                "skclu_spectral: assign_labels must be 'kmeans', 'discretize', or 'cluster_qr'."
            )
        self.n_clusters = int(n_clusters)
        self.affinity = affinity
        self.gamma = float(gamma)
        self.n_neighbors = int(n_neighbors)
        self.assign_labels = assign_labels
        self.random_state = None if random_state is None else int(random_state)
        self.labels_: np.ndarray | None = None
        self.eval_external = [metric_entropy, metric_purity, metric_adjusted_rand_index]

    def fit(self, data, **kwargs) -> SkcluSpectral:
        data = self._prepare_fit(data)
        x = data[self.xnames].to_numpy(dtype=float)
        self.model = SpectralClustering(
            n_clusters=self.n_clusters,
            affinity=self.affinity,
            gamma=self.gamma,
            n_neighbors=self.n_neighbors,
            assign_labels=self.assign_labels,
            random_state=self.random_state,
        )
        self.labels_ = self.model.fit_predict(x)
        return self

    def cluster(self, data, **kwargs) -> np.ndarray:
        self._require_fitted()
        return self.labels_
