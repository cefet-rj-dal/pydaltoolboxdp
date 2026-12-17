"""Analytically fitted linear autoencoders with PCA weights."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from pydaltoolbox import AutoencBaseE, AutoencBaseEd
from torch import nn

__all__ = ["AutoencPcaE", "AutoencPcaEd"]


class _PcaNetwork(nn.Module):
    """Frozen tied linear autoencoder executed by PyTorch."""

    def __init__(self, input_size: int, encoding_size: int) -> None:
        super().__init__()
        self.encoder = nn.Linear(input_size, encoding_size, bias=True)
        self.decoder = nn.Linear(encoding_size, input_size, bias=True)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(features))


class _PcaAutoencoderMixin:
    """Shared PCA fit, encoding, and tied linear decoding."""

    def _initialize(
        self,
        *,
        input_size: int,
        encoding_size: int,
        dtype: str = "float32",
        device: str = "cpu",
    ) -> None:
        if int(input_size) <= 0:
            raise ValueError("input_size must be positive")
        if int(encoding_size) <= 0 or int(encoding_size) > int(input_size):
            raise ValueError("encoding_size must be between 1 and input_size")
        self.input_size = int(input_size)
        self.encoding_size = int(encoding_size)
        if dtype not in {"float32", "float64"}:
            raise ValueError("dtype must be 'float32' or 'float64'")
        self.dtype = str(dtype)
        self.torch_dtype = torch.float32 if dtype == "float32" else torch.float64
        self.device = str(device)
        self.device_ = torch.device(self.device)
        self.model: _PcaNetwork | None = None
        self.torch_num_threads_ = int(torch.get_num_threads())
        self.mean_: np.ndarray | None = None
        self.components_: np.ndarray | None = None
        self.singular_values_: np.ndarray | None = None
        self.explained_variance_: np.ndarray | None = None
        self.explained_variance_ratio_: np.ndarray | None = None
        self.train_loss_: list[float] = []
        self.val_loss_: list[float] = []
        self.epochs_done_ = 0

    def _build_model(self) -> None:
        self.model = _PcaNetwork(self.input_size, self.encoding_size)
        self.model = self.model.to(device=self.device_, dtype=self.torch_dtype)

    def _load_network_weights(self) -> None:
        self._require_parameters()
        self._build_model()
        components = torch.as_tensor(
            self.components_, dtype=self.torch_dtype, device=self.device_
        )
        mean = torch.as_tensor(
            self.mean_, dtype=self.torch_dtype, device=self.device_
        )
        with torch.no_grad():
            self.model.encoder.weight.copy_(components.T)
            self.model.encoder.bias.copy_(-(components.T @ mean))
            self.model.decoder.weight.copy_(components)
            self.model.decoder.bias.copy_(mean)
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.model.eval()

    def _array(self, data) -> np.ndarray:
        array = data.to_numpy() if isinstance(data, pd.DataFrame) else np.asarray(data)
        array = np.asarray(array, dtype=np.float64)
        if array.ndim != 2:
            raise ValueError("autoencoder data must be a two-dimensional array")
        if array.shape[1] != self.input_size:
            raise ValueError(
                f"expected {self.input_size} features, received {array.shape[1]}"
            )
        if array.shape[0] < 2:
            raise ValueError("PCA autoencoder requires at least two observations")
        if not np.isfinite(array).all():
            raise ValueError("autoencoder data contains non-finite values")
        return array

    @staticmethod
    def _canonicalize_signs(components: np.ndarray) -> np.ndarray:
        """Resolve the arbitrary SVD sign without changing the PCA solution."""
        result = components.copy()
        for index in range(result.shape[1]):
            column = result[:, index]
            pivot = int(np.argmax(np.abs(column)))
            if column[pivot] < 0:
                result[:, index] *= -1.0
        return result

    def fit(self, data, **kwargs):
        """Fit the globally optimal tied linear autoencoder by exact SVD."""
        del kwargs
        array = self._array(data)
        self.mean_ = array.mean(axis=0)
        centered = array - self.mean_
        _, singular_values, right_vectors = np.linalg.svd(
            centered, full_matrices=False
        )
        if self.encoding_size > right_vectors.shape[0]:
            raise ValueError(
                "encoding_size cannot exceed the rank available from the observations"
            )
        self.components_ = self._canonicalize_signs(
            right_vectors[: self.encoding_size].T
        )
        self.singular_values_ = singular_values[: self.encoding_size].copy()
        all_variance = singular_values**2 / (array.shape[0] - 1)
        self.explained_variance_ = all_variance[: self.encoding_size].copy()
        total_variance = float(all_variance.sum())
        self.explained_variance_ratio_ = (
            self.explained_variance_ / total_variance
            if total_variance > 0
            else np.zeros(self.encoding_size, dtype=np.float64)
        )
        self._load_network_weights()
        reconstruction = self.reconstruct(array)
        self.train_loss_ = [float(np.mean((array - reconstruction) ** 2))]
        self.val_loss_ = []
        self.epochs_done_ = 0
        return self

    def set_fitted_parameters(
        self,
        mean,
        components,
        singular_values=None,
        explained_variance=None,
        explained_variance_ratio=None,
        train_loss=None,
    ):
        """Load an equivalent PCA solution computed by a host-language LAPACK.

        Host-language PCA supplies the weights; PyTorch performs every forward
        encoder and decoder pass.
        """
        mean = np.asarray(mean, dtype=np.float64).reshape(-1)
        components = np.asarray(components, dtype=np.float64)
        if mean.shape != (self.input_size,):
            raise ValueError("mean has an incompatible shape")
        if components.shape != (self.input_size, self.encoding_size):
            raise ValueError("components have an incompatible shape")
        if not np.isfinite(mean).all() or not np.isfinite(components).all():
            raise ValueError("PCA parameters contain non-finite values")
        self.mean_ = mean.copy()
        self.components_ = components.copy()
        self.singular_values_ = (
            np.asarray(singular_values, dtype=np.float64).reshape(-1).copy()
            if singular_values is not None
            else np.empty(0, dtype=np.float64)
        )
        self.explained_variance_ = (
            np.asarray(explained_variance, dtype=np.float64).reshape(-1).copy()
            if explained_variance is not None
            else np.empty(0, dtype=np.float64)
        )
        self.explained_variance_ratio_ = (
            np.asarray(explained_variance_ratio, dtype=np.float64)
            .reshape(-1)
            .copy()
            if explained_variance_ratio is not None
            else np.empty(0, dtype=np.float64)
        )
        self.train_loss_ = [] if train_loss is None else [float(train_loss)]
        self.val_loss_ = []
        self.epochs_done_ = 0
        self._load_network_weights()
        return self

    def _require_parameters(self) -> None:
        if self.mean_ is None or self.components_ is None:
            raise RuntimeError("the PCA autoencoder parameters are missing")

    def _require_fitted(self) -> None:
        self._require_parameters()
        if self.model is None:
            raise RuntimeError("the PCA autoencoder must be fitted before transform")

    def _tensor(self, array: np.ndarray) -> torch.Tensor:
        # Reticulate can expose a read-only NumPy view. ``torch.tensor`` makes
        # an owned copy and therefore avoids undefined writes in PyTorch.
        return torch.tensor(array, dtype=self.torch_dtype, device=self.device_)

    def encode(self, data) -> np.ndarray:
        self._require_fitted()
        with torch.no_grad():
            encoded = self.model.encoder(self._tensor(self._array(data)))
        return encoded.cpu().numpy()

    def reconstruct(self, data) -> np.ndarray:
        self._require_fitted()
        with torch.no_grad():
            reconstructed = self.model(self._tensor(self._array(data)))
        return reconstructed.cpu().numpy()

    @property
    def encoder_weights_(self) -> np.ndarray:
        self._require_parameters()
        return self.components_

    @property
    def decoder_weights_(self) -> np.ndarray:
        self._require_parameters()
        return self.components_.T


class AutoencPcaE(_PcaAutoencoderMixin, AutoencBaseE):
    """PCA-equivalent tied linear autoencoder returning latent scores.

    The weights are fitted analytically via exact SVD rather than iterative
    gradient descent, then loaded into frozen PyTorch ``nn.Linear`` layers
    that execute every forward pass. The encoder computes ``(X - mean) @ W``,
    where the columns of ``W`` are the leading right singular vectors of the
    centered training matrix, minimizing squared reconstruction error under a
    rank-``encoding_size`` linear bottleneck.

    Parameters:
        input_size: Number of input features per observation.
        encoding_size: Number of retained principal components
            (``1 <= encoding_size <= input_size``).
        dtype: PyTorch floating-point precision for forward passes, either
            ``"float32"`` (default) or ``"float64"``.
        device: PyTorch execution device, e.g. ``"cpu"`` (default) or
            ``"cuda"``.

    References:
        Bourlard, H., & Kamp, Y. (1988). Auto-association by multilayer
        perceptrons and singular value decomposition. Biological Cybernetics,
        59(4-5), 291-294. doi:10.1007/BF00332918.
        Baldi, P., & Hornik, K. (1989). Neural networks and principal
        component analysis: Learning from examples without local minima.
        Neural Networks, 2(1), 53-58. doi:10.1016/0893-6080(89)90014-2.
        Jolliffe, I. T. (2002). Principal Component Analysis (2nd ed.).
        Springer. doi:10.1007/b98835.

    Porting:
        Mirrors autoenc_pca_e.R. Fidelity: exact (analytic PCA weights loaded
        into frozen PyTorch linear layers; forward passes follow the
        configured dtype and device).
    """

    def __init__(
        self,
        input_size: int,
        encoding_size: int,
        dtype: str = "float32",
        device: str = "cpu",
    ) -> None:
        AutoencBaseE.__init__(self, input_size, encoding_size)
        self._initialize(
            input_size=input_size,
            encoding_size=encoding_size,
            dtype=dtype,
            device=device,
        )

    def transform(self, data, **kwargs) -> np.ndarray:
        del kwargs
        return self.encode(data)


class AutoencPcaEd(_PcaAutoencoderMixin, AutoencBaseEd):
    """PCA-equivalent tied linear autoencoder returning reconstructions.

    Fits the leading ``encoding_size`` principal components analytically via
    exact SVD, loads the tied weights into frozen PyTorch ``nn.Linear``
    layers, and reconstructs observations as ``Z @ W.T + mean`` — achieving
    the global minimum of squared reconstruction error for a linear
    bottleneck of rank ``encoding_size``.

    Parameters:
        input_size: Number of input features per observation.
        encoding_size: Number of retained principal components
            (``1 <= encoding_size <= input_size``).
        dtype: PyTorch floating-point precision for forward passes, either
            ``"float32"`` (default) or ``"float64"``.
        device: PyTorch execution device, e.g. ``"cpu"`` (default) or
            ``"cuda"``.

    References:
        Bourlard, H., & Kamp, Y. (1988). Auto-association by multilayer
        perceptrons and singular value decomposition. Biological Cybernetics,
        59(4-5), 291-294. doi:10.1007/BF00332918.
        Baldi, P., & Hornik, K. (1989). Neural networks and principal
        component analysis: Learning from examples without local minima.
        Neural Networks, 2(1), 53-58. doi:10.1016/0893-6080(89)90014-2.
        Jolliffe, I. T. (2002). Principal Component Analysis (2nd ed.).
        Springer. doi:10.1007/b98835.

    Porting:
        Mirrors autoenc_pca_ed.R. Fidelity: exact (analytic PCA weights loaded
        into frozen PyTorch linear layers; forward passes follow the
        configured dtype and device).
    """

    def __init__(
        self,
        input_size: int,
        encoding_size: int,
        dtype: str = "float32",
        device: str = "cpu",
    ) -> None:
        AutoencBaseEd.__init__(self, input_size, encoding_size)
        self._initialize(
            input_size=input_size,
            encoding_size=encoding_size,
            dtype=dtype,
            device=device,
        )

    def transform(self, data, **kwargs) -> np.ndarray:
        del kwargs
        return self.reconstruct(data)
