"""Deep ++ neural sliding-window time-series forecasters."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from pytspredit import TsRegSW
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ._training import (
    StopController,
    TrainingConfig,
    activation,
    int_list,
    validate_training_options,
)
from .supervised import _MlpNetwork

__all__ = ["TorchTsMlp", "TsConv1D", "TsGru", "TsLstm", "TsNbeats", "TsPatchTst", "TsTcn"]


class _TorchTsMixin:
    """Shared legacy-compatible training loop for neural TsRegSW backends."""

    _shuffle_without_validation = False

    def _initialize_training(
        self,
        *,
        epochs: int,
        learning_rate: float,
        lr: float | None,
        validation_strategy: str,
        stopping_rule: str,
        val_ratio: float,
        batch_size: int,
        patience: int,
        min_delta: float,
        sma_window: int,
        ema_alpha: float,
        test_window: int,
        p_value: float,
        reshuffle_freq: int,
        random_state: int | None,
        device: str | None,
        incremental: bool = True,
    ) -> None:
        validation_strategy, stopping_rule = validate_training_options(
            validation_strategy, stopping_rule
        )
        if int(batch_size) <= 0:
            raise ValueError("batch_size must be positive")
        if not 0 < float(val_ratio) < 1:
            raise ValueError("val_ratio must be between 0 and 1")
        self.epochs = int(epochs)
        self.learning_rate = float(learning_rate if lr is None else lr)
        self.validation_strategy = validation_strategy
        self.stopping_rule = stopping_rule
        self.val_ratio = float(val_ratio)
        self.batch_size = int(batch_size)
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.sma_window = int(sma_window)
        self.ema_alpha = float(ema_alpha)
        self.test_window = int(test_window)
        self.p_value = float(p_value)
        self.reshuffle_freq = max(1, int(reshuffle_freq))
        self.random_state = random_state
        self.device = device or "cpu"
        self.device_ = torch.device(self.device)
        self.incremental = bool(incremental)
        self.network: nn.Module | None = None
        self.train_loss_: list[float] = []
        self.val_loss_: list[float] = []
        self.epochs_done_ = 0
        self._fit_incremental: bool | None = None
        self._fit_epochs: int | None = None

    @property
    def lr(self) -> float:
        return float(self.learning_rate)

    @lr.setter
    def lr(self, value: float) -> None:
        self.learning_rate = float(value)

    def fit(self, x, y, **kwargs):
        self._fit_incremental = kwargs.get("incremental")
        self._fit_epochs = kwargs.get("epochs")
        try:
            return super().fit(x, y, **kwargs)
        finally:
            self._fit_incremental = None
            self._fit_epochs = None

    def _seed(self) -> None:
        if self.random_state is not None:
            np.random.seed(int(self.random_state))
            torch.manual_seed(int(self.random_state))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(self.random_state))

    def _build_network(self, input_size: int) -> nn.Module:  # pragma: no cover
        raise NotImplementedError

    def _reshape_features(self, values: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(values)

    def _loader(self, features, targets, indices=None, *, shuffle: bool) -> DataLoader:
        if indices is not None:
            features, targets = features[indices], targets[indices]
        return DataLoader(
            TensorDataset(features, targets),
            batch_size=self.batch_size,
            shuffle=shuffle,
            drop_last=False,
        )

    def _static_split(self, length: int) -> tuple[np.ndarray, np.ndarray]:
        if length < 2:
            raise ValueError("validation requires at least two observations")
        validation_size = min(length - 1, max(1, int(length * self.val_ratio)))
        indices = np.arange(length)
        return indices[:-validation_size], indices[-validation_size:]

    def _dynamic_split(self, length: int) -> tuple[np.ndarray, np.ndarray]:
        if length < 2:
            raise ValueError("validation requires at least two observations")
        indices = np.arange(length)
        np.random.shuffle(indices)
        validation_size = min(length - 1, max(1, int(length * self.val_ratio)))
        return indices[validation_size:], indices[:validation_size]

    def _epoch(self, loader: DataLoader, optimizer=None) -> float:
        criterion = nn.MSELoss()
        losses = []
        self.network.train(optimizer is not None)
        context = torch.enable_grad() if optimizer is not None else torch.no_grad()
        with context:
            for features, targets in loader:
                features = features.float().to(self.device_)
                targets = targets.float().to(self.device_)
                if optimizer is not None:
                    optimizer.zero_grad()
                loss = criterion(self.network(features), targets)
                if optimizer is not None:
                    loss.backward()
                    optimizer.step()
                losses.append(float(loss.item()))
        return float(np.mean(losses)) if losses else 0.0

    def _do_fit(self, x, y):
        frame = pd.DataFrame(x)
        values = frame.to_numpy(dtype=np.float32, copy=True)
        if values.ndim != 2 or values.shape[1] == 0:
            raise ValueError("time-series predictors must be a non-empty matrix")
        if self.input_size is None:
            self.input_size = values.shape[1]
        if values.shape[1] != int(self.input_size):
            raise ValueError(
                f"expected {self.input_size} lagged inputs, received {values.shape[1]}"
            )
        use_incremental = (
            self.incremental
            if self._fit_incremental is None
            else bool(self._fit_incremental)
        )
        run_epochs = self.epochs if self._fit_epochs is None else int(self._fit_epochs)
        if self.network is None or not use_incremental:
            self._seed()
            self.device_ = torch.device(self.device)
            self.network = self._build_network(values.shape[1]).float().to(self.device_)
        else:
            self.device_ = torch.device(self.device)
            self.network.to(self.device_)
        self.model = self.network
        features = self._reshape_features(values)
        targets = torch.from_numpy(np.array(y, dtype=np.float32, copy=True).reshape(-1, 1))
        optimizer = torch.optim.Adam(self.network.parameters(), lr=self.learning_rate)
        config = TrainingConfig(
            batch_size=self.batch_size,
            epochs=run_epochs,
            learning_rate=self.learning_rate,
            validation_strategy=self.validation_strategy,
            stopping_rule=self.stopping_rule,
            val_ratio=self.val_ratio,
            patience=self.patience,
            min_delta=self.min_delta,
            sma_window=self.sma_window,
            ema_alpha=self.ema_alpha,
            test_window=self.test_window,
            p_value=self.p_value,
            reshuffle_freq=self.reshuffle_freq,
        )
        stopper = StopController(config)
        self.train_loss_ = []
        self.val_loss_ = []
        self.epochs_done_ = 0
        train_loader = validation_loader = None
        if self.validation_strategy == "static" and self.stopping_rule != "none":
            train_indices, validation_indices = self._static_split(len(features))
            train_loader = self._loader(features, targets, train_indices, shuffle=True)
            validation_loader = self._loader(
                features, targets, validation_indices, shuffle=False
            )
        elif self.validation_strategy == "static":
            train_loader = self._loader(
                features, targets, shuffle=self._shuffle_without_validation
            )

        for epoch in range(run_epochs):
            self.epochs_done_ += 1
            if self.validation_strategy == "dynamic" and (
                epoch == 0 or self.epochs_done_ % self.reshuffle_freq == 0
            ):
                train_indices, validation_indices = self._dynamic_split(len(features))
                train_loader = self._loader(features, targets, train_indices, shuffle=True)
                validation_loader = self._loader(
                    features, targets, validation_indices, shuffle=False
                )
            self.train_loss_.append(self._epoch(train_loader, optimizer))
            if validation_loader is not None:
                value = self._epoch(validation_loader)
                self.val_loss_.append(value)
                if stopper.step(self.network, value):
                    break
        if stopper.best_state is not None:
            self.network.load_state_dict(stopper.best_state)
        return self

    def _do_predict(self, x) -> np.ndarray:
        if self.network is None:
            raise RuntimeError("the forecaster must be fitted before predict")
        values = pd.DataFrame(x).to_numpy(dtype=np.float32, copy=True)
        features = self._reshape_features(values)
        loader = self._loader(
            features, torch.zeros((len(features), 1)), shuffle=False
        )
        predictions = []
        self.network.eval()
        with torch.no_grad():
            for batch, _ in loader:
                predictions.append(self.network(batch.float().to(self.device_)).cpu())
        return torch.vstack(predictions).squeeze(-1).numpy()

    @property
    def train_loss_hist(self) -> list[float]:
        return self.train_loss_

    @property
    def val_loss_hist(self) -> list[float]:
        return self.val_loss_

    @property
    def epochs_done(self) -> int:
        return self.epochs_done_


class TorchTsMlp(_TorchTsMixin, TsRegSW):
    """Feedforward neural forecaster over selected lagged inputs.

    Parameters:
        preprocess (object | None, default=None): Optional time-series normalizer.
        input_size (int | None, default=None): Number of lagged input features.
        input_map (Sequence[int] | None, default=None): Optional lag index map.
        hidden_sizes (Sequence[int], default=(16, 8)): Hidden layer widths.
        dropout (float, default=0.5): Dropout probability in ``[0, 1)``.
        activation (str, default="relu"): Hidden activation function.
        output_activation (str, default="none"): Output layer activation.
        normalization (str, default="none"): ``"none"``, ``"batch"``, or ``"layer"``.
        init_method (str, default="default"): Weight initialization scheme.
        epochs (int, default=100): Maximum number of training epochs.
        learning_rate (float, default=0.001): Adam optimizer learning rate.
        batch_size (int, default=1): Mini-batch size for training.
        validation_strategy (str, default="static"): ``"static"`` or ``"dynamic"``.
        stopping_rule (str, default="none"): Early-stopping rule.
        random_state (int | None, default=None): Optional seed for reproducibility.
        device (str | None, default=None): Torch device (defaults to CPU).
        incremental (bool, default=True): Whether repeated ``fit`` calls continue
            from existing weights.

    References:
        Zhang, G., Patuwo, B. E., and Hu, M. Y. (1998). Forecasting with
        artificial neural networks: The state of the art. International Journal
        of Forecasting, 14(1):35-62.
        Paszke, A., et al. (2019). PyTorch. NeurIPS 32.

    Porting:
        Mirrors ``torch_ts_mlp.R`` and replaces ``inst/python/torch_ts_mlp.py``.
        Fidelity: exact architecture and training loop; ``TsRegSW`` supplies lag
        mapping, normalization, one-step and recursive multi-step forecasting.
    """

    _shuffle_without_validation = True

    def __init__(
        self,
        preprocess=None,
        input_size: int | None = None,
        input_map=None,
        hidden_sizes=(16, 8),
        dropout: float = 0.5,
        activation: str = "relu",
        output_activation: str = "none",
        normalization: str = "none",
        init_method: str = "default",
        epochs: int = 100,
        learning_rate: float = 0.001,
        lr: float | None = None,
        validation_strategy: str = "static",
        stopping_rule: str = "none",
        negative_slope: float = 0.01,
        val_ratio: float = 0.33,
        batch_size: int = 1,
        patience: int = 3,
        min_delta: float = 0.0,
        sma_window: int = 30,
        ema_alpha: float = 0.2,
        test_window: int = 30,
        p_value: float = 0.05,
        reshuffle_freq: int = 1,
        random_state: int | None = None,
        device: str | None = None,
        incremental: bool = True,
    ) -> None:
        TsRegSW.__init__(self, preprocess, input_size, input_map)
        self.hidden_sizes = int_list(hidden_sizes)
        self.dropout = float(dropout)
        self.activation = str(activation)
        self.output_activation = str(output_activation)
        self.normalization = str(normalization)
        self.init_method = str(init_method)
        self.negative_slope = float(negative_slope)
        self._initialize_training(
            epochs=epochs, learning_rate=learning_rate, lr=lr,
            validation_strategy=validation_strategy, stopping_rule=stopping_rule,
            val_ratio=val_ratio, batch_size=batch_size, patience=patience,
            min_delta=min_delta, sma_window=sma_window, ema_alpha=ema_alpha,
            test_window=test_window, p_value=p_value, reshuffle_freq=reshuffle_freq,
            random_state=random_state, device=device, incremental=incremental,
        )

    def _build_network(self, input_size: int) -> nn.Module:
        return _MlpNetwork(
            input_size, self.hidden_sizes, 1, dropout=self.dropout,
            hidden_activation=self.activation, output_activation=self.output_activation,
            normalization=self.normalization, init_method=self.init_method,
            negative_slope=self.negative_slope,
        )


class _Conv1DNetwork(nn.Module):
    def __init__(
        self, in_channels: int, sequence_length: int, conv_channels, kernel_sizes,
        strides, pooling: str, pool_kernel_size: int, dense_hidden_sizes,
        activation_name: str, negative_slope: float,
    ) -> None:
        super().__init__()
        layers = []
        previous = int(in_channels)
        for channels, kernel, stride in zip(conv_channels, kernel_sizes, strides):
            layers.append(nn.Conv1d(previous, channels, kernel_size=kernel, stride=stride))
            layers.append(activation(activation_name, negative_slope))
            if pooling == "max":
                layers.append(nn.MaxPool1d(pool_kernel_size))
            elif pooling == "avg":
                layers.append(nn.AvgPool1d(pool_kernel_size))
            previous = channels
        self.feature_extractor = nn.Sequential(*layers)
        with torch.no_grad():
            features = self.feature_extractor(
                torch.rand(1, int(in_channels), int(sequence_length))
            )
        head: list[nn.Module] = [nn.Flatten(1, -1)]
        previous = int(np.prod(features.shape[1:]))
        for size in dense_hidden_sizes:
            head.extend([nn.Linear(previous, size), activation(activation_name, negative_slope)])
            previous = size
        head.append(nn.Linear(previous, 1))
        self.regressor = nn.Sequential(*head)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.regressor(self.feature_extractor(values))


class TsConv1D(_TorchTsMixin, TsRegSW):
    """One-dimensional convolutional sliding-window forecaster.

    Parameters:
        preprocess (object | None, default=None): Optional time-series normalizer.
        input_size (int | None, default=None): Number of lagged input features.
        input_map (Sequence[int] | None, default=None): Optional lag index map.
        in_channels (int, default=1): Number of input channels.
        sequence_length (int | None, default=None): Sequence length per channel.
        conv_channels (int | Sequence[int], default=64): Conv1D output channels.
        kernel_sizes (int | Sequence[int] | None, default=None): Conv1D kernel sizes.
        strides (int | Sequence[int], default=1): Conv1D strides.
        pooling (str, default="none"): ``"none"``, ``"max"``, or ``"avg"``.
        pool_kernel_size (int, default=2): Pooling kernel size.
        dense_hidden_sizes (int | Sequence[int], default=50): Dense head widths.
        activation (str, default="relu"): Activation function.
        epochs (int, default=100): Maximum number of training epochs.
        learning_rate (float, default=0.001): Adam optimizer learning rate.
        batch_size (int, default=1): Mini-batch size for training.
        validation_strategy (str, default="static"): ``"static"`` or ``"dynamic"``.
        stopping_rule (str, default="none"): Early-stopping rule.
        random_state (int | None, default=None): Optional seed for reproducibility.
        device (str | None, default=None): Torch device (defaults to CPU).
        incremental (bool, default=True): Whether repeated ``fit`` calls continue
            from existing weights.

    References:
        Bai, S., Kolter, J. Z., and Koltun, V. (2018). An Empirical Evaluation
        of Generic Convolutional and Recurrent Networks for Sequence Modeling.
        arXiv:1803.01271.
        Paszke, A., et al. (2019). PyTorch. NeurIPS 32.

    Porting:
        Mirrors ``ts_conv1d.R`` and replaces ``inst/python/ts_conv1d.py``.
        Fidelity: exact convolutional reshape, dense head and training loop;
        orchestration is inherited from ``TsRegSW``.
    """

    def __init__(
        self, preprocess=None, input_size: int | None = None, input_map=None,
        in_channels: int = 1, sequence_length: int | None = None,
        conv_channels=64, kernel_sizes=None, strides=1, pooling: str = "none",
        pool_kernel_size: int = 2, dense_hidden_sizes=50,
        activation: str = "relu", epochs: int = 100,
        learning_rate: float = 0.001, lr: float | None = None,
        validation_strategy: str = "static", stopping_rule: str = "none",
        negative_slope: float = 0.01, val_ratio: float = 0.33,
        batch_size: int = 1, patience: int = 3, min_delta: float = 0.0,
        sma_window: int = 30, ema_alpha: float = 0.2, test_window: int = 30,
        p_value: float = 0.05, reshuffle_freq: int = 1,
        random_state: int | None = None, device: str | None = None,
        incremental: bool = True,
    ) -> None:
        TsRegSW.__init__(self, preprocess, input_size, input_map)
        if int(in_channels) <= 0:
            raise ValueError("in_channels must be positive")
        pooling = str(pooling).lower()
        if pooling not in {"none", "max", "avg"}:
            raise ValueError("pooling must be one of {'none', 'max', 'avg'}")
        self.in_channels = int(in_channels)
        self.sequence_length = None if sequence_length is None else int(sequence_length)
        self.conv_channels = int_list(conv_channels, default=[64])
        default_kernel = None
        if kernel_sizes is not None:
            default_kernel = int_list(kernel_sizes)
        self.kernel_sizes = default_kernel
        self.strides = int_list(strides, default=[1])
        self.pooling = pooling
        self.pool_kernel_size = int(pool_kernel_size)
        self.dense_hidden_sizes = int_list(dense_hidden_sizes, default=[50])
        self.activation = str(activation)
        self.negative_slope = float(negative_slope)
        self._initialize_training(
            epochs=epochs, learning_rate=learning_rate, lr=lr,
            validation_strategy=validation_strategy, stopping_rule=stopping_rule,
            val_ratio=val_ratio, batch_size=batch_size, patience=patience,
            min_delta=min_delta, sma_window=sma_window, ema_alpha=ema_alpha,
            test_window=test_window, p_value=p_value, reshuffle_freq=reshuffle_freq,
            random_state=random_state, device=device, incremental=incremental,
        )

    def _shape(self, input_size: int) -> tuple[int, int]:
        if input_size % self.in_channels != 0:
            raise ValueError("input_size must be divisible by in_channels")
        inferred = input_size // self.in_channels
        length = inferred if self.sequence_length is None else self.sequence_length
        if length * self.in_channels != input_size:
            raise ValueError("input_size must equal in_channels * sequence_length")
        return self.in_channels, length

    def _build_network(self, input_size: int) -> nn.Module:
        channels, length = self._shape(input_size)
        kernels = self.kernel_sizes or [1 if length == 1 else 2] * len(self.conv_channels)
        if not (len(self.conv_channels) == len(kernels) == len(self.strides)):
            raise ValueError("conv_channels, kernel_sizes and strides must have the same length")
        return _Conv1DNetwork(
            channels, length, self.conv_channels, kernels, self.strides, self.pooling,
            self.pool_kernel_size, self.dense_hidden_sizes, self.activation,
            self.negative_slope,
        )

    def _reshape_features(self, values: np.ndarray) -> torch.Tensor:
        channels, length = self._shape(values.shape[1])
        return torch.from_numpy(values).reshape(len(values), channels, length)


class _LstmNetwork(nn.Module):
    def __init__(
        self, feature_size: int, hidden_size: int, num_layers: int, dropout: float,
        bidirectional: bool, mlp_hidden_sizes, activation_name: str,
        negative_slope: float,
    ) -> None:
        super().__init__()
        effective_dropout = float(dropout) if int(num_layers) > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=feature_size, hidden_size=hidden_size, num_layers=num_layers,
            dropout=effective_dropout, bidirectional=bidirectional, batch_first=True,
        )
        previous = hidden_size * (2 if bidirectional else 1)
        head = []
        for size in mlp_hidden_sizes:
            head.extend([nn.Linear(previous, size), activation(activation_name, negative_slope)])
            previous = size
        head.append(nn.Linear(previous, 1))
        self.fc = nn.Sequential(*head)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        output, _ = self.lstm(values)
        return self.fc(output[:, -1, :])


class TsLstm(_TorchTsMixin, TsRegSW):
    """LSTM sliding-window forecaster with an optional dense head.

    Parameters:
        preprocess (object | None, default=None): Optional time-series normalizer.
        input_size (int | None, default=None): Number of lagged input features.
        input_map (Sequence[int] | None, default=None): Optional lag index map.
        hidden_size (int | None, default=None): LSTM hidden state dimension.
        sequence_length (int | None, default=None): Sequence length for reshaping.
        num_layers (int, default=1): Number of stacked LSTM layers.
        dropout (float, default=0.0): Inter-layer LSTM dropout in ``[0, 1)``.
        bidirectional (bool, default=False): Whether to use a bidirectional LSTM.
        mlp_hidden_sizes (Sequence[int], default=()): Optional dense head widths.
        activation (str, default="relu"): Dense head activation function.
        epochs (int, default=100): Maximum number of training epochs.
        learning_rate (float, default=0.001): Adam optimizer learning rate.
        batch_size (int, default=1): Mini-batch size for training.
        validation_strategy (str, default="static"): ``"static"`` or ``"dynamic"``.
        stopping_rule (str, default="none"): Early-stopping rule.
        random_state (int | None, default=None): Optional seed for reproducibility.
        device (str | None, default=None): Torch device (defaults to CPU).
        incremental (bool, default=True): Whether repeated ``fit`` calls continue
            from existing weights.

    References:
        Hochreiter, S., and Schmidhuber, J. (1997). Long Short-Term Memory.
        Neural Computation, 9(8):1735-1780.
        Paszke, A., et al. (2019). PyTorch. NeurIPS 32.

    Porting:
        Mirrors ``ts_lstm.R`` and replaces ``inst/python/ts_lstm.py``.
        Fidelity: exact sequence reshape, recurrent stack, dense head and
        training loop; one-step/multi-step behavior comes from ``TsRegSW``.
    """

    def __init__(
        self, preprocess=None, input_size: int | None = None, input_map=None,
        hidden_size: int | None = None, sequence_length: int | None = None,
        num_layers: int = 1, dropout: float = 0.0, bidirectional: bool = False,
        mlp_hidden_sizes=(), activation: str = "relu", epochs: int = 100,
        learning_rate: float = 0.001, lr: float | None = None,
        validation_strategy: str = "static", stopping_rule: str = "none",
        negative_slope: float = 0.01, val_ratio: float = 0.33,
        batch_size: int = 1, patience: int = 3, min_delta: float = 0.0,
        sma_window: int = 30, ema_alpha: float = 0.2, test_window: int = 30,
        p_value: float = 0.05, reshuffle_freq: int = 1,
        random_state: int | None = None, device: str | None = None,
        incremental: bool = True,
    ) -> None:
        TsRegSW.__init__(self, preprocess, input_size, input_map)
        self.hidden_size = None if hidden_size is None else int(hidden_size)
        self.sequence_length = None if sequence_length is None else int(sequence_length)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self.bidirectional = bool(bidirectional)
        self.mlp_hidden_sizes = int_list(mlp_hidden_sizes, allow_empty=True)
        self.activation = str(activation)
        self.negative_slope = float(negative_slope)
        self._initialize_training(
            epochs=epochs, learning_rate=learning_rate, lr=lr,
            validation_strategy=validation_strategy, stopping_rule=stopping_rule,
            val_ratio=val_ratio, batch_size=batch_size, patience=patience,
            min_delta=min_delta, sma_window=sma_window, ema_alpha=ema_alpha,
            test_window=test_window, p_value=p_value, reshuffle_freq=reshuffle_freq,
            random_state=random_state, device=device, incremental=incremental,
        )

    def _shape(self, input_size: int) -> tuple[int, int]:
        length = input_size if self.sequence_length is None else self.sequence_length
        if length <= 0 or input_size % length != 0:
            raise ValueError("input_size must be divisible by sequence_length")
        return length, input_size // length

    def _build_network(self, input_size: int) -> nn.Module:
        _, feature_size = self._shape(input_size)
        hidden_size = input_size if self.hidden_size is None else self.hidden_size
        return _LstmNetwork(
            feature_size, hidden_size, self.num_layers, self.dropout,
            self.bidirectional, self.mlp_hidden_sizes, self.activation,
            self.negative_slope,
        )

    def _reshape_features(self, values: np.ndarray) -> torch.Tensor:
        length, feature_size = self._shape(values.shape[1])
        return torch.from_numpy(values).reshape(len(values), length, feature_size)


class _GruNetwork(nn.Module):
    def __init__(
        self, feature_size: int, hidden_size: int, num_layers: int, dropout: float,
        bidirectional: bool, mlp_hidden_sizes, activation_name: str,
        negative_slope: float,
    ) -> None:
        super().__init__()
        effective_dropout = float(dropout) if int(num_layers) > 1 else 0.0
        self.gru = nn.GRU(
            input_size=feature_size, hidden_size=hidden_size, num_layers=num_layers,
            dropout=effective_dropout, bidirectional=bidirectional, batch_first=True,
        )
        previous = hidden_size * (2 if bidirectional else 1)
        head = []
        for size in mlp_hidden_sizes:
            head.extend([nn.Linear(previous, size), activation(activation_name, negative_slope)])
            previous = size
        head.append(nn.Linear(previous, 1))
        self.fc = nn.Sequential(*head)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        output, _ = self.gru(values)
        return self.fc(output[:, -1, :])


class TsGru(_TorchTsMixin, TsRegSW):
    """GRU sliding-window forecaster with an optional dense head.

    Uses a Gated Recurrent Unit (GRU) recurrent backbone with update and reset
    gates to capture temporal dependencies across lagged sliding windows with
    fewer parameters than an equivalent LSTM. Supports univariate and
    multivariate orchestration (via ``TsRegSW`` / ``TsRegswMv``), one-step and
    recursive multi-step forecasting, validation/early stopping, and
    incremental learning (``incremental=True`` by default).

    Parameters:
        preprocess (object | None, default=None): Optional time-series normalizer.
        input_size (int | None, default=None): Number of lagged input features.
        input_map (Sequence[int] | None, default=None): Optional lag index map.
        hidden_size (int | None, default=None): GRU hidden state dimension.
        sequence_length (int | None, default=None): Sequence length for reshaping.
        num_layers (int, default=1): Number of stacked GRU layers.
        dropout (float, default=0.0): Inter-layer GRU dropout in ``[0, 1)``.
        bidirectional (bool, default=False): Whether to use a bidirectional GRU.
        mlp_hidden_sizes (Sequence[int], default=()): Optional dense head widths.
        activation (str, default="relu"): Dense head activation function.
        epochs (int, default=100): Maximum number of training epochs.
        learning_rate (float, default=0.001): Adam optimizer learning rate.
        batch_size (int, default=1): Mini-batch size for training.
        validation_strategy (str, default="static"): ``"static"`` or ``"dynamic"``.
        stopping_rule (str, default="none"): Early-stopping rule.
        random_state (int | None, default=None): Optional seed for reproducibility.
        device (str | None, default=None): Torch device (defaults to CPU).
        incremental (bool, default=True): Whether repeated ``fit`` calls continue
            from existing weights.

    References:
        Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F.,
        Schwenk, H., & Bengio, Y. (2014). Learning Phrase Representations using
        RNN Encoder–Decoder for Statistical Machine Translation. Proceedings of
        the 2014 Conference on Empirical Methods in Natural Language Processing
        (EMNLP), pp. 1724–1734.
        Chung, J., Gulcehre, C., Cho, K., & Bengio, Y. (2014). Empirical
        Evaluation of Gated Recurrent Neural Networks on Sequence Modeling.
        NeurIPS 2014 Workshop on Deep Learning (arXiv:1412.3555).
        Paszke, A., et al. (2019). PyTorch. NeurIPS 32.

    Porting:
        Mirrors ``ts_gru.R`` in ``daltoolboxdp``. Fidelity: exact parity to
        ``1e-7`` between Python and R; one-step/multi-step orchestration comes
        from ``TsRegSW``.
    """

    def __init__(
        self, preprocess=None, input_size: int | None = None, input_map=None,
        hidden_size: int | None = None, sequence_length: int | None = None,
        num_layers: int = 1, dropout: float = 0.0, bidirectional: bool = False,
        mlp_hidden_sizes=(), activation: str = "relu", epochs: int = 100,
        learning_rate: float = 0.001, lr: float | None = None,
        validation_strategy: str = "static", stopping_rule: str = "none",
        negative_slope: float = 0.01, val_ratio: float = 0.33,
        batch_size: int = 1, patience: int = 3, min_delta: float = 0.0,
        sma_window: int = 30, ema_alpha: float = 0.2, test_window: int = 30,
        p_value: float = 0.05, reshuffle_freq: int = 1,
        random_state: int | None = None, device: str | None = None,
        incremental: bool = True,
    ) -> None:
        TsRegSW.__init__(self, preprocess, input_size, input_map)
        if hidden_size is not None and int(hidden_size) <= 0:
            raise ValueError("hidden_size must be positive")
        if int(num_layers) <= 0:
            raise ValueError("num_layers must be positive")
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.hidden_size = None if hidden_size is None else int(hidden_size)
        self.sequence_length = None if sequence_length is None else int(sequence_length)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self.bidirectional = bool(bidirectional)
        self.mlp_hidden_sizes = int_list(mlp_hidden_sizes, allow_empty=True)
        self.activation = str(activation)
        self.negative_slope = float(negative_slope)
        self._initialize_training(
            epochs=epochs, learning_rate=learning_rate, lr=lr,
            validation_strategy=validation_strategy, stopping_rule=stopping_rule,
            val_ratio=val_ratio, batch_size=batch_size, patience=patience,
            min_delta=min_delta, sma_window=sma_window, ema_alpha=ema_alpha,
            test_window=test_window, p_value=p_value, reshuffle_freq=reshuffle_freq,
            random_state=random_state, device=device, incremental=incremental,
        )

    def _shape(self, input_size: int) -> tuple[int, int]:
        length = input_size if self.sequence_length is None else self.sequence_length
        if length <= 0 or input_size % length != 0:
            raise ValueError("input_size must be divisible by sequence_length")
        return length, input_size // length

    def _build_network(self, input_size: int) -> nn.Module:
        _, feature_size = self._shape(input_size)
        hidden_size = input_size if self.hidden_size is None else self.hidden_size
        return _GruNetwork(
            feature_size, hidden_size, self.num_layers, self.dropout,
            self.bidirectional, self.mlp_hidden_sizes, self.activation,
            self.negative_slope,
        )

    def _reshape_features(self, values: np.ndarray) -> torch.Tensor:
        length, feature_size = self._shape(values.shape[1])
        return torch.from_numpy(values).reshape(len(values), length, feature_size)


class _Chomp1d(nn.Module):
    """Remove trailing causal padding so output length matches input length."""

    def __init__(self, chomp_size: int) -> None:
        super().__init__()
        self.chomp_size = int(chomp_size)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        if self.chomp_size == 0:
            return values
        return values[:, :, : -self.chomp_size].contiguous()


class _TemporalBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float,
        activation_name: str,
        negative_slope: float,
    ) -> None:
        super().__init__()
        padding = (int(kernel_size) - 1) * int(dilation)
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding, dilation=dilation),
            _Chomp1d(padding),
            activation(activation_name, negative_slope),
            nn.Dropout(dropout),
            nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding, dilation=dilation),
            _Chomp1d(padding),
            activation(activation_name, negative_slope),
            nn.Dropout(dropout),
        )
        self.downsample = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )
        self.out_activation = activation(activation_name, negative_slope)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.out_activation(self.net(values) + self.downsample(values))


class _TcnNetwork(nn.Module):
    def __init__(
        self,
        in_channels: int,
        num_channels: list[int],
        kernel_size: int,
        dropout: float,
        dense_hidden_sizes: list[int],
        activation_name: str,
        negative_slope: float,
    ) -> None:
        super().__init__()
        blocks = []
        previous = int(in_channels)
        for level, channels in enumerate(num_channels):
            blocks.append(
                _TemporalBlock(
                    previous,
                    int(channels),
                    kernel_size=int(kernel_size),
                    dilation=2**level,
                    dropout=float(dropout),
                    activation_name=activation_name,
                    negative_slope=negative_slope,
                )
            )
            previous = int(channels)
        self.tcn = nn.Sequential(*blocks)
        head = []
        for size in dense_hidden_sizes:
            head.extend([nn.Linear(previous, size), activation(activation_name, negative_slope)])
            previous = size
        head.append(nn.Linear(previous, 1))
        self.fc = nn.Sequential(*head)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        features = self.tcn(values)
        return self.fc(features[:, :, -1])


class TsTcn(_TorchTsMixin, TsRegSW):
    """Temporal Convolutional Network (TCN) sliding-window forecaster.

    Stacks causal dilated 1D residual blocks with exponentially increasing
    dilation factors (``1, 2, 4, ...``) so the receptive field expands over
    long lag windows without future leakage. Supports univariate and
    multivariate orchestration (via ``TsRegSW`` / ``TsRegswMv``), one-step and
    recursive multi-step forecasting, validation/early stopping, and
    incremental learning (``incremental=True`` by default).

    Parameters:
        preprocess (object | None, default=None): Optional time-series normalizer.
        input_size (int | None, default=None): Number of lagged input features.
        input_map (Sequence[int] | None, default=None): Optional lag index map.
        in_channels (int, default=1): Number of input channels.
        sequence_length (int | None, default=None): Sequence length per channel.
        num_channels (Sequence[int], default=(16, 16)): Channel widths for each
            dilated residual block.
        kernel_size (int, default=2): Causal 1D convolution kernel size.
        dropout (float, default=0.0): Block dropout probability in ``[0, 1)``.
        dense_hidden_sizes (Sequence[int], default=()): Optional dense head widths.
        activation (str, default="relu"): Activation function.
        epochs (int, default=100): Maximum number of training epochs.
        learning_rate (float, default=0.001): Adam optimizer learning rate.
        batch_size (int, default=1): Mini-batch size for training.
        validation_strategy (str, default="static"): ``"static"`` or ``"dynamic"``.
        stopping_rule (str, default="none"): Early-stopping rule.
        random_state (int | None, default=None): Optional seed for reproducibility.
        device (str | None, default=None): Torch device (defaults to CPU).
        incremental (bool, default=True): Whether repeated ``fit`` calls continue
            from existing weights.

    References:
        Bai, S., Kolter, J. Z., & Koltun, V. (2018). An Empirical Evaluation of
        Generic Convolutional and Recurrent Networks for Sequence Modeling.
        arXiv:1803.01271.
        Paszke, A., et al. (2019). PyTorch. NeurIPS 32.

    Porting:
        Mirrors ``ts_tcn.R`` in ``daltoolboxdp``. Fidelity: exact parity to
        ``1e-7`` between Python and R; one-step/multi-step orchestration comes
        from ``TsRegSW``.
    """

    def __init__(
        self, preprocess=None, input_size: int | None = None, input_map=None,
        in_channels: int = 1, sequence_length: int | None = None,
        num_channels=(16, 16), kernel_size: int = 2, dropout: float = 0.0,
        dense_hidden_sizes=(), activation: str = "relu", epochs: int = 100,
        learning_rate: float = 0.001, lr: float | None = None,
        validation_strategy: str = "static", stopping_rule: str = "none",
        negative_slope: float = 0.01, val_ratio: float = 0.33,
        batch_size: int = 1, patience: int = 3, min_delta: float = 0.0,
        sma_window: int = 30, ema_alpha: float = 0.2, test_window: int = 30,
        p_value: float = 0.05, reshuffle_freq: int = 1,
        random_state: int | None = None, device: str | None = None,
        incremental: bool = True,
    ) -> None:
        TsRegSW.__init__(self, preprocess, input_size, input_map)
        if int(in_channels) <= 0:
            raise ValueError("in_channels must be positive")
        if int(kernel_size) <= 0:
            raise ValueError("kernel_size must be positive")
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        channels = int_list(num_channels, default=[16, 16])
        self.in_channels = int(in_channels)
        self.sequence_length = None if sequence_length is None else int(sequence_length)
        self.num_channels = channels
        self.kernel_size = int(kernel_size)
        self.dropout = float(dropout)
        self.dense_hidden_sizes = int_list(dense_hidden_sizes, allow_empty=True)
        self.activation = str(activation)
        self.negative_slope = float(negative_slope)
        self._initialize_training(
            epochs=epochs, learning_rate=learning_rate, lr=lr,
            validation_strategy=validation_strategy, stopping_rule=stopping_rule,
            val_ratio=val_ratio, batch_size=batch_size, patience=patience,
            min_delta=min_delta, sma_window=sma_window, ema_alpha=ema_alpha,
            test_window=test_window, p_value=p_value, reshuffle_freq=reshuffle_freq,
            random_state=random_state, device=device, incremental=incremental,
        )

    def _shape(self, input_size: int) -> tuple[int, int]:
        if input_size % self.in_channels != 0:
            raise ValueError("input_size must be divisible by in_channels")
        inferred = input_size // self.in_channels
        length = inferred if self.sequence_length is None else self.sequence_length
        if length * self.in_channels != input_size:
            raise ValueError("input_size must equal in_channels * sequence_length")
        return self.in_channels, length

    def _build_network(self, input_size: int) -> nn.Module:
        channels, _ = self._shape(input_size)
        return _TcnNetwork(
            channels, self.num_channels, self.kernel_size, self.dropout,
            self.dense_hidden_sizes, self.activation, self.negative_slope,
        )

    def _reshape_features(self, values: np.ndarray) -> torch.Tensor:
        channels, length = self._shape(values.shape[1])
        return torch.from_numpy(values).reshape(len(values), channels, length)


def _nbeats_stack_types(stack_types) -> list[str]:
    if isinstance(stack_types, str):
        items = [stack_types]
    else:
        items = list(stack_types)
    if not items:
        raise ValueError("stack_types must not be empty")
    normalized = [str(item).lower() for item in items]
    valid = {"generic", "trend", "seasonality"}
    invalid = [item for item in normalized if item not in valid]
    if invalid:
        raise ValueError(f"stack_types entries must be in {sorted(valid)}, got {invalid}")
    return normalized


class _NbeatsBlock(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int,
        stack_type: str,
        trend_degree: int,
        harmonics: int,
        dropout: float,
        activation_name: str,
        negative_slope: float,
    ) -> None:
        super().__init__()
        self.stack_type = stack_type
        layers: list[nn.Module] = []
        previous = int(input_size)
        for _ in range(int(num_layers)):
            layers.append(nn.Linear(previous, int(hidden_size)))
            layers.append(activation(activation_name, negative_slope))
            if float(dropout) > 0.0:
                layers.append(nn.Dropout(float(dropout)))
            previous = int(hidden_size)
        self.fc = nn.Sequential(*layers)

        if stack_type == "generic":
            theta_dim = int(hidden_size)
            self.theta_b = nn.Linear(int(hidden_size), theta_dim, bias=False)
            self.theta_f = nn.Linear(int(hidden_size), theta_dim, bias=False)
            self.backcast_basis = nn.Linear(theta_dim, int(input_size))
            self.forecast_basis = nn.Linear(theta_dim, 1)
        elif stack_type == "trend":
            theta_dim = int(trend_degree) + 1
            self.theta_b = nn.Linear(int(hidden_size), theta_dim, bias=False)
            self.theta_f = nn.Linear(int(hidden_size), theta_dim, bias=False)
            t_b = torch.linspace(-1.0, 0.0, int(input_size), dtype=torch.float32)
            t_f = torch.tensor([1.0 / max(1, int(input_size))], dtype=torch.float32)
            powers = torch.arange(theta_dim, dtype=torch.float32).unsqueeze(1)
            self.register_buffer("basis_b", t_b.unsqueeze(0) ** powers)
            self.register_buffer("basis_f", t_f.unsqueeze(0) ** powers)
        else:  # seasonality
            theta_dim = 2 * int(harmonics)
            self.theta_b = nn.Linear(int(hidden_size), theta_dim, bias=False)
            self.theta_f = nn.Linear(int(hidden_size), theta_dim, bias=False)
            t_b = torch.arange(int(input_size), dtype=torch.float32) / float(input_size)
            t_f = torch.tensor([1.0], dtype=torch.float32)
            freq = (2.0 * np.pi) * torch.arange(1, int(harmonics) + 1, dtype=torch.float32)
            angles_b = freq.unsqueeze(1) * t_b.unsqueeze(0)
            angles_f = freq.unsqueeze(1) * t_f.unsqueeze(0)
            self.register_buffer("basis_b", torch.cat([torch.cos(angles_b), torch.sin(angles_b)], dim=0))
            self.register_buffer("basis_f", torch.cat([torch.cos(angles_f), torch.sin(angles_f)], dim=0))

    def forward(self, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.fc(values)
        theta_b = self.theta_b(hidden)
        theta_f = self.theta_f(hidden)
        if self.stack_type == "generic":
            return self.backcast_basis(theta_b), self.forecast_basis(theta_f)
        return theta_b @ self.basis_b, theta_f @ self.basis_f


class _NbeatsNetwork(nn.Module):
    def __init__(
        self,
        input_size: int,
        stack_types: list[str],
        num_blocks: int,
        num_layers: int,
        hidden_size: int,
        trend_degree: int,
        harmonics: int,
        share_weights: bool,
        dropout: float,
        activation_name: str,
        negative_slope: float,
    ) -> None:
        super().__init__()
        self.stack_types = list(stack_types)
        self.stacks = nn.ModuleList()
        for stack_type in stack_types:
            if share_weights:
                shared = _NbeatsBlock(
                    input_size, hidden_size, num_layers, stack_type,
                    trend_degree, harmonics, dropout, activation_name, negative_slope,
                )
                self.stacks.append(nn.ModuleList([shared for _ in range(int(num_blocks))]))
            else:
                self.stacks.append(
                    nn.ModuleList(
                        [
                            _NbeatsBlock(
                                input_size, hidden_size, num_layers, stack_type,
                                trend_degree, harmonics, dropout, activation_name, negative_slope,
                            )
                            for _ in range(int(num_blocks))
                        ]
                    )
                )

    def forward_components(self, values: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        residual = values
        total_forecast = torch.zeros((values.shape[0], 1), dtype=values.dtype, device=values.device)
        stack_forecasts: list[torch.Tensor] = []
        for blocks in self.stacks:
            stack_sum = torch.zeros_like(total_forecast)
            for block in blocks:
                backcast, forecast = block(residual)
                residual = residual - backcast
                stack_sum = stack_sum + forecast
            total_forecast = total_forecast + stack_sum
            stack_forecasts.append(stack_sum)
        return total_forecast, stack_forecasts

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        forecast, _ = self.forward_components(values)
        return forecast


class TsNbeats(_TorchTsMixin, TsRegSW):
    """N-BEATS sliding-window forecaster with doubly-residual stacks.

    Implements Neural Basis Expansion Analysis for Time Series (N-BEATS) with
    configurable stacks of residual backcast/forecast blocks. Supports both
    generic stacks (``stack_types=("generic", "generic")``) and interpretable
    trend/seasonality decompositions (``stack_types=("trend", "seasonality")``),
    optional weight sharing across blocks in a stack, one-step and recursive
    multi-step forecasting (via ``TsRegSW`` / ``TsRegswMv``), validation/early
    stopping, and incremental learning (``incremental=True`` by default).

    Parameters:
        preprocess (object | None, default=None): Optional time-series normalizer.
        input_size (int | None, default=None): Number of lagged input features.
        input_map (Sequence[int] | None, default=None): Optional lag index map.
        stack_types (Sequence[str], default=("generic", "generic")): Sequence of
            stack types (``"generic"``, ``"trend"``, ``"seasonality"``).
        num_blocks (int, default=2): Number of residual blocks per stack.
        num_layers (int, default=4): Fully connected layers per block.
        hidden_size (int, default=32): Hidden width inside each block.
        trend_degree (int, default=2): Polynomial degree for trend stacks.
        harmonics (int | None, default=None): Fourier harmonics for seasonality stacks.
        share_weights (bool, default=False): Whether blocks share weights within a stack.
        dropout (float, default=0.0): Dropout probability in ``[0, 1)``.
        activation (str, default="relu"): Activation function.
        epochs (int, default=100): Maximum number of training epochs.
        learning_rate (float, default=0.001): Adam optimizer learning rate.
        batch_size (int, default=1): Mini-batch size for training.
        validation_strategy (str, default="static"): ``"static"`` or ``"dynamic"``.
        stopping_rule (str, default="none"): Early-stopping rule.
        random_state (int | None, default=None): Optional seed for reproducibility.
        device (str | None, default=None): Torch device (defaults to CPU).
        incremental (bool, default=True): Whether repeated ``fit`` calls continue
            from existing weights.

    References:
        Oreshkin, B. N., Carpov, D., Chapados, N., & Bengio, Y. (2020).
        N-BEATS: Neural basis expansion analysis for interpretable time series
        forecasting. International Conference on Learning Representations
        (ICLR 2020).
        Paszke, A., et al. (2019). PyTorch. NeurIPS 32.

    Porting:
        Mirrors ``ts_nbeats.R`` in ``daltoolboxdp``. Fidelity: exact parity to
        ``1e-7`` between Python and R; one-step/multi-step orchestration comes
        from ``TsRegSW``.
    """

    def __init__(
        self, preprocess=None, input_size: int | None = None, input_map=None,
        stack_types=("generic", "generic"), num_blocks: int = 2, num_layers: int = 4,
        hidden_size: int = 32, trend_degree: int = 2, harmonics: int | None = None,
        share_weights: bool = False, dropout: float = 0.0, activation: str = "relu",
        epochs: int = 100, learning_rate: float = 0.001, lr: float | None = None,
        validation_strategy: str = "static", stopping_rule: str = "none",
        negative_slope: float = 0.01, val_ratio: float = 0.33,
        batch_size: int = 1, patience: int = 3, min_delta: float = 0.0,
        sma_window: int = 30, ema_alpha: float = 0.2, test_window: int = 30,
        p_value: float = 0.05, reshuffle_freq: int = 1,
        random_state: int | None = None, device: str | None = None,
        incremental: bool = True,
    ) -> None:
        TsRegSW.__init__(self, preprocess, input_size, input_map)
        stacks = _nbeats_stack_types(stack_types)
        if int(num_blocks) <= 0:
            raise ValueError("num_blocks must be positive")
        if int(num_layers) <= 0:
            raise ValueError("num_layers must be positive")
        if int(hidden_size) <= 0:
            raise ValueError("hidden_size must be positive")
        if int(trend_degree) < 0:
            raise ValueError("trend_degree must be non-negative")
        if harmonics is not None and int(harmonics) <= 0:
            raise ValueError("harmonics must be positive")
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.stack_types = stacks
        self.num_blocks = int(num_blocks)
        self.num_layers = int(num_layers)
        self.hidden_size = int(hidden_size)
        self.trend_degree = int(trend_degree)
        self.harmonics = None if harmonics is None else int(harmonics)
        self.share_weights = bool(share_weights)
        self.dropout = float(dropout)
        self.activation = str(activation)
        self.negative_slope = float(negative_slope)
        self._initialize_training(
            epochs=epochs, learning_rate=learning_rate, lr=lr,
            validation_strategy=validation_strategy, stopping_rule=stopping_rule,
            val_ratio=val_ratio, batch_size=batch_size, patience=patience,
            min_delta=min_delta, sma_window=sma_window, ema_alpha=ema_alpha,
            test_window=test_window, p_value=p_value, reshuffle_freq=reshuffle_freq,
            random_state=random_state, device=device, incremental=incremental,
        )

    def _build_network(self, input_size: int) -> nn.Module:
        harmonics = max(1, int(input_size) // 2) if self.harmonics is None else self.harmonics
        return _NbeatsNetwork(
            input_size, self.stack_types, self.num_blocks, self.num_layers,
            self.hidden_size, self.trend_degree, harmonics, self.share_weights,
            self.dropout, self.activation, self.negative_slope,
        )


class _PatchTstNetwork(nn.Module):
    def __init__(
        self,
        in_channels: int,
        sequence_length: int,
        patch_len: int,
        stride: int,
        d_model: int,
        nhead: int,
        num_layers: int,
        dim_feedforward: int,
        dropout: float,
        activation_name: str,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.sequence_length = int(sequence_length)
        self.patch_len = int(patch_len)
        self.stride = int(stride)
        remainder = (self.sequence_length - self.patch_len) % self.stride
        self.pad_len = 0 if remainder == 0 else self.stride - remainder
        padded_len = self.sequence_length + self.pad_len
        self.num_patches = (padded_len - self.patch_len) // self.stride + 1

        self.patch_embedding = nn.Linear(self.patch_len, int(d_model))
        self.positional_encoding = nn.Parameter(
            torch.randn(1, self.num_patches, int(d_model)) * 0.02
        )
        self.embed_dropout = nn.Dropout(float(dropout))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=int(d_model),
            nhead=int(nhead),
            dim_feedforward=int(dim_feedforward),
            dropout=float(dropout),
            activation=activation_name,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=int(num_layers),
            enable_nested_tensor=False,
        )
        self.head_dropout = nn.Dropout(float(dropout))
        self.head = nn.Linear(self.in_channels * self.num_patches * int(d_model), 1)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        batch_size = values.shape[0]
        # Channel-independent processing: (B, C, L) -> (B * C, L)
        series = values.reshape(batch_size * self.in_channels, self.sequence_length)
        if self.pad_len > 0:
            last = series[:, -1:].repeat(1, self.pad_len)
            series = torch.cat([series, last], dim=1)
        patches = series.unfold(dimension=1, size=self.patch_len, step=self.stride)
        tokens = self.embed_dropout(self.patch_embedding(patches) + self.positional_encoding)
        encoded = self.encoder(tokens)
        flattened = encoded.reshape(batch_size, -1)
        return self.head(self.head_dropout(flattened))


class TsPatchTst(_TorchTsMixin, TsRegSW):
    """PatchTST sliding-window forecaster with channel-independent patching.

    Segments each input channel into overlapping or non-overlapping temporal
    patches, projects patches into Transformer tokens with learnable positional
    encodings, processes every channel independently through a shared
    Transformer encoder backbone, and maps the encoded patch representations to
    the forecast target. Supports univariate and multivariate orchestration
    (via ``TsRegSW`` / ``TsRegswMv``), one-step and recursive multi-step
    forecasting, validation/early stopping, and incremental learning
    (``incremental=True`` by default).

    Parameters:
        preprocess (object | None, default=None): Optional time-series normalizer.
        input_size (int | None, default=None): Number of lagged input features.
        input_map (Sequence[int] | None, default=None): Optional lag index map.
        in_channels (int, default=1): Number of input channels.
        sequence_length (int | None, default=None): Sequence length per channel.
        patch_len (int, default=2): Length of each temporal patch.
        stride (int | None, default=None): Stride between patches (defaults to
            ``patch_len``).
        d_model (int, default=16): Transformer embedding dimension.
        nhead (int, default=2): Number of multi-head attention heads.
        num_layers (int, default=2): Number of Transformer encoder layers.
        dim_feedforward (int, default=32): Feedforward hidden dimension.
        dropout (float, default=0.0): Dropout probability in ``[0, 1)``.
        activation (str, default="gelu"): Transformer activation function.
        epochs (int, default=100): Maximum number of training epochs.
        learning_rate (float, default=0.001): Adam optimizer learning rate.
        batch_size (int, default=1): Mini-batch size for training.
        validation_strategy (str, default="static"): ``"static"`` or ``"dynamic"``.
        stopping_rule (str, default="none"): Early-stopping rule.
        random_state (int | None, default=None): Optional seed for reproducibility.
        device (str | None, default=None): Torch device (defaults to CPU).
        incremental (bool, default=True): Whether repeated ``fit`` calls continue
            from existing weights.

    References:
        Nie, Y., Nguyen, N. H., Sinthong, P., & Kalagnanam, J. (2023). A Time
        Series is Worth 64 Words: Long-term Forecasting with Transformers.
        International Conference on Learning Representations (ICLR 2023).
        Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez,
        A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention Is All You Need.
        Advances in Neural Information Processing Systems (NeurIPS 2017), 30.
        Paszke, A., et al. (2019). PyTorch. NeurIPS 32.

    Porting:
        Mirrors ``ts_patchtst.R`` in ``daltoolboxdp``. Fidelity: exact parity to
        ``1e-7`` between Python and R; one-step/multi-step orchestration comes
        from ``TsRegSW``.
    """

    def __init__(
        self, preprocess=None, input_size: int | None = None, input_map=None,
        in_channels: int = 1, sequence_length: int | None = None,
        patch_len: int = 2, stride: int | None = None, d_model: int = 16,
        nhead: int = 2, num_layers: int = 2, dim_feedforward: int = 32,
        dropout: float = 0.0, activation: str = "gelu", epochs: int = 100,
        learning_rate: float = 0.001, lr: float | None = None,
        validation_strategy: str = "static", stopping_rule: str = "none",
        negative_slope: float = 0.01, val_ratio: float = 0.33,
        batch_size: int = 1, patience: int = 3, min_delta: float = 0.0,
        sma_window: int = 30, ema_alpha: float = 0.2, test_window: int = 30,
        p_value: float = 0.05, reshuffle_freq: int = 1,
        random_state: int | None = None, device: str | None = None,
        incremental: bool = True,
    ) -> None:
        TsRegSW.__init__(self, preprocess, input_size, input_map)
        if int(in_channels) <= 0:
            raise ValueError("in_channels must be positive")
        if int(patch_len) <= 0:
            raise ValueError("patch_len must be positive")
        if stride is not None and int(stride) <= 0:
            raise ValueError("stride must be positive")
        if int(d_model) <= 0:
            raise ValueError("d_model must be positive")
        if int(nhead) <= 0:
            raise ValueError("nhead must be positive")
        if int(d_model) % int(nhead) != 0:
            raise ValueError("d_model must be divisible by nhead")
        if int(num_layers) <= 0:
            raise ValueError("num_layers must be positive")
        if int(dim_feedforward) <= 0:
            raise ValueError("dim_feedforward must be positive")
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        act = str(activation).lower()
        if act not in {"relu", "gelu"}:
            raise ValueError("activation must be one of {'relu', 'gelu'}")
        self.in_channels = int(in_channels)
        self.sequence_length = None if sequence_length is None else int(sequence_length)
        self.patch_len = int(patch_len)
        self.stride = max(1, int(patch_len) // 2) if stride is None else int(stride)
        self.d_model = int(d_model)
        self.nhead = int(nhead)
        self.num_layers = int(num_layers)
        self.dim_feedforward = int(dim_feedforward)
        self.dropout = float(dropout)
        self.activation = act
        self.negative_slope = float(negative_slope)
        self._initialize_training(
            epochs=epochs, learning_rate=learning_rate, lr=lr,
            validation_strategy=validation_strategy, stopping_rule=stopping_rule,
            val_ratio=val_ratio, batch_size=batch_size, patience=patience,
            min_delta=min_delta, sma_window=sma_window, ema_alpha=ema_alpha,
            test_window=test_window, p_value=p_value, reshuffle_freq=reshuffle_freq,
            random_state=random_state, device=device, incremental=incremental,
        )

    def _shape(self, input_size: int) -> tuple[int, int]:
        if input_size % self.in_channels != 0:
            raise ValueError("input_size must be divisible by in_channels")
        inferred = input_size // self.in_channels
        length = inferred if self.sequence_length is None else self.sequence_length
        if length * self.in_channels != input_size:
            raise ValueError("input_size must equal in_channels * sequence_length")
        if length < self.patch_len:
            raise ValueError("sequence_length must be at least patch_len")
        return self.in_channels, length

    def _build_network(self, input_size: int) -> nn.Module:
        channels, length = self._shape(input_size)
        return _PatchTstNetwork(
            channels, length, self.patch_len, self.stride, self.d_model,
            self.nhead, self.num_layers, self.dim_feedforward, self.dropout,
            self.activation,
        )

    def _reshape_features(self, values: np.ndarray) -> torch.Tensor:
        channels, length = self._shape(values.shape[1])
        return torch.from_numpy(values).reshape(len(values), channels, length)
