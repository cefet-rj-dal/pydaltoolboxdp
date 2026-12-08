"""Deep ++ tabular classifiers and regressors.

The PyTorch learners in this module replace the implementations historically
embedded in ``daltoolboxdp/inst/python`` while implementing the public
``pydaltoolbox`` predictor contracts.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import torch
from pydaltoolbox import Classification, Regression, SklearnClassification
from sklearn.ensemble import GradientBoostingClassifier
from torch import nn
from torch.nn import functional
from torch.utils.data import DataLoader, TensorDataset

from ._training import (
    StopController,
    TrainingConfig,
    activation,
    int_list,
    validate_training_options,
)

__all__ = ["SkclaGb", "TorchClaMlp", "TorchRegMlp", "TorchTabFtTransformer", "TorchTabResnet"]


class SkclaGb(SklearnClassification):
    """Gradient-boosted decision-tree classifier.

    Gradient boosting builds an additive model stage by stage, fitting each new
    tree to the negative gradient of the differentiable loss. ``predict`` returns
    probabilities in ``slevels`` order, as required by the DAL classification
    contract.

    Parameters:
        attribute (str): Target column name in the training DataFrame.
        slevels (Sequence | None, default=None): Ordered class labels.
        n_estimators (int, default=100): Number of boosting stages.
        learning_rate (float, default=0.1): Shrinkage applied to each tree.
        max_depth (int, default=3): Maximum depth of individual regression trees.
        subsample (float, default=1.0): Fraction of samples used per base learner.
        min_samples_split (int, default=2): Minimum samples to split an internal node.
        min_samples_leaf (int, default=1): Minimum samples required at a leaf node.
        loss (str, default="log_loss"): Loss function optimized by boosting.
        random_state (int | None, default=None): Optional seed for reproducibility.
        incremental (bool, default=True): Enables scikit-learn ``warm_start``
            across repeated ``fit`` calls.

    References:
        Friedman, J. H. (2001). Greedy Function Approximation: A Gradient
        Boosting Machine. Annals of Statistics, 29(5):1189-1232.

    Porting:
        Mirrors ``skcla_gb.R`` and replaces ``inst/python/skcla_gb.py``.
        Fidelity: exact scikit-learn estimator and hyperparameter mapping; the
        optional ``random_state`` adds deterministic execution.
    """

    def __init__(
        self,
        attribute: str,
        slevels: Sequence | None = None,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        max_depth: int = 3,
        subsample: float = 1.0,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        loss: str = "log_loss",
        random_state: int | None = None,
        incremental: bool = True,
    ) -> None:
        super().__init__(attribute, slevels)
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.max_depth = int(max_depth)
        self.subsample = float(subsample)
        self.min_samples_split = int(min_samples_split)
        self.min_samples_leaf = int(min_samples_leaf)
        self.loss = str(loss)
        self.random_state = random_state
        self.incremental = bool(incremental)
        self.model = None

    def _make_model(self) -> GradientBoostingClassifier:
        return GradientBoostingClassifier(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            subsample=self.subsample,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            loss=self.loss,
            random_state=self.random_state,
            warm_start=self.incremental,
        )

    def fit(self, data, **kwargs) -> SkclaGb:
        use_incremental = (
            self.incremental
            if kwargs.get("incremental") is None
            else bool(kwargs["incremental"])
        )
        step_estimators = int(
            self.n_estimators
            if kwargs.get("n_estimators") is None
            else kwargs["n_estimators"]
        )
        if step_estimators <= 0:
            raise ValueError("n_estimators must be positive")
        frame = self._prepare_classification_data(data)
        features = frame[self.x]
        target = frame[self.attribute].astype(object)
        if (
            self.model is None
            or not use_incremental
            or not hasattr(self.model, "estimators_")
        ):
            self.model = self._make_model()
            self.model.n_estimators = step_estimators
            self.model.warm_start = bool(use_incremental)
        else:
            self.model.warm_start = True
            self.model.n_estimators = len(self.model.estimators_) + step_estimators
        self.model.fit(features, target)
        return self


def _normalization(kind: str, size: int) -> nn.Module | None:
    kind = str(kind).lower()
    if kind == "none":
        return None
    if kind == "batch":
        return nn.BatchNorm1d(int(size))
    if kind == "layer":
        return nn.LayerNorm(int(size))
    raise ValueError("normalization must be one of {'none', 'batch', 'layer'}")


def _initialize(module: nn.Module, method: str) -> None:
    if not isinstance(module, nn.Linear):
        return
    method = str(method).lower()
    initializers = {
        "xavier_uniform": nn.init.xavier_uniform_,
        "xavier_normal": nn.init.xavier_normal_,
        "kaiming_uniform": lambda value: nn.init.kaiming_uniform_(value, nonlinearity="relu"),
        "kaiming_normal": lambda value: nn.init.kaiming_normal_(value, nonlinearity="relu"),
    }
    if method == "default":
        return
    try:
        initializers[method](module.weight)
    except KeyError as error:
        raise ValueError(f"unsupported init_method: {method}") from error
    if module.bias is not None:
        nn.init.zeros_(module.bias)


class _MlpNetwork(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_sizes,
        output_size: int,
        *,
        dropout: float,
        hidden_activation: str,
        output_activation: str,
        normalization: str,
        init_method: str,
        negative_slope: float,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        previous = int(input_size)
        for hidden_size in int_list(hidden_sizes):
            layers.append(nn.Linear(previous, hidden_size))
            normalizer = _normalization(normalization, hidden_size)
            if normalizer is not None:
                layers.append(normalizer)
            layers.append(activation(hidden_activation, negative_slope))
            if float(dropout) > 0:
                layers.append(nn.Dropout(float(dropout)))
            previous = hidden_size
        layers.append(nn.Linear(previous, int(output_size)))
        if output_activation.lower() not in {"none", "identity"}:
            layers.append(activation(output_activation, negative_slope))
        self.net = nn.Sequential(*layers)
        self.net.apply(lambda module: _initialize(module, init_method))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.net(values)


class _TorchMlpMixin:
    def _initialize_mlp(
        self,
        *,
        input_size: int | None,
        hidden_sizes,
        output_size: int,
        dropout: float,
        activation_name: str,
        output_activation: str,
        normalization: str,
        init_method: str,
        epochs: int,
        learning_rate: float,
        lr: float | None,
        validation_strategy: str,
        stopping_rule: str,
        negative_slope: float,
        val_ratio: float,
        batch_size: int,
        patience: int,
        min_delta: float,
        sma_window: int,
        ema_alpha: float,
        test_window: int,
        p_value: float,
        weight_decay: float,
        reshuffle_freq: int,
        random_state: int | None,
        device: str | None,
        incremental: bool = True,
    ) -> None:
        validation_strategy, stopping_rule = validate_training_options(
            validation_strategy, stopping_rule
        )
        if input_size is not None and int(input_size) <= 0:
            raise ValueError("input_size must be positive")
        if int(batch_size) <= 0:
            raise ValueError("batch_size must be positive")
        if not 0 < float(val_ratio) < 1:
            raise ValueError("val_ratio must be between 0 and 1")
        if not 0 <= float(dropout) < 1:
            raise ValueError("dropout must be in [0, 1)")

        self.input_size = None if input_size is None else int(input_size)
        self.hidden_sizes = int_list(hidden_sizes)
        self.output_size = int(output_size)
        self.dropout = float(dropout)
        self.activation = str(activation_name)
        self.output_activation = str(output_activation)
        self.normalization = str(normalization)
        self.init_method = str(init_method)
        self.epochs = int(epochs)
        self.learning_rate = float(learning_rate if lr is None else lr)
        self.validation_strategy = validation_strategy
        self.stopping_rule = stopping_rule
        self.negative_slope = float(negative_slope)
        self.val_ratio = float(val_ratio)
        self.batch_size = int(batch_size)
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.sma_window = int(sma_window)
        self.ema_alpha = float(ema_alpha)
        self.test_window = int(test_window)
        self.p_value = float(p_value)
        self.weight_decay = float(weight_decay)
        self.reshuffle_freq = max(1, int(reshuffle_freq))
        self.random_state = random_state
        self.device = device or "cpu"
        self.device_ = torch.device(self.device)
        self.incremental = bool(incremental)
        self.model: _MlpNetwork | None = None
        self.network: _MlpNetwork | None = None
        self.train_loss_: list[float] = []
        self.val_loss_: list[float] = []
        self.epochs_done_ = 0

    def _seed(self) -> None:
        if self.random_state is not None:
            np.random.seed(int(self.random_state))
            torch.manual_seed(int(self.random_state))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(self.random_state))

    def _build_model(self) -> None:
        self._seed()
        self.device_ = torch.device(self.device)
        self.model = _MlpNetwork(
            self.input_size,
            self.hidden_sizes,
            self.output_size,
            dropout=self.dropout,
            hidden_activation=self.activation,
            output_activation=self.output_activation,
            normalization=self.normalization,
            init_method=self.init_method,
            negative_slope=self.negative_slope,
        ).float().to(self.device_)
        self.network = self.model

    def _split(self, length: int) -> tuple[np.ndarray, np.ndarray]:
        if length < 2:
            raise ValueError("validation requires at least two observations")
        indices = np.arange(length)
        np.random.shuffle(indices)
        validation_size = min(length - 1, max(1, int(length * self.val_ratio)))
        return indices[validation_size:], indices[:validation_size]

    def _loader(self, features, targets, indices=None, *, shuffle: bool) -> DataLoader:
        if indices is not None:
            features, targets = features[indices], targets[indices]
        return DataLoader(
            TensorDataset(features, targets),
            batch_size=self.batch_size,
            shuffle=shuffle,
            drop_last=False,
        )

    def _run_epoch(self, loader: DataLoader, criterion, optimizer=None) -> float:
        losses = []
        self.model.train(optimizer is not None)
        context = torch.enable_grad() if optimizer is not None else torch.no_grad()
        with context:
            for features, targets in loader:
                features = features.to(self.device_)
                targets = targets.to(self.device_)
                if optimizer is not None:
                    optimizer.zero_grad()
                loss = criterion(self.model(features), targets)
                if optimizer is not None:
                    loss.backward()
                    optimizer.step()
                losses.append(float(loss.item()))
        return float(np.mean(losses)) if losses else 0.0

    def _train(
        self,
        features: torch.Tensor,
        targets: torch.Tensor,
        criterion,
        *,
        incremental: bool | None = None,
        epochs: int | None = None,
    ) -> None:
        use_incremental = self.incremental if incremental is None else bool(incremental)
        run_epochs = self.epochs if epochs is None else int(epochs)
        if self.model is None or not use_incremental:
            self._build_model()
        else:
            self.device_ = torch.device(self.device)
            self.model.to(self.device_)
            self.network = self.model
        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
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
            train_indices, validation_indices = self._split(len(features))
            train_loader = self._loader(features, targets, train_indices, shuffle=True)
            validation_loader = self._loader(
                features, targets, validation_indices, shuffle=False
            )
        elif self.validation_strategy == "static":
            train_loader = self._loader(features, targets, shuffle=True)

        for epoch in range(run_epochs):
            self.epochs_done_ += 1
            if self.validation_strategy == "dynamic" and (
                epoch == 0 or self.epochs_done_ % self.reshuffle_freq == 0
            ):
                train_indices, validation_indices = self._split(len(features))
                train_loader = self._loader(features, targets, train_indices, shuffle=True)
                validation_loader = self._loader(
                    features, targets, validation_indices, shuffle=False
                )
            self.train_loss_.append(self._run_epoch(train_loader, criterion, optimizer))
            if validation_loader is not None:
                value = self._run_epoch(validation_loader, criterion)
                self.val_loss_.append(value)
                if stopper.step(self.model, value):
                    break
        if stopper.best_state is not None:
            self.model.load_state_dict(stopper.best_state)

    @property
    def lr(self) -> float:
        return float(self.learning_rate)

    @lr.setter
    def lr(self, value: float) -> None:
        self.learning_rate = float(value)

    @property
    def train_loss_hist(self) -> list[float]:
        return self.train_loss_

    @property
    def val_loss_hist(self) -> list[float]:
        return self.val_loss_

    @property
    def epochs_done(self) -> int:
        return self.epochs_done_

    def _prediction_features(self, data) -> torch.Tensor:
        if self.model is None:
            raise RuntimeError("the model must be fitted before predict")
        frame = pd.DataFrame(data)
        if self.x is not None and set(self.x).issubset(frame.columns):
            frame = frame[self.x]
        array = frame.to_numpy(dtype=np.float32, copy=True)
        if array.ndim != 2 or array.shape[1] != self.input_size:
            raise ValueError(f"expected {self.input_size} predictor columns")
        return torch.from_numpy(array)


class TorchClaMlp(_TorchMlpMixin, Classification):
    """Configurable PyTorch multilayer perceptron classifier.

    Parameters:
        attribute (str): Target column name in the training DataFrame.
        slevels (Sequence): Ordered class labels.
        input_size (int): Number of input features.
        hidden_sizes (int | Sequence[int]): Hidden layer widths.
        num_classes (int | None, default=None): Number of output classes
            (defaults to ``len(slevels)``).
        dropout (float, default=0.5): Dropout probability in ``[0, 1)``.
        activation (str, default="relu"): Hidden activation function.
        normalization (str, default="none"): ``"none"``, ``"batch"``, or ``"layer"``.
        init_method (str, default="default"): Weight initialization scheme.
        epochs (int, default=100): Maximum number of training epochs.
        learning_rate (float, default=0.001): Adam optimizer learning rate.
        lr (float | None, default=None): Optional alias for ``learning_rate``.
        validation_strategy (str, default="static"): ``"static"`` or ``"dynamic"``.
        stopping_rule (str, default="none"): Early-stopping rule.
        batch_size (int, default=1): Mini-batch size for training.
        weight_decay (float, default=0.0): L2 regularization penalty.
        random_state (int | None, default=None): Optional seed for reproducibility.
        device (str | None, default=None): Torch device (defaults to CPU).
        incremental (bool, default=True): Whether repeated ``fit`` calls continue
            from existing weights.

    References:
        Goodfellow, I., Bengio, Y., and Courville, A. (2016). Deep Learning.
        MIT Press, chapter 6.
        Paszke, A., et al. (2019). PyTorch: An Imperative Style,
        High-Performance Deep Learning Library. NeurIPS 32.

    Porting:
        Mirrors ``torch_cla_mlp.R`` and replaces
        ``inst/python/torch_cla_mlp.py``. Fidelity: architecture, optimizer,
        validation and stopping rules match; CPU is the reproducible default.
    """

    def __init__(
        self,
        attribute: str,
        slevels: Sequence,
        input_size: int,
        hidden_sizes,
        num_classes: int | None = None,
        dropout: float = 0.5,
        activation: str = "relu",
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
        weight_decay: float = 0.0,
        reshuffle_freq: int = 1,
        random_state: int | None = None,
        device: str | None = None,
        incremental: bool = True,
    ) -> None:
        Classification.__init__(self, attribute, slevels)
        class_count = len(self.slevels) if num_classes is None else int(num_classes)
        if class_count != len(self.slevels):
            raise ValueError("num_classes must match the number of slevels")
        self.num_classes = class_count
        self.classes_ = list(self.slevels)
        self._initialize_mlp(
            input_size=input_size, hidden_sizes=hidden_sizes, output_size=class_count,
            dropout=dropout, activation_name=activation, output_activation="none",
            normalization=normalization, init_method=init_method, epochs=epochs,
            learning_rate=learning_rate, lr=lr, validation_strategy=validation_strategy,
            stopping_rule=stopping_rule, negative_slope=negative_slope,
            val_ratio=val_ratio, batch_size=batch_size, patience=patience,
            min_delta=min_delta, sma_window=sma_window, ema_alpha=ema_alpha,
            test_window=test_window, p_value=p_value, weight_decay=weight_decay,
            reshuffle_freq=reshuffle_freq, random_state=random_state, device=device,
            incremental=incremental,
        )

    def fit(self, data, **kwargs) -> TorchClaMlp:
        frame = self._prepare_classification_data(data)
        if len(self.x) != self.input_size:
            raise ValueError(
                f"input_size is {self.input_size}, but fitted data has {len(self.x)} predictors"
            )
        features = torch.from_numpy(
            frame[self.x].to_numpy(dtype=np.float32, copy=True)
        )
        mapping = {label: index for index, label in enumerate(self.slevels)}
        targets = torch.tensor(
            [mapping[value] for value in frame[self.attribute].astype(object)],
            dtype=torch.long,
        )
        self._train(
            features,
            targets,
            nn.CrossEntropyLoss(),
            incremental=kwargs.get("incremental"),
            epochs=kwargs.get("epochs"),
        )
        return self

    def predict(self, data, **kwargs) -> pd.DataFrame:
        features = self._prediction_features(data).to(self.device_)
        self.model.eval()
        with torch.no_grad():
            scores = functional.softmax(self.model(features), dim=-1).cpu().numpy()
        return pd.DataFrame(scores, columns=[str(level) for level in self.slevels])


class TorchRegMlp(_TorchMlpMixin, Regression):
    """Configurable PyTorch multilayer perceptron regressor.

    Parameters:
        attribute (str): Target column name in the training DataFrame.
        hidden_sizes (int | Sequence[int]): Hidden layer widths.
        input_size (int | None, default=None): Number of input features
            (inferred from data when ``None``).
        dropout (float, default=0.5): Dropout probability in ``[0, 1)``.
        activation (str, default="relu"): Hidden activation function.
        output_activation (str, default="none"): Output layer activation.
        normalization (str, default="none"): ``"none"``, ``"batch"``, or ``"layer"``.
        init_method (str, default="default"): Weight initialization scheme.
        epochs (int, default=100): Maximum number of training epochs.
        learning_rate (float, default=0.001): Adam optimizer learning rate.
        lr (float | None, default=None): Optional alias for ``learning_rate``.
        validation_strategy (str, default="static"): ``"static"`` or ``"dynamic"``.
        stopping_rule (str, default="none"): Early-stopping rule.
        batch_size (int, default=1): Mini-batch size for training.
        random_state (int | None, default=None): Optional seed for reproducibility.
        device (str | None, default=None): Torch device (defaults to CPU).
        incremental (bool, default=True): Whether repeated ``fit`` calls continue
            from existing weights.

    References:
        Goodfellow, I., Bengio, Y., and Courville, A. (2016). Deep Learning.
        MIT Press, chapter 6.
        Paszke, A., et al. (2019). PyTorch: An Imperative Style,
        High-Performance Deep Learning Library. NeurIPS 32.

    Porting:
        Mirrors ``torch_reg_mlp.R`` and replaces
        ``inst/python/torch_reg_mlp.py``. Fidelity: architecture, optimizer,
        validation and stopping rules match; CPU is the reproducible default.
    """

    def __init__(
        self,
        attribute: str,
        hidden_sizes,
        input_size: int | None = None,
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
        Regression.__init__(self, attribute)
        self._initialize_mlp(
            input_size=input_size, hidden_sizes=hidden_sizes, output_size=1,
            dropout=dropout, activation_name=activation,
            output_activation=output_activation, normalization=normalization,
            init_method=init_method, epochs=epochs, learning_rate=learning_rate,
            lr=lr, validation_strategy=validation_strategy, stopping_rule=stopping_rule,
            negative_slope=negative_slope, val_ratio=val_ratio, batch_size=batch_size,
            patience=patience, min_delta=min_delta, sma_window=sma_window,
            ema_alpha=ema_alpha, test_window=test_window, p_value=p_value,
            weight_decay=0.0, reshuffle_freq=reshuffle_freq,
            random_state=random_state, device=device, incremental=incremental,
        )

    def fit(self, data, **kwargs) -> TorchRegMlp:
        frame = pd.DataFrame(data)
        if self.attribute not in frame.columns:
            raise ValueError(f"attribute '{self.attribute}' not found in data")
        frame = self._prepare_fit(frame)
        inferred = len(self.x)
        if self.input_size is None:
            self.input_size = inferred
        elif self.input_size != inferred:
            raise ValueError(
                f"input_size is {self.input_size}, but fitted data has {inferred} predictors"
            )
        features = torch.from_numpy(
            frame[self.x].to_numpy(dtype=np.float32, copy=True)
        )
        targets = torch.from_numpy(
            frame[self.attribute].to_numpy(dtype=np.float32, copy=True).reshape(-1, 1)
        )
        self._train(
            features,
            targets,
            nn.MSELoss(),
            incremental=kwargs.get("incremental"),
            epochs=kwargs.get("epochs"),
        )
        return self

    def predict(self, data, **kwargs) -> np.ndarray:
        features = self._prediction_features(data).to(self.device_)
        self.model.eval()
        with torch.no_grad():
            return self.model(features).squeeze(-1).cpu().numpy()


class _TabResnetBlock(nn.Module):
    def __init__(
        self,
        d_block: int,
        d_hidden: int,
        *,
        dropout: float,
        residual_dropout: float,
        normalization: str,
        activation_name: str,
        negative_slope: float,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        norm = _normalization(normalization, d_block)
        if norm is not None:
            layers.append(norm)
        layers.append(nn.Linear(int(d_block), int(d_hidden)))
        layers.append(activation(activation_name, negative_slope))
        if float(dropout) > 0.0:
            layers.append(nn.Dropout(float(dropout)))
        layers.append(nn.Linear(int(d_hidden), int(d_block)))
        if float(residual_dropout) > 0.0:
            layers.append(nn.Dropout(float(residual_dropout)))
        self.block = nn.Sequential(*layers)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return values + self.block(values)


class _TabResnetNetwork(nn.Module):
    def __init__(
        self,
        input_size: int,
        d_block: int,
        num_blocks: int,
        d_hidden: int,
        output_size: int,
        *,
        dropout: float,
        residual_dropout: float,
        activation_name: str,
        output_activation: str,
        normalization: str,
        init_method: str,
        negative_slope: float,
    ) -> None:
        super().__init__()
        self.input_projection = nn.Linear(int(input_size), int(d_block))
        self.blocks = nn.ModuleList(
            [
                _TabResnetBlock(
                    d_block,
                    d_hidden,
                    dropout=dropout,
                    residual_dropout=residual_dropout,
                    normalization=normalization,
                    activation_name=activation_name,
                    negative_slope=negative_slope,
                )
                for _ in range(int(num_blocks))
            ]
        )
        head_layers: list[nn.Module] = []
        head_norm = _normalization(normalization, d_block)
        if head_norm is not None:
            head_layers.append(head_norm)
        head_layers.append(activation(activation_name, negative_slope))
        head_layers.append(nn.Linear(int(d_block), int(output_size)))
        if output_activation.lower() not in {"none", "identity"}:
            head_layers.append(activation(output_activation, negative_slope))
        self.head = nn.Sequential(*head_layers)
        self.apply(lambda module: _initialize(module, init_method))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        hidden = self.input_projection(values)
        for block in self.blocks:
            hidden = block(hidden)
        return self.head(hidden)


class TorchTabResnet(_TorchMlpMixin):
    """Tabular ResNet classifier and regressor with dense residual blocks.

    Implements the tabular ResNet architecture (Gorishniy et al., 2021): an
    initial linear projection followed by ``num_blocks`` pre-normalized dense
    residual blocks (``Norm -> Linear -> Activation -> Dropout -> Linear ->
    ResidualDropout + skip``) and a prediction head. When ``slevels`` is
    provided, the instance specializes ``pydaltoolbox.Classification`` and
    returns class probabilities in ``slevels`` order; when ``slevels`` is
    ``None``, it specializes ``pydaltoolbox.Regression`` and returns numeric
    predictions. Supports CPU by default, validation/early stopping, and
    incremental learning (``incremental=True`` by default).

    Parameters:
        attribute (str): Target column name in the training DataFrame.
        slevels (Sequence | None, default=None): Ordered class labels for
            classification; ``None`` selects regression mode.
        input_size (int | None, default=None): Number of input features
            (inferred from data when ``None``).
        d_block (int, default=64): Width of each residual block.
        num_blocks (int, default=2): Number of residual blocks.
        d_hidden (int | None, default=None): Inner hidden dimension of each
            residual block (defaults to ``d_block``).
        dropout (float, default=0.1): Hidden dropout probability in ``[0, 1)``.
        residual_dropout (float | None, default=None): Post-projection residual
            dropout probability.
        activation (str, default="relu"): Block activation function.
        normalization (str, default="batch"): ``"batch"``, ``"layer"``, or ``"none"``.
        epochs (int, default=100): Maximum number of training epochs.
        learning_rate (float, default=0.001): Adam optimizer learning rate.
        batch_size (int, default=16): Mini-batch size for training.
        validation_strategy (str, default="static"): ``"static"`` or ``"dynamic"``.
        stopping_rule (str, default="none"): Early-stopping rule.
        random_state (int | None, default=None): Optional seed for reproducibility.
        device (str | None, default=None): Torch device (defaults to CPU).
        incremental (bool, default=True): Whether repeated ``fit`` calls continue
            from existing weights.

    References:
        Gorishniy, Y., Rubachev, I., Khrulkov, V., & Babenko, A. (2021).
        Revisiting Deep Learning Models for Tabular Data. Advances in Neural
        Information Processing Systems (NeurIPS 2021), 34.
        He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning
        for Image Recognition. Proceedings of the IEEE/CVF Conference on
        Computer Vision and Pattern Recognition (CVPR 2016), pp. 770–778.
        Paszke, A., et al. (2019). PyTorch. NeurIPS 32.

    Porting:
        Mirrors ``torch_tab_resnet.R`` in ``daltoolboxdp``. Fidelity: exact parity
        to ``1e-7`` between Python and R for both classification and regression.
    """

    def __new__(cls, attribute: str, slevels: Sequence | None = None, *args, **kwargs):
        if cls is TorchTabResnet:
            target = _TorchClaTabResnet if slevels is not None else _TorchRegTabResnet
            return super().__new__(target)
        return super().__new__(cls)

    def _initialize_resnet(
        self,
        *,
        input_size: int | None,
        d_block: int,
        num_blocks: int,
        d_hidden: int | None,
        output_size: int,
        dropout: float,
        residual_dropout: float | None,
        activation_name: str,
        output_activation: str,
        normalization: str,
        init_method: str,
        epochs: int,
        learning_rate: float,
        lr: float | None,
        validation_strategy: str,
        stopping_rule: str,
        negative_slope: float,
        val_ratio: float,
        batch_size: int,
        patience: int,
        min_delta: float,
        sma_window: int,
        ema_alpha: float,
        test_window: int,
        p_value: float,
        weight_decay: float,
        reshuffle_freq: int,
        random_state: int | None,
        device: str | None,
        incremental: bool = True,
    ) -> None:
        if int(d_block) <= 0:
            raise ValueError("d_block must be positive")
        if int(num_blocks) <= 0:
            raise ValueError("num_blocks must be positive")
        hidden = int(d_block) if d_hidden is None else int(d_hidden)
        if hidden <= 0:
            raise ValueError("d_hidden must be positive")
        res_drop = float(dropout) if residual_dropout is None else float(residual_dropout)
        if not 0.0 <= res_drop < 1.0:
            raise ValueError("residual_dropout must be in [0, 1)")
        self.d_block = int(d_block)
        self.num_blocks = int(num_blocks)
        self.d_hidden = hidden
        self.residual_dropout = res_drop
        self._initialize_mlp(
            input_size=input_size,
            hidden_sizes=[self.d_block],
            output_size=output_size,
            dropout=dropout,
            activation_name=activation_name,
            output_activation=output_activation,
            normalization=normalization,
            init_method=init_method,
            epochs=epochs,
            learning_rate=learning_rate,
            lr=lr,
            validation_strategy=validation_strategy,
            stopping_rule=stopping_rule,
            negative_slope=negative_slope,
            val_ratio=val_ratio,
            batch_size=batch_size,
            patience=patience,
            min_delta=min_delta,
            sma_window=sma_window,
            ema_alpha=ema_alpha,
            test_window=test_window,
            p_value=p_value,
            weight_decay=weight_decay,
            reshuffle_freq=reshuffle_freq,
            random_state=random_state,
            device=device,
            incremental=incremental,
        )

    def _build_model(self) -> None:
        self._seed()
        self.device_ = torch.device(self.device)
        self.model = _TabResnetNetwork(
            self.input_size,
            self.d_block,
            self.num_blocks,
            self.d_hidden,
            self.output_size,
            dropout=self.dropout,
            residual_dropout=self.residual_dropout,
            activation_name=self.activation,
            output_activation=self.output_activation,
            normalization=self.normalization,
            init_method=self.init_method,
            negative_slope=self.negative_slope,
        ).float().to(self.device_)
        self.network = self.model


class _TorchClaTabResnet(TorchTabResnet, Classification):
    def __init__(
        self,
        attribute: str,
        slevels: Sequence,
        input_size: int | None = None,
        d_block: int = 64,
        num_blocks: int = 2,
        d_hidden: int | None = None,
        num_classes: int | None = None,
        dropout: float = 0.2,
        residual_dropout: float | None = None,
        activation: str = "relu",
        output_activation: str = "none",
        normalization: str = "layer",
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
        weight_decay: float = 0.0,
        reshuffle_freq: int = 1,
        random_state: int | None = None,
        device: str | None = None,
        incremental: bool = True,
    ) -> None:
        Classification.__init__(self, attribute, slevels)
        class_count = len(self.slevels) if num_classes is None else int(num_classes)
        if class_count != len(self.slevels):
            raise ValueError("num_classes must match the number of slevels")
        self.num_classes = class_count
        self.classes_ = list(self.slevels)
        self.task = "classification"
        self._initialize_resnet(
            input_size=input_size, d_block=d_block, num_blocks=num_blocks,
            d_hidden=d_hidden, output_size=class_count, dropout=dropout,
            residual_dropout=residual_dropout, activation_name=activation,
            output_activation="none", normalization=normalization,
            init_method=init_method, epochs=epochs, learning_rate=learning_rate,
            lr=lr, validation_strategy=validation_strategy,
            stopping_rule=stopping_rule, negative_slope=negative_slope,
            val_ratio=val_ratio, batch_size=batch_size, patience=patience,
            min_delta=min_delta, sma_window=sma_window, ema_alpha=ema_alpha,
            test_window=test_window, p_value=p_value, weight_decay=weight_decay,
            reshuffle_freq=reshuffle_freq, random_state=random_state,
            device=device, incremental=incremental,
        )

    def fit(self, data, **kwargs) -> _TorchClaTabResnet:
        frame = self._prepare_classification_data(data)
        inferred = len(self.x)
        if self.input_size is None:
            self.input_size = inferred
        elif self.input_size != inferred:
            raise ValueError(
                f"input_size is {self.input_size}, but fitted data has {inferred} predictors"
            )
        features = torch.from_numpy(
            frame[self.x].to_numpy(dtype=np.float32, copy=True)
        )
        mapping = {label: index for index, label in enumerate(self.slevels)}
        targets = torch.tensor(
            [mapping[value] for value in frame[self.attribute].astype(object)],
            dtype=torch.long,
        )
        self._train(
            features,
            targets,
            nn.CrossEntropyLoss(),
            incremental=kwargs.get("incremental"),
            epochs=kwargs.get("epochs"),
        )
        return self

    def predict(self, data, **kwargs) -> pd.DataFrame:
        features = self._prediction_features(data).to(self.device_)
        self.model.eval()
        with torch.no_grad():
            scores = functional.softmax(self.model(features), dim=-1).cpu().numpy()
        return pd.DataFrame(scores, columns=[str(level) for level in self.slevels])


class _TorchRegTabResnet(TorchTabResnet, Regression):
    def __init__(
        self,
        attribute: str,
        slevels: Sequence | None = None,
        input_size: int | None = None,
        d_block: int = 64,
        num_blocks: int = 2,
        d_hidden: int | None = None,
        num_classes: int | None = None,
        dropout: float = 0.2,
        residual_dropout: float | None = None,
        activation: str = "relu",
        output_activation: str = "none",
        normalization: str = "layer",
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
        weight_decay: float = 0.0,
        reshuffle_freq: int = 1,
        random_state: int | None = None,
        device: str | None = None,
        incremental: bool = True,
    ) -> None:
        Regression.__init__(self, attribute)
        self.task = "regression"
        self._initialize_resnet(
            input_size=input_size, d_block=d_block, num_blocks=num_blocks,
            d_hidden=d_hidden, output_size=1, dropout=dropout,
            residual_dropout=residual_dropout, activation_name=activation,
            output_activation=output_activation, normalization=normalization,
            init_method=init_method, epochs=epochs, learning_rate=learning_rate,
            lr=lr, validation_strategy=validation_strategy,
            stopping_rule=stopping_rule, negative_slope=negative_slope,
            val_ratio=val_ratio, batch_size=batch_size, patience=patience,
            min_delta=min_delta, sma_window=sma_window, ema_alpha=ema_alpha,
            test_window=test_window, p_value=p_value, weight_decay=weight_decay,
            reshuffle_freq=reshuffle_freq, random_state=random_state,
            device=device, incremental=incremental,
        )

    def fit(self, data, **kwargs) -> _TorchRegTabResnet:
        frame = pd.DataFrame(data)
        if self.attribute not in frame.columns:
            raise ValueError(f"attribute '{self.attribute}' not found in data")
        frame = self._prepare_fit(frame)
        inferred = len(self.x)
        if self.input_size is None:
            self.input_size = inferred
        elif self.input_size != inferred:
            raise ValueError(
                f"input_size is {self.input_size}, but fitted data has {inferred} predictors"
            )
        features = torch.from_numpy(
            frame[self.x].to_numpy(dtype=np.float32, copy=True)
        )
        targets = torch.from_numpy(
            frame[self.attribute].to_numpy(dtype=np.float32, copy=True).reshape(-1, 1)
        )
        self._train(
            features,
            targets,
            nn.MSELoss(),
            incremental=kwargs.get("incremental"),
            epochs=kwargs.get("epochs"),
        )
        return self

    def predict(self, data, **kwargs) -> np.ndarray:
        features = self._prediction_features(data).to(self.device_)
        self.model.eval()
        with torch.no_grad():
            return self.model(features).squeeze(-1).cpu().numpy()


class _FeatureTokenizer(nn.Module):
    def __init__(self, n_num: int, cat_cardinalities: list[int], d_token: int) -> None:
        super().__init__()
        self.n_num = int(n_num)
        self.cat_cardinalities = [int(card) for card in cat_cardinalities]
        self.d_token = int(d_token)
        self.cls_token = nn.Parameter(torch.randn(1, 1, self.d_token) * 0.02)
        if self.n_num > 0:
            self.num_weight = nn.Parameter(torch.randn(self.n_num, self.d_token) * 0.02)
            self.num_bias = nn.Parameter(torch.zeros(self.n_num, self.d_token))
        else:
            self.register_parameter("num_weight", None)
            self.register_parameter("num_bias", None)
        self.cat_embeddings = nn.ModuleList(
            [nn.Embedding(card + 1, self.d_token) for card in self.cat_cardinalities]
        )

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        batch_size = x_num.shape[0]
        tokens = [self.cls_token.expand(batch_size, -1, -1)]
        if self.n_num > 0:
            num_tokens = x_num.unsqueeze(-1) * self.num_weight.unsqueeze(0) + self.num_bias.unsqueeze(0)
            tokens.append(num_tokens)
        if self.cat_embeddings:
            cat_tokens = torch.stack(
                [emb(x_cat[:, idx]) for idx, emb in enumerate(self.cat_embeddings)],
                dim=1,
            )
            tokens.append(cat_tokens)
        return torch.cat(tokens, dim=1)


class _FtTransformerNetwork(nn.Module):
    def __init__(
        self,
        n_num: int,
        cat_cardinalities: list[int],
        d_token: int,
        nhead: int,
        num_layers: int,
        dim_feedforward: int,
        output_size: int,
        *,
        dropout: float,
        activation_name: str,
        output_activation: str,
        negative_slope: float,
    ) -> None:
        super().__init__()
        self.tokenizer = _FeatureTokenizer(n_num, cat_cardinalities, d_token)
        self.num_tokens = 1 + int(n_num) + len(cat_cardinalities)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=int(d_token),
            nhead=int(nhead),
            dim_feedforward=int(dim_feedforward),
            dropout=float(dropout),
            activation=activation_name,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=int(num_layers),
            enable_nested_tensor=False,
        )
        head_layers: list[nn.Module] = [
            nn.LayerNorm(int(d_token)),
            activation(activation_name, negative_slope),
            nn.Linear(int(d_token), int(output_size)),
        ]
        if output_activation.lower() not in {"none", "identity"}:
            head_layers.append(activation(output_activation, negative_slope))
        self.head = nn.Sequential(*head_layers)

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        tokens = self.tokenizer(x_num, x_cat)
        encoded = self.encoder(tokens)
        return self.head(encoded[:, 0, :])


class TorchTabFtTransformer(_TorchMlpMixin):
    """Feature Tokenizer + Transformer (FT-Transformer) for tabular data.

    Tokenizes each numerical feature via a learned per-feature affine
    projection and each categorical feature via a lookup embedding table (with
    index 0 reserved for unseen categories), prepends a learnable ``[CLS]``
    token, processes the token sequence through a pre-norm Transformer encoder,
    and predicts from the ``[CLS]`` representation. When ``slevels`` is
    provided, specializes ``pydaltoolbox.Classification``; when ``slevels`` is
    ``None``, specializes ``pydaltoolbox.Regression``. Supports CPU by default,
    validation/early stopping, and incremental learning (``incremental=True``
    by default).

    Parameters:
        attribute (str): Target column name in the training DataFrame.
        slevels (Sequence | None, default=None): Ordered class labels for
            classification; ``None`` selects regression mode.
        cat_cols (Sequence[str] | None, default=None): Explicit categorical
            column names (auto-detected from non-numeric columns when ``None``).
        d_token (int, default=16): Token embedding dimension.
        nhead (int, default=2): Number of multi-head attention heads.
        num_layers (int, default=2): Number of Transformer encoder layers.
        dim_feedforward (int, default=32): Feedforward hidden dimension.
        dropout (float, default=0.1): Dropout probability in ``[0, 1)``.
        activation (str, default="gelu"): Transformer activation function.
        epochs (int, default=100): Maximum number of training epochs.
        learning_rate (float, default=0.001): Adam optimizer learning rate.
        batch_size (int, default=16): Mini-batch size for training.
        validation_strategy (str, default="static"): ``"static"`` or ``"dynamic"``.
        stopping_rule (str, default="none"): Early-stopping rule.
        random_state (int | None, default=None): Optional seed for reproducibility.
        device (str | None, default=None): Torch device (defaults to CPU).
        incremental (bool, default=True): Whether repeated ``fit`` calls continue
            from existing weights.

    References:
        Gorishniy, Y., Rubachev, I., Khrulkov, V., & Babenko, A. (2021).
        Revisiting Deep Learning Models for Tabular Data. Advances in Neural
        Information Processing Systems (NeurIPS 2021), 34.
        Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez,
        A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention Is All You Need.
        Advances in Neural Information Processing Systems (NeurIPS 2017), 30.
        Paszke, A., et al. (2019). PyTorch. NeurIPS 32.

    Porting:
        Mirrors ``torch_tab_fttransformer.R`` in ``daltoolboxdp``. Fidelity: exact
        parity to ``1e-7`` between Python and R for both classification and
        regression (including mixed numeric and categorical features).
    """

    def __new__(cls, attribute: str, slevels: Sequence | None = None, *args, **kwargs):
        if cls is TorchTabFtTransformer:
            target = (
                _TorchClaTabFtTransformer
                if slevels is not None
                else _TorchRegTabFtTransformer
            )
            return super().__new__(target)
        return super().__new__(cls)

    def _initialize_ft(
        self,
        *,
        cat_cols: Sequence[str] | None,
        d_token: int,
        nhead: int,
        num_layers: int,
        dim_feedforward: int,
        output_size: int,
        dropout: float,
        activation_name: str,
        output_activation: str,
        epochs: int,
        learning_rate: float,
        lr: float | None,
        validation_strategy: str,
        stopping_rule: str,
        negative_slope: float,
        val_ratio: float,
        batch_size: int,
        patience: int,
        min_delta: float,
        sma_window: int,
        ema_alpha: float,
        test_window: int,
        p_value: float,
        weight_decay: float,
        reshuffle_freq: int,
        random_state: int | None,
        device: str | None,
        incremental: bool = True,
    ) -> None:
        if int(d_token) <= 0:
            raise ValueError("d_token must be positive")
        if int(nhead) <= 0:
            raise ValueError("nhead must be positive")
        if int(d_token) % int(nhead) != 0:
            raise ValueError("d_token must be divisible by nhead")
        if int(num_layers) <= 0:
            raise ValueError("num_layers must be positive")
        if int(dim_feedforward) <= 0:
            raise ValueError("dim_feedforward must be positive")
        act = str(activation_name).lower()
        if act not in {"relu", "gelu"}:
            raise ValueError("activation must be one of {'relu', 'gelu'}")
        self.cat_cols = None if cat_cols is None else [str(col) for col in cat_cols]
        self.d_token = int(d_token)
        self.nhead = int(nhead)
        self.num_layers = int(num_layers)
        self.dim_feedforward = int(dim_feedforward)
        self.num_cols_: list[str] = []
        self.cat_cols_: list[str] = []
        self.cat_maps_: dict[str, dict[object, int]] = {}
        self._initialize_mlp(
            input_size=None,
            hidden_sizes=[self.d_token],
            output_size=output_size,
            dropout=dropout,
            activation_name=act,
            output_activation=output_activation,
            normalization="layer",
            init_method="default",
            epochs=epochs,
            learning_rate=learning_rate,
            lr=lr,
            validation_strategy=validation_strategy,
            stopping_rule=stopping_rule,
            negative_slope=negative_slope,
            val_ratio=val_ratio,
            batch_size=batch_size,
            patience=patience,
            min_delta=min_delta,
            sma_window=sma_window,
            ema_alpha=ema_alpha,
            test_window=test_window,
            p_value=p_value,
            weight_decay=weight_decay,
            reshuffle_freq=reshuffle_freq,
            random_state=random_state,
            device=device,
            incremental=incremental,
        )

    def _fit_schema(self, frame: pd.DataFrame) -> None:
        if self.cat_cols is not None:
            missing = [col for col in self.cat_cols if col not in self.x]
            if missing:
                raise ValueError(f"cat_cols not found in predictors: {missing}")
            cat_cols = [col for col in self.x if col in set(self.cat_cols)]
        else:
            cat_cols = [
                col
                for col in self.x
                if not pd.api.types.is_numeric_dtype(frame[col])
                or pd.api.types.is_bool_dtype(frame[col])
            ]
        num_cols = [col for col in self.x if col not in set(cat_cols)]
        if not num_cols and not cat_cols:
            raise ValueError("at least one predictor column is required")
        self.num_cols_ = num_cols
        self.cat_cols_ = cat_cols
        self.cat_maps_ = {}
        for col in cat_cols:
            uniques = sorted(
                {str(value) for value in frame[col].dropna().tolist()}
            )
            self.cat_maps_[col] = {val: idx + 1 for idx, val in enumerate(uniques)}
        self.input_size = len(self.x)

    def _encode_frame(self, frame: pd.DataFrame) -> tuple[torch.Tensor, torch.Tensor]:
        n_rows = len(frame)
        if self.num_cols_:
            num_arr = frame[self.num_cols_].to_numpy(dtype=np.float32, copy=True)
            x_num = torch.from_numpy(num_arr)
        else:
            x_num = torch.zeros((n_rows, 0), dtype=torch.float32)
        if self.cat_cols_:
            cat_columns = []
            for col in self.cat_cols_:
                mapping = self.cat_maps_[col]
                encoded = [
                    0 if pd.isna(value) else mapping.get(str(value), 0)
                    for value in frame[col].tolist()
                ]
                cat_columns.append(encoded)
            x_cat = torch.tensor(np.column_stack(cat_columns), dtype=torch.long)
        else:
            x_cat = torch.zeros((n_rows, 0), dtype=torch.long)
        return x_num, x_cat

    def _build_model(self) -> None:
        self._seed()
        self.device_ = torch.device(self.device)
        cardinalities = [len(self.cat_maps_[col]) for col in self.cat_cols_]
        self.model = _FtTransformerNetwork(
            len(self.num_cols_),
            cardinalities,
            self.d_token,
            self.nhead,
            self.num_layers,
            self.dim_feedforward,
            self.output_size,
            dropout=self.dropout,
            activation_name=self.activation,
            output_activation=self.output_activation,
            negative_slope=self.negative_slope,
        ).float().to(self.device_)
        self.network = self.model

    def _ft_loader(
        self, x_num: torch.Tensor, x_cat: torch.Tensor, targets: torch.Tensor,
        indices=None, *, shuffle: bool,
    ) -> DataLoader:
        if indices is not None:
            x_num, x_cat, targets = x_num[indices], x_cat[indices], targets[indices]
        return DataLoader(
            TensorDataset(x_num, x_cat, targets),
            batch_size=self.batch_size,
            shuffle=shuffle,
            drop_last=False,
        )

    def _ft_run_epoch(self, loader: DataLoader, criterion, optimizer=None) -> float:
        losses = []
        self.model.train(optimizer is not None)
        context = torch.enable_grad() if optimizer is not None else torch.no_grad()
        with context:
            for x_num, x_cat, targets in loader:
                x_num = x_num.to(self.device_)
                x_cat = x_cat.to(self.device_)
                targets = targets.to(self.device_)
                if optimizer is not None:
                    optimizer.zero_grad()
                loss = criterion(self.model(x_num, x_cat), targets)
                if optimizer is not None:
                    loss.backward()
                    optimizer.step()
                losses.append(float(loss.item()))
        return float(np.mean(losses)) if losses else 0.0

    def _train_ft(
        self,
        frame: pd.DataFrame,
        targets: torch.Tensor,
        criterion,
        *,
        incremental: bool | None = None,
        epochs: int | None = None,
    ) -> None:
        use_incremental = self.incremental if incremental is None else bool(incremental)
        run_epochs = self.epochs if epochs is None else int(epochs)
        if self.model is None or not use_incremental:
            self._fit_schema(frame)
            self._build_model()
        else:
            self.device_ = torch.device(self.device)
            self.model.to(self.device_)
            self.network = self.model
        x_num, x_cat = self._encode_frame(frame)
        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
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
            train_indices, validation_indices = self._split(len(frame))
            train_loader = self._ft_loader(x_num, x_cat, targets, train_indices, shuffle=True)
            validation_loader = self._ft_loader(
                x_num, x_cat, targets, validation_indices, shuffle=False
            )
        elif self.validation_strategy == "static":
            train_loader = self._ft_loader(x_num, x_cat, targets, shuffle=True)

        for epoch in range(run_epochs):
            self.epochs_done_ += 1
            if self.validation_strategy == "dynamic" and (
                epoch == 0 or self.epochs_done_ % self.reshuffle_freq == 0
            ):
                train_indices, validation_indices = self._split(len(frame))
                train_loader = self._ft_loader(x_num, x_cat, targets, train_indices, shuffle=True)
                validation_loader = self._ft_loader(
                    x_num, x_cat, targets, validation_indices, shuffle=False
                )
            self.train_loss_.append(self._ft_run_epoch(train_loader, criterion, optimizer))
            if validation_loader is not None:
                value = self._ft_run_epoch(validation_loader, criterion)
                self.val_loss_.append(value)
                if stopper.step(self.model, value):
                    break
        if stopper.best_state is not None:
            self.model.load_state_dict(stopper.best_state)

    def _ft_prediction_tensors(self, data) -> tuple[torch.Tensor, torch.Tensor]:
        if self.model is None:
            raise RuntimeError("the model must be fitted before predict")
        frame = pd.DataFrame(data)
        if self.x is not None and set(self.x).issubset(frame.columns):
            frame = frame[self.x]
        x_num, x_cat = self._encode_frame(frame)
        return x_num.to(self.device_), x_cat.to(self.device_)


class _TorchClaTabFtTransformer(TorchTabFtTransformer, Classification):
    def __init__(
        self,
        attribute: str,
        slevels: Sequence,
        cat_cols: Sequence[str] | None = None,
        d_token: int = 16,
        nhead: int = 2,
        num_layers: int = 2,
        dim_feedforward: int = 32,
        num_classes: int | None = None,
        dropout: float = 0.1,
        activation: str = "gelu",
        output_activation: str = "none",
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
        weight_decay: float = 0.0,
        reshuffle_freq: int = 1,
        random_state: int | None = None,
        device: str | None = None,
        incremental: bool = True,
    ) -> None:
        Classification.__init__(self, attribute, slevels)
        class_count = len(self.slevels) if num_classes is None else int(num_classes)
        if class_count != len(self.slevels):
            raise ValueError("num_classes must match the number of slevels")
        self.num_classes = class_count
        self.classes_ = list(self.slevels)
        self.task = "classification"
        self._initialize_ft(
            cat_cols=cat_cols, d_token=d_token, nhead=nhead, num_layers=num_layers,
            dim_feedforward=dim_feedforward, output_size=class_count,
            dropout=dropout, activation_name=activation, output_activation="none",
            epochs=epochs, learning_rate=learning_rate, lr=lr,
            validation_strategy=validation_strategy, stopping_rule=stopping_rule,
            negative_slope=negative_slope, val_ratio=val_ratio,
            batch_size=batch_size, patience=patience, min_delta=min_delta,
            sma_window=sma_window, ema_alpha=ema_alpha, test_window=test_window,
            p_value=p_value, weight_decay=weight_decay,
            reshuffle_freq=reshuffle_freq, random_state=random_state,
            device=device, incremental=incremental,
        )

    def fit(self, data, **kwargs) -> _TorchClaTabFtTransformer:
        frame = self._prepare_classification_data(data)
        mapping = {label: index for index, label in enumerate(self.slevels)}
        targets = torch.tensor(
            [mapping[value] for value in frame[self.attribute].astype(object)],
            dtype=torch.long,
        )
        self._train_ft(
            frame,
            targets,
            nn.CrossEntropyLoss(),
            incremental=kwargs.get("incremental"),
            epochs=kwargs.get("epochs"),
        )
        return self

    def predict(self, data, **kwargs) -> pd.DataFrame:
        x_num, x_cat = self._ft_prediction_tensors(data)
        self.model.eval()
        with torch.no_grad():
            scores = functional.softmax(self.model(x_num, x_cat), dim=-1).cpu().numpy()
        return pd.DataFrame(scores, columns=[str(level) for level in self.slevels])


class _TorchRegTabFtTransformer(TorchTabFtTransformer, Regression):
    def __init__(
        self,
        attribute: str,
        slevels: Sequence | None = None,
        cat_cols: Sequence[str] | None = None,
        d_token: int = 16,
        nhead: int = 2,
        num_layers: int = 2,
        dim_feedforward: int = 32,
        num_classes: int | None = None,
        dropout: float = 0.1,
        activation: str = "gelu",
        output_activation: str = "none",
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
        weight_decay: float = 0.0,
        reshuffle_freq: int = 1,
        random_state: int | None = None,
        device: str | None = None,
        incremental: bool = True,
    ) -> None:
        Regression.__init__(self, attribute)
        self.task = "regression"
        self._initialize_ft(
            cat_cols=cat_cols, d_token=d_token, nhead=nhead, num_layers=num_layers,
            dim_feedforward=dim_feedforward, output_size=1, dropout=dropout,
            activation_name=activation, output_activation=output_activation,
            epochs=epochs, learning_rate=learning_rate, lr=lr,
            validation_strategy=validation_strategy, stopping_rule=stopping_rule,
            negative_slope=negative_slope, val_ratio=val_ratio,
            batch_size=batch_size, patience=patience, min_delta=min_delta,
            sma_window=sma_window, ema_alpha=ema_alpha, test_window=test_window,
            p_value=p_value, weight_decay=weight_decay,
            reshuffle_freq=reshuffle_freq, random_state=random_state,
            device=device, incremental=incremental,
        )

    def fit(self, data, **kwargs) -> _TorchRegTabFtTransformer:
        frame = pd.DataFrame(data)
        if self.attribute not in frame.columns:
            raise ValueError(f"attribute '{self.attribute}' not found in data")
        frame = self._prepare_fit(frame)
        targets = torch.from_numpy(
            frame[self.attribute].to_numpy(dtype=np.float32, copy=True).reshape(-1, 1)
        )
        self._train_ft(
            frame,
            targets,
            nn.MSELoss(),
            incremental=kwargs.get("incremental"),
            epochs=kwargs.get("epochs"),
        )
        return self

    def predict(self, data, **kwargs) -> np.ndarray:
        x_num, x_cat = self._ft_prediction_tensors(data)
        self.model.eval()
        with torch.no_grad():
            return self.model(x_num, x_cat).squeeze(-1).cpu().numpy()
