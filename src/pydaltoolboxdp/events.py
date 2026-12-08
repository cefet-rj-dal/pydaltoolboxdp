"""Deep ++ event detectors built on the pyharbinger contract."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from pyharbinger import Harbinger
from pyharbinger.harbinger import as_series_array
from pytspredit import TsNormGminmax, ts_data
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ._training import StopController, TrainingConfig, validate_training_options
from .autoencoder import AutoencEd

__all__ = ["HanAutoencoder", "HanTranAd", "HcpWaypoint"]


def _finite_series(serie) -> np.ndarray:
    if serie is None:
        raise ValueError("No data was provided for computation")
    values = as_series_array(serie)
    return values[np.isfinite(values)]


def _reconstruct(model, windows) -> np.ndarray:
    reconstructed = model.transform(windows)
    return np.asarray(reconstructed, dtype=float)


class HanAutoencoder(Harbinger):
    """Reconstruction-based anomaly detector over sliding windows.

    The detector normalizes overlapping windows, trains an encoder-decoder on
    them, and applies the Harbinger residual filtering pipeline to the summed
    reconstruction error of each window.

    Parameters:
        input_size (int): Sliding window length (number of time steps).
        encoding_size (int): Latent bottleneck size of the underlying autoencoder.
        encoder_class (type, default=AutoencEd): Encoder-decoder class to
            instantiate when ``encoder`` is ``None``.
        encoder (object | None, default=None): Optional pre-configured
            encoder-decoder instance.
        preprocess (object | None, default=None): Optional time-series
            normalizer (defaults to ``TsNormGMinMax``).
        **encoder_kwargs: Extra keyword arguments forwarded to ``encoder_class``.

    References:
        Sakurada, M., and Yairi, T. (2014). Anomaly Detection Using
        Autoencoders with Nonlinear Dimensionality Reduction. MLSDA 2014.
        Salles, R., et al. (2020). Harbinger: Um framework para integração e
        análise de métodos de detecção de eventos em séries temporais. SBBD.

    Porting:
        Mirrors ``han_autoencoder.R``. Fidelity: exact orchestration, global
        min-max preprocessing, residual aggregation, thresholding and index
        restoration; the concrete autoencoder is supplied by Deep ++.
    """

    def __init__(
        self,
        input_size: int,
        encoding_size: int,
        encoder_class=AutoencEd,
        *,
        encoder=None,
        preprocess=None,
        **encoder_kwargs,
    ) -> None:
        super().__init__()
        if int(input_size) <= 0 or int(encoding_size) <= 0:
            raise ValueError("input_size and encoding_size must be positive")
        if encoder is not None and encoder_kwargs:
            raise ValueError("encoder_kwargs cannot be used with an encoder instance")
        self.input_size = int(input_size)
        self.encoding_size = int(encoding_size)
        self.model = (
            encoder
            if encoder is not None
            else encoder_class(self.input_size, self.encoding_size, **encoder_kwargs)
        )
        self.preprocess = preprocess if preprocess is not None else TsNormGminmax()

    def fit(self, serie, **kwargs) -> HanAutoencoder:
        windows = ts_data(_finite_series(serie), self.input_size)
        self.preprocess.fit(windows)
        normalized = self.preprocess.transform(windows)
        self.model.fit(normalized, **kwargs)
        return self

    def detect(self, serie, **kwargs) -> pd.DataFrame:
        if serie is None:
            raise ValueError("No data was provided for computation")
        self._store_refs(serie)
        windows = ts_data(self.serie, self.input_size)
        normalized = self.preprocess.transform(windows)
        values = windows.iloc[:, -1].to_numpy(dtype=float)
        reconstructed = _reconstruct(self.model, normalized)
        residuals = self.har_distance(
            np.sum(normalized.to_numpy(dtype=float) - reconstructed, axis=1)
        )
        outliers = self.har_outliers(residuals)
        selection = self.har_outliers_check(outliers, residuals, values)

        padding = self.input_size - 1
        full_residuals = np.concatenate([np.zeros(padding), residuals])
        anomalies = np.concatenate(
            [np.zeros(padding, dtype=bool), selection.mask]
        )
        self.last_res_ = full_residuals
        self.last_threshold_ = selection.threshold
        detection = self._restore_refs(
            anomalies=anomalies,
            res=full_residuals,
            threshold=selection.threshold,
        )
        self.last_res_ = np.asarray(detection.attrs["res"], dtype=float)
        return detection


class HcpWaypoint(Harbinger):
    """Adaptive autoencoder and bilateral-CUSUM change-point detector.

    An autoencoder learns a reference regime from normalized sliding windows.
    Reconstruction errors are standardized against a recent buffer and fed to
    bilateral CUSUM supervisors; confirmed drift retrains the representation on
    the latest regime.

    Parameters:
        input_size (int): Sliding window length.
        encoding_size (int): Latent bottleneck size of the underlying autoencoder.
        warmup (int, default=500): Number of initial observations used for the
            reference regime.
        retrain_size (int, default=300): Window count used when retraining after
            confirmed drift.
        buffer_size (int, default=100): Rolling residual buffer length for
            standardization.
        k_factor (float, default=0.35): CUSUM reference slack parameter.
        h_low (float, default=3.5): Lower CUSUM warning threshold.
        h_high (float, default=6.0): Upper CUSUM drift confirmation threshold.
        prob_tau (float, default=0.997): Quantile used to set the residual
            threshold ``tau``.
        epochs_init (int, default=40): Training epochs for initial warm-up fit.
        epochs_retrain (int, default=20): Training epochs for adaptive retraining.
        encoder_class (type, default=AutoencEd): Encoder-decoder class when
            ``encoder`` is ``None``.
        encoder (object | None, default=None): Optional pre-configured
            encoder-decoder instance.
        preprocess (object | None, default=None): Optional time-series normalizer.
        **encoder_kwargs: Extra keyword arguments forwarded to ``encoder_class``.

    References:
        Ogasawara, E., Salles, R., Porto, F., and Pacitti, E. (2025). Event
        Detection in Time Series.
        Salles, R., et al. (2020). Harbinger: Um framework para integração e
        análise de métodos de detecção de eventos em séries temporais. SBBD.
        Ygorra, B., et al. (2021). Monitoring loss of tropical forest cover
        from Sentinel-1 time-series: A CuSum-based approach.
        Ygorra, B., et al. (2024). A near-real-time tropical deforestation
        monitoring algorithm based on the CuSum change detection method.
        De Ryck, T., et al. (2021). Change Point Detection in Time Series Data
        Using Autoencoders with a Time-Invariant Representation.
        Cao, Z., et al. (2024). Change Point Detection in Multi-Channel Time
        Series via a Time-Invariant Representation.
        Corizzo, R., et al. (2022). CPDGA: Change point driven growing
        auto-encoder for lifelong anomaly detection.

    Porting:
        Mirrors ``hcp_waypoint.R``. Fidelity: exact warm-up, rolling residual
        standardization, bilateral CUSUM, drift confirmation and adaptive
        retraining; indices exposed by Python remain zero-based.
    """

    def __init__(
        self,
        input_size: int,
        encoding_size: int,
        warmup: int = 500,
        retrain_size: int = 300,
        buffer_size: int = 100,
        k_factor: float = 0.35,
        h_low: float = 3.5,
        h_high: float = 6.0,
        prob_tau: float = 0.997,
        epochs_init: int = 40,
        epochs_retrain: int = 20,
        encoder_class=AutoencEd,
        *,
        encoder=None,
        preprocess=None,
        **encoder_kwargs,
    ) -> None:
        super().__init__()
        if int(input_size) <= 0 or int(encoding_size) <= 0:
            raise ValueError("input_size and encoding_size must be positive")
        if min(int(warmup), int(retrain_size), int(buffer_size)) <= 0:
            raise ValueError("warmup, retrain_size and buffer_size must be positive")
        if not 0 < float(prob_tau) < 1:
            raise ValueError("prob_tau must be between 0 and 1")
        if encoder is not None and encoder_kwargs:
            raise ValueError("encoder_kwargs cannot be used with an encoder instance")
        self.input_size = int(input_size)
        self.encoding_size = int(encoding_size)
        self.warmup = int(warmup)
        self.retrain_size = int(retrain_size)
        self.buffer_size = int(buffer_size)
        self.k_factor = float(k_factor)
        self.h_low = float(h_low)
        self.h_high = float(h_high)
        self.prob_tau = float(prob_tau)
        self.epochs_init = int(epochs_init)
        self.epochs_retrain = int(epochs_retrain)
        self.model = (
            encoder
            if encoder is not None
            else encoder_class(self.input_size, self.encoding_size, **encoder_kwargs)
        )
        self.preprocess = preprocess if preprocess is not None else TsNormGminmax()
        self.tau_: float | None = None
        self.tau_path_: np.ndarray | None = None
        self.drift_indices_: list[int] = []
        self._fitted = False

    def fit(self, serie, **kwargs) -> HcpWaypoint:
        values = _finite_series(serie)
        training = values[: self.warmup]
        windows = ts_data(training, self.input_size)
        self.preprocess.fit(windows)
        normalized = self.preprocess.transform(windows)
        self.model.fit(normalized, epochs=self.epochs_init, **kwargs)
        self._fitted = True
        return self

    @staticmethod
    def _mse(model, normalized) -> np.ndarray:
        matrix = normalized.to_numpy(dtype=float)
        reconstructed = _reconstruct(model, normalized)
        return np.mean((matrix - reconstructed) ** 2, axis=1)

    def detect(self, serie, **kwargs) -> pd.DataFrame:
        if serie is None:
            raise ValueError("No data was provided for computation")
        self._store_refs(serie)
        if not self._fitted:
            self.fit(self.serie, **kwargs)

        n = len(self.serie)
        residuals = np.full(n, np.nan)
        tau_path = np.full(n, np.nan)
        changes = np.zeros(n, dtype=bool)
        drifts: list[int] = []
        positive = 0.0
        negative = 0.0
        initial_end = min(self.warmup, n)
        last_retrain_position = initial_end

        training = self.serie[:initial_end]
        training_windows = ts_data(training, self.input_size)
        training_normalized = self.preprocess.transform(training_windows)
        training_mse = self._mse(self.model, training_normalized)
        tau = float(np.quantile(training_mse, self.prob_tau))

        start_index = max(initial_end, self.input_size)
        for index in range(start_index, n):
            position = index + 1
            window = self.serie[index - self.input_size + 1 : position]
            window_frame = pd.DataFrame([window], columns=training_windows.columns)
            normalized = self.preprocess.transform(window_frame)
            mse = float(self._mse(self.model, normalized)[0])
            residuals[index] = mse
            tau_path[index] = tau

            if position <= last_retrain_position + 50:
                continue
            buffer_start = max(0, position - self.buffer_size - 1)
            buffer = residuals[buffer_start:index]
            buffer = buffer[np.isfinite(buffer)]
            if len(buffer) <= 20 or np.std(buffer, ddof=1) <= 0:
                continue

            z_score = (mse - np.mean(buffer)) / (np.std(buffer, ddof=1) + 1e-5)
            positive = max(0.0, positive + z_score - self.k_factor)
            negative = min(0.0, negative + z_score + self.k_factor)
            warning = positive > self.h_low or negative < -self.h_low
            drift = positive > self.h_high or negative < -self.h_high
            if warning:
                tau_path[index] = tau

            if not drift or position - last_retrain_position <= self.retrain_size:
                continue
            changes[index] = True
            drifts.append(index)
            retrain_start = max(0, position - self.retrain_size)
            new_windows = ts_data(self.serie[retrain_start:position], self.input_size)
            self.preprocess = TsNormGminmax().fit(new_windows)
            new_normalized = self.preprocess.transform(new_windows)
            self.model.fit(new_normalized, epochs=self.epochs_retrain, **kwargs)
            tau = float(np.quantile(self._mse(self.model, new_normalized), self.prob_tau))
            positive = 0.0
            negative = 0.0
            last_retrain_position = position

        self.tau_ = tau
        self.tau_path_ = tau_path
        self.drift_indices_ = drifts
        detection = self._restore_refs(change_points=changes, res=residuals, threshold=tau)
        detection.attrs["tau"] = tau
        detection.attrs["drift_indices"] = drifts
        return detection


class _TranAdNetwork(nn.Module):
    """Focus-score conditioned two-phase Transformer autoencoder (TranAD)."""

    def __init__(
        self,
        window_size: int,
        n_features: int,
        *,
        d_model: int,
        nhead: int,
        num_layers: int,
        dim_feedforward: int,
        dropout: float,
        activation_name: str,
    ) -> None:
        super().__init__()
        self.window_size = int(window_size)
        self.n_features = int(n_features)
        self.d_model = int(d_model)
        self.input_projection = nn.Linear(2 * self.n_features, self.d_model)
        self.positional_encoding = nn.Parameter(
            torch.randn(1, self.window_size, self.d_model) * 0.02
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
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
        decoder_layer1 = nn.TransformerDecoderLayer(
            d_model=self.d_model,
            nhead=int(nhead),
            dim_feedforward=int(dim_feedforward),
            dropout=float(dropout),
            activation=activation_name,
            batch_first=True,
        )
        decoder_layer2 = nn.TransformerDecoderLayer(
            d_model=self.d_model,
            nhead=int(nhead),
            dim_feedforward=int(dim_feedforward),
            dropout=float(dropout),
            activation=activation_name,
            batch_first=True,
        )
        self.decoder1 = nn.TransformerDecoder(decoder_layer1, num_layers=1)
        self.decoder2 = nn.TransformerDecoder(decoder_layer2, num_layers=1)
        self.tgt_projection = nn.Linear(self.n_features, self.d_model)
        self.out1 = nn.Sequential(nn.Linear(self.d_model, self.n_features), nn.Sigmoid())
        self.out2 = nn.Sequential(nn.Linear(self.d_model, self.n_features), nn.Sigmoid())

    def _encode(self, window: torch.Tensor, focus: torch.Tensor) -> torch.Tensor:
        combined = torch.cat([window, focus], dim=-1)
        tokens = self.input_projection(combined) + self.positional_encoding
        return self.encoder(tokens)

    def forward(
        self, window: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tgt = self.tgt_projection(window) + self.positional_encoding
        # Phase 1: zero focus score
        zeros = torch.zeros_like(window)
        memory1 = self._encode(window, zeros)
        o1 = self.out1(self.decoder1(tgt, memory1))
        # Focus score: squared reconstruction error from Phase 1
        focus = (o1 - window) ** 2
        # Phase 2: focus-conditioned reconstruction
        memory2 = self._encode(window, focus)
        o2 = self.out2(self.decoder2(tgt, memory2))
        return o1, o2, focus


class HanTranAd(Harbinger):
    """TranAD deep Transformer anomaly detector over sliding windows.

    Implements the focus-score conditioned two-phase Transformer reconstruction
    architecture of Tuli et al. (2022) on top of the Harbinger anomaly-detection
    contract. In Phase 1, the encoder-decoder reconstructs each normalized
    sliding window with zero focus score; the resulting squared reconstruction
    error acts as a focus score conditioning Phase 2 to amplify subtle
    anomalous deviations. The combined two-phase reconstruction error feeds the
    Harbinger deviation, filtering, and candidate-selection pipeline. Supports
    CPU by default, validation/early stopping, and incremental learning
    (``incremental=True`` by default).

    Parameters:
        input_size (int, default=10): Sliding window length.
        d_model (int, default=16): Transformer embedding dimension.
        nhead (int, default=2): Number of multi-head attention heads.
        num_layers (int, default=1): Number of Transformer encoder/decoder layers.
        dim_feedforward (int, default=32): Feedforward hidden dimension.
        dropout (float, default=0.0): Dropout probability in ``[0, 1)``.
        activation (str, default="gelu"): Transformer activation function.
        epochs (int, default=20): Maximum number of training epochs.
        learning_rate (float, default=0.001): Adam optimizer learning rate.
        lr (float | None, default=None): Optional alias for ``learning_rate``.
        batch_size (int, default=16): Mini-batch size for training.
        validation_strategy (str, default="static"): ``"static"`` or ``"dynamic"``.
        stopping_rule (str, default="none"): Early-stopping rule.
        random_state (int | None, default=None): Optional seed for reproducibility.
        device (str | None, default=None): Torch device (defaults to CPU).
        preprocess (object | None, default=None): Optional time-series normalizer.
        incremental (bool, default=True): Whether repeated ``fit`` calls continue
            from existing weights.

    References:
        Tuli, S., Casale, G., & Jennings, N. R. (2022). TranAD: Deep
        Transformer Networks for Anomaly Detection in Multivariate Time Series
        Data. Proceedings of the VLDB Endowment, 15(6), 1201–1214.
        Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez,
        A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention Is All You Need.
        Advances in Neural Information Processing Systems (NeurIPS 2017), 30.
        Salles, R., et al. (2020). Harbinger: Um framework para integração e
        análise de métodos de detecção de eventos em séries temporais. SBBD.

    Porting:
        Mirrors ``han_tranad.R`` in ``daltoolboxdp``. Fidelity: exact parity to
        ``1e-7`` between Python and R for anomaly scores, thresholds, and
        detected events.
    """

    def __init__(
        self,
        input_size: int = 10,
        *,
        d_model: int = 16,
        nhead: int = 2,
        num_layers: int = 1,
        dim_feedforward: int = 32,
        dropout: float = 0.0,
        activation: str = "gelu",
        epochs: int = 20,
        learning_rate: float = 0.001,
        lr: float | None = None,
        batch_size: int = 16,
        validation_strategy: str = "static",
        stopping_rule: str = "none",
        val_ratio: float = 0.33,
        patience: int = 3,
        min_delta: float = 0.0,
        sma_window: int = 30,
        ema_alpha: float = 0.2,
        test_window: int = 30,
        p_value: float = 0.05,
        reshuffle_freq: int = 1,
        random_state: int | None = None,
        device: str | None = None,
        preprocess=None,
        incremental: bool = True,
    ) -> None:
        super().__init__()
        validation_strategy, stopping_rule = validate_training_options(
            validation_strategy, stopping_rule
        )
        if int(input_size) <= 0:
            raise ValueError("input_size must be positive")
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
        if int(batch_size) <= 0:
            raise ValueError("batch_size must be positive")
        if not 0.0 < float(val_ratio) < 1.0:
            raise ValueError("val_ratio must be between 0 and 1")

        self.input_size = int(input_size)
        self.d_model = int(d_model)
        self.nhead = int(nhead)
        self.num_layers = int(num_layers)
        self.dim_feedforward = int(dim_feedforward)
        self.dropout = float(dropout)
        self.activation = act
        self.epochs = int(epochs)
        self.learning_rate = float(learning_rate if lr is None else lr)
        self.batch_size = int(batch_size)
        self.validation_strategy = validation_strategy
        self.stopping_rule = stopping_rule
        self.val_ratio = float(val_ratio)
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
        self.preprocess = preprocess if preprocess is not None else TsNormGminmax()
        self.incremental = bool(incremental)
        self.model: _TranAdNetwork | None = None
        self.train_loss_: list[float] = []
        self.val_loss_: list[float] = []
        self.epochs_done_ = 0

    @property
    def lr(self) -> float:
        return float(self.learning_rate)

    @lr.setter
    def lr(self, value: float) -> None:
        self.learning_rate = float(value)

    def _seed(self) -> None:
        if self.random_state is not None:
            np.random.seed(int(self.random_state))
            torch.manual_seed(int(self.random_state))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(self.random_state))

    def _build_model(self, n_features: int) -> _TranAdNetwork:
        self._seed()
        self.device_ = torch.device(self.device)
        return _TranAdNetwork(
            self.input_size,
            n_features,
            d_model=self.d_model,
            nhead=self.nhead,
            num_layers=self.num_layers,
            dim_feedforward=self.dim_feedforward,
            dropout=self.dropout,
            activation_name=self.activation,
        ).float().to(self.device_)

    def _run_epoch(
        self, loader: DataLoader, epoch_index: int, optimizer=None
    ) -> float:
        criterion = nn.MSELoss()
        losses = []
        weight = 1.0 / float(epoch_index)
        self.model.train(optimizer is not None)
        context = torch.enable_grad() if optimizer is not None else torch.no_grad()
        with context:
            for (batch,) in loader:
                batch = batch.to(self.device_)
                if optimizer is not None:
                    optimizer.zero_grad()
                o1, o2, _ = self.model(batch)
                loss = weight * criterion(o1, batch) + (1.0 - weight) * criterion(o2, batch)
                if optimizer is not None:
                    loss.backward()
                    optimizer.step()
                losses.append(float(loss.item()))
        return float(np.mean(losses)) if losses else 0.0

    def fit(self, serie, **kwargs) -> HanTranAd:
        windows = ts_data(_finite_series(serie), self.input_size)
        self.preprocess.fit(windows)
        normalized = self.preprocess.transform(windows)
        arr = normalized.to_numpy(dtype=np.float32, copy=True)
        tensors = torch.from_numpy(arr).unsqueeze(-1)  # (N, W, 1)

        use_incremental = (
            self.incremental
            if kwargs.get("incremental") is None
            else bool(kwargs["incremental"])
        )
        run_epochs = (
            self.epochs if kwargs.get("epochs") is None else int(kwargs["epochs"])
        )
        if self.model is None or not use_incremental:
            self.model = self._build_model(n_features=1)
        else:
            self.device_ = torch.device(self.device)
            self.model.to(self.device_)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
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

        def _make_loader(idx=None, *, shuffle: bool) -> DataLoader:
            sub = tensors if idx is None else tensors[idx]
            return DataLoader(
                TensorDataset(sub),
                batch_size=self.batch_size,
                shuffle=shuffle,
                drop_last=False,
            )

        def _split(length: int) -> tuple[np.ndarray, np.ndarray]:
            if length < 2:
                raise ValueError("validation requires at least two windows")
            indices = np.arange(length)
            if self.validation_strategy == "dynamic":
                np.random.shuffle(indices)
            val_size = min(length - 1, max(1, int(length * self.val_ratio)))
            if self.validation_strategy == "static":
                return indices[:-val_size], indices[-val_size:]
            return indices[val_size:], indices[:val_size]

        train_loader = val_loader = None
        if self.validation_strategy == "static" and self.stopping_rule != "none":
            tr_idx, va_idx = _split(len(tensors))
            train_loader = _make_loader(tr_idx, shuffle=True)
            val_loader = _make_loader(va_idx, shuffle=False)
        elif self.validation_strategy == "static":
            train_loader = _make_loader(shuffle=True)

        for epoch in range(run_epochs):
            self.epochs_done_ += 1
            if self.validation_strategy == "dynamic" and (
                epoch == 0 or self.epochs_done_ % self.reshuffle_freq == 0
            ):
                tr_idx, va_idx = _split(len(tensors))
                train_loader = _make_loader(tr_idx, shuffle=True)
                val_loader = _make_loader(va_idx, shuffle=False)
            self.train_loss_.append(
                self._run_epoch(train_loader, self.epochs_done_, optimizer)
            )
            if val_loader is not None:
                value = self._run_epoch(val_loader, self.epochs_done_)
                self.val_loss_.append(value)
                if stopper.step(self.model, value):
                    break
        if stopper.best_state is not None:
            self.model.load_state_dict(stopper.best_state)
        return self

    def detect(self, serie, **kwargs) -> pd.DataFrame:
        if serie is None:
            raise ValueError("No data was provided for computation")
        if self.model is None:
            raise RuntimeError("the detector must be fitted before detect")
        self._store_refs(serie)
        windows = ts_data(self.serie, self.input_size)
        normalized = self.preprocess.transform(windows)
        values = windows.iloc[:, -1].to_numpy(dtype=float)
        arr = normalized.to_numpy(dtype=np.float32, copy=True)
        tensors = torch.from_numpy(arr).unsqueeze(-1).to(self.device_)

        self.model.eval()
        with torch.no_grad():
            o1, o2, _ = self.model(tensors)
            err1 = torch.mean((o1 - tensors) ** 2, dim=(1, 2))
            err2 = torch.mean((o2 - tensors) ** 2, dim=(1, 2))
            scores = (0.5 * err1 + 0.5 * err2).cpu().numpy().astype(float)

        residuals = self.har_distance(scores)
        outliers = self.har_outliers(residuals)
        selection = self.har_outliers_check(outliers, residuals, values)

        padding = self.input_size - 1
        full_residuals = np.concatenate([np.zeros(padding), residuals])
        anomalies = np.concatenate(
            [np.zeros(padding, dtype=bool), selection.mask]
        )
        self.last_res_ = full_residuals
        self.last_threshold_ = selection.threshold
        detection = self._restore_refs(
            anomalies=anomalies,
            res=full_residuals,
            threshold=selection.threshold,
        )
        self.last_res_ = np.asarray(detection.attrs["res"], dtype=float)
        return detection

    @property
    def train_loss_hist(self) -> list[float]:
        return self.train_loss_

    @property
    def val_loss_hist(self) -> list[float]:
        return self.val_loss_

    @property
    def epochs_done(self) -> int:
        return self.epochs_done_
