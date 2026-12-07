"""Unit tests for incremental learning across PyTorch and scikit-learn models."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pytspredit import TsNormGminmax

from pydaltoolboxdp import (
    AutoencAdvE,
    AutoencAdvEd,
    AutoencConvE,
    AutoencConvEd,
    AutoencDenoiseE,
    AutoencDenoiseEd,
    AutoencE,
    AutoencEd,
    AutoencLstmE,
    AutoencLstmEd,
    AutoencStackedE,
    AutoencStackedEd,
    AutoencVariationalE,
    AutoencVariationalEd,
    HanTranAd,
    HcpWaypoint,
    SkclaGb,
    TorchClaMlp,
    TorchRegMlp,
    TorchTabFtTransformer,
    TorchTabResnet,
    TorchTsMlp,
    TsConv1D,
    TsGru,
    TsLstm,
    TsNbeats,
    TsPatchTst,
    TsTcn,
)


def _autoencoder_data(n: int = 24, d: int = 6, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform(0.1, 0.9, size=(n, d)).astype(np.float32)


def _classification_frame(n: int = 60, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    x3 = rng.normal(size=n)
    labels = np.where(x1 + 0.5 * x2 > 0.3, "A", np.where(x1 - x2 < -0.3, "B", "C"))
    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "target": labels})


def _regression_frame(n: int = 48, seed: int = 13) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = 2.0 * x1 - 1.5 * x2 + 0.1 * rng.normal(size=n)
    return pd.DataFrame({"x1": x1, "x2": x2, "y": y})


def _ts_data(n: int = 40, lags: int = 4):
    t = np.linspace(0, 4 * np.pi, n + lags)
    series = np.sin(t)
    rows = [series[i : i + lags] for i in range(n)]
    x = pd.DataFrame(rows, columns=[f"t{lags - j}" for j in range(lags)])
    y = series[lags:]
    return x, y


@pytest.mark.parametrize(
    "cls,extra",
    [
        (AutoencE, {"encoder_hidden_sizes": [8]}),
        (AutoencEd, {"encoder_hidden_sizes": [8]}),
        (AutoencDenoiseE, {"encoder_hidden_sizes": [8], "noise_factor": 0.1}),
        (AutoencDenoiseEd, {"encoder_hidden_sizes": [8], "noise_factor": 0.1}),
        (AutoencConvE, {"hidden_channels": 4, "bottleneck_channels": 4}),
        (AutoencConvEd, {"hidden_channels": 4, "bottleneck_channels": 4}),
        (AutoencLstmE, {"lstm_hidden_size": 4, "sequence_length": 2}),
        (AutoencLstmEd, {"lstm_hidden_size": 4, "sequence_length": 2}),
        (AutoencStackedE, {"k": 2, "encoding_sizes": [4, 2], "encoder_hidden_sizes": [6]}),
        (AutoencStackedEd, {"k": 2, "encoding_sizes": [4, 2], "encoder_hidden_sizes": [6]}),
        (AutoencVariationalE, {"encoder_hidden_sizes": [8], "reconstruction_loss": "mse"}),
        (AutoencVariationalEd, {"encoder_hidden_sizes": [8], "reconstruction_loss": "mse"}),
        (
            AutoencAdvE,
            {
                "encoder_hidden_sizes": [8],
                "decoder_hidden_sizes": [8],
                "discriminator_hidden_sizes": [8],
                "dropout": 0.0,
            },
        ),
        (
            AutoencAdvEd,
            {
                "encoder_hidden_sizes": [8],
                "decoder_hidden_sizes": [8],
                "discriminator_hidden_sizes": [8],
                "dropout": 0.0,
            },
        ),
    ],
)
def test_autoencoder_incremental_and_reset(cls, extra):
    data = _autoencoder_data()

    # Default is incremental=True: network object is preserved across fit() calls
    inc = cls(6, 2, epochs=2, batch_size=8, random_state=42, **extra)
    assert inc.incremental is True
    inc.fit(data)
    first_ref = _underlying_module(inc)
    # 0 extra epochs must keep exact same module and weights
    before_weights = _snapshot_weights(inc)
    inc.fit(data, epochs=0)
    assert _underlying_module(inc) is first_ref
    after_zero_weights = _snapshot_weights(inc)
    for b, a in zip(before_weights, after_zero_weights):
        np.testing.assert_allclose(b, a, atol=0.0)

    # Continuing training updates weights in-place without rebuilding module
    inc.fit(data, epochs=2)
    assert _underlying_module(inc) is first_ref

    # Per-call override incremental=False rebuilds the module from scratch
    inc.fit(data, epochs=2, incremental=False)
    assert _underlying_module(inc) is not first_ref

    # Explicit incremental=False rebuilds on every fit() and matches a fresh model with same seed
    reset_model = cls(6, 2, epochs=2, batch_size=8, random_state=42, incremental=False, **extra)
    reset_model.fit(data)
    first_reset_ref = _underlying_module(reset_model)
    w1 = _snapshot_weights(reset_model)
    reset_model.fit(data)
    assert _underlying_module(reset_model) is not first_reset_ref
    w2 = _snapshot_weights(reset_model)
    for a, b in zip(w1, w2):
        np.testing.assert_allclose(a, b, atol=1e-7)


def _underlying_module(estimator):
    if hasattr(estimator, "stack"):
        return estimator.stack[0]
    if hasattr(estimator, "Q"):
        return estimator.Q
    if hasattr(estimator, "network") and estimator.network is not None:
        return estimator.network
    return estimator.model


def _snapshot_weights(estimator) -> list[np.ndarray]:
    if hasattr(estimator, "stack"):
        modules = estimator.stack
    elif hasattr(estimator, "Q"):
        modules = [estimator.Q, estimator.P, estimator.D_gauss]
    elif hasattr(estimator, "network") and estimator.network is not None:
        modules = [estimator.network]
    else:
        modules = [estimator.model]
    return [
        param.detach().cpu().numpy().copy()
        for mod in modules
        for param in mod.parameters()
    ]


def test_torch_cla_mlp_incremental_and_reset():
    frame = _classification_frame()
    model = TorchClaMlp(
        attribute="target",
        slevels=["A", "B", "C"],
        input_size=3,
        hidden_sizes=[8],
        dropout=0.0,
        epochs=3,
        batch_size=10,
        random_state=17,
    )
    assert model.incremental is True
    model.fit(frame)
    first_net = model.model
    before = _snapshot_weights(model)
    model.fit(frame, epochs=0)
    assert model.model is first_net
    for a, b in zip(before, _snapshot_weights(model)):
        np.testing.assert_allclose(a, b, atol=0.0)

    model.fit(frame, epochs=3)
    assert model.model is first_net

    model.fit(frame, epochs=3, incremental=False)
    assert model.model is not first_net

    fresh = TorchClaMlp(
        attribute="target",
        slevels=["A", "B", "C"],
        input_size=3,
        hidden_sizes=[8],
        dropout=0.0,
        epochs=3,
        batch_size=10,
        random_state=17,
        incremental=False,
    )
    fresh.fit(frame)
    pred1 = fresh.predict(frame).to_numpy()
    fresh.fit(frame)
    pred2 = fresh.predict(frame).to_numpy()
    np.testing.assert_allclose(pred1, pred2, atol=1e-7)


def test_torch_reg_mlp_incremental_and_reset():
    frame = _regression_frame()
    model = TorchRegMlp(
        attribute="y",
        hidden_sizes=[8],
        dropout=0.0,
        epochs=3,
        batch_size=8,
        random_state=19,
    )
    assert model.incremental is True
    model.fit(frame)
    first_net = model.model
    before = _snapshot_weights(model)
    model.fit(frame, epochs=0)
    assert model.model is first_net
    for a, b in zip(before, _snapshot_weights(model)):
        np.testing.assert_allclose(a, b, atol=0.0)

    model.fit(frame, epochs=3)
    assert model.model is first_net

    model.fit(frame, epochs=3, incremental=False)
    assert model.model is not first_net

    reset_model = TorchRegMlp(
        attribute="y",
        hidden_sizes=[8],
        dropout=0.0,
        epochs=3,
        batch_size=8,
        random_state=19,
        incremental=False,
    )
    reset_model.fit(frame)
    p1 = reset_model.predict(frame)
    reset_model.fit(frame)
    p2 = reset_model.predict(frame)
    np.testing.assert_allclose(p1, p2, atol=1e-7)


def test_torch_tab_resnet_incremental_and_reset():
    cla_frame = _classification_frame()
    cla = TorchTabResnet(
        attribute="target",
        slevels=["A", "B", "C"],
        d_block=8,
        num_blocks=2,
        dropout=0.0,
        epochs=2,
        batch_size=10,
        random_state=27,
    )
    assert cla.incremental is True
    cla.fit(cla_frame)
    first_net = cla.model
    before = _snapshot_weights(cla)
    cla.fit(cla_frame, epochs=0)
    assert cla.model is first_net
    for a, b in zip(before, _snapshot_weights(cla)):
        np.testing.assert_allclose(a, b, atol=0.0)
    cla.fit(cla_frame, epochs=2)
    assert cla.model is first_net
    cla.fit(cla_frame, epochs=2, incremental=False)
    assert cla.model is not first_net

    reg_frame = _regression_frame()
    reg = TorchTabResnet(
        attribute="y",
        d_block=8,
        num_blocks=2,
        dropout=0.0,
        epochs=2,
        batch_size=8,
        random_state=29,
    )
    assert reg.incremental is True
    reg.fit(reg_frame)
    first_reg = reg.model
    reg.fit(reg_frame, epochs=2)
    assert reg.model is first_reg
    reg.fit(reg_frame, epochs=2, incremental=False)
    assert reg.model is not first_reg


def test_torch_tab_fttransformer_incremental_and_reset():
    cla_frame = _classification_frame()
    cla_frame["bucket"] = np.where(cla_frame["x1"] > 0, "high", "low")
    cla = TorchTabFtTransformer(
        attribute="target",
        slevels=["A", "B", "C"],
        d_token=8,
        nhead=2,
        num_layers=1,
        dim_feedforward=16,
        dropout=0.0,
        epochs=2,
        batch_size=10,
        random_state=31,
    )
    assert cla.incremental is True
    cla.fit(cla_frame)
    first_net = cla.model
    before = _snapshot_weights(cla)
    cla.fit(cla_frame, epochs=0)
    assert cla.model is first_net
    for a, b in zip(before, _snapshot_weights(cla)):
        np.testing.assert_allclose(a, b, atol=0.0)
    cla.fit(cla_frame, epochs=2)
    assert cla.model is first_net
    cla.fit(cla_frame, epochs=2, incremental=False)
    assert cla.model is not first_net

    reg_frame = _regression_frame()
    reg_frame["bucket"] = np.where(reg_frame["x1"] > 0, "high", "low")
    reg = TorchTabFtTransformer(
        attribute="y",
        d_token=8,
        nhead=2,
        num_layers=1,
        dim_feedforward=16,
        dropout=0.0,
        epochs=2,
        batch_size=8,
        random_state=37,
    )
    assert reg.incremental is True
    reg.fit(reg_frame)
    first_reg = reg.model
    reg.fit(reg_frame, epochs=2)
    assert reg.model is first_reg
    reg.fit(reg_frame, epochs=2, incremental=False)
    assert reg.model is not first_reg


def test_skcla_gb_incremental_and_reset():
    frame = _classification_frame(n=90)
    part1 = frame.iloc[:45].reset_index(drop=True)
    part2 = frame.iloc[45:].reset_index(drop=True)

    inc = SkclaGb(
        attribute="target",
        slevels=["A", "B", "C"],
        n_estimators=10,
        random_state=21,
    )
    assert inc.incremental is True
    inc.fit(part1)
    first_est = inc.model
    assert len(inc.model.estimators_) == 10

    # Second fit appends +10 boosting stages onto the same GradientBoostingClassifier
    inc.fit(part2)
    assert inc.model is first_est
    assert len(inc.model.estimators_) == 20

    # Per-call override incremental=False resets to 10 stages
    inc.fit(part2, incremental=False)
    assert inc.model is not first_est
    assert len(inc.model.estimators_) == 10

    # Explicit incremental=False always trains from scratch
    reset_clf = SkclaGb(
        attribute="target",
        slevels=["A", "B", "C"],
        n_estimators=10,
        random_state=21,
        incremental=False,
    )
    reset_clf.fit(part1)
    p1 = reset_clf.predict(part2).to_numpy()
    reset_clf.fit(part1)
    p2 = reset_clf.predict(part2).to_numpy()
    assert len(reset_clf.model.estimators_) == 10
    np.testing.assert_allclose(p1, p2, atol=1e-12)


@pytest.mark.parametrize(
    "cls,extra",
    [
        (TorchTsMlp, {"hidden_sizes": [8], "dropout": 0.0}),
        (TsConv1D, {"conv_channels": 4, "dense_hidden_sizes": 4}),
        (TsGru, {"hidden_size": 4}),
        (TsLstm, {"hidden_size": 4}),
        (TsNbeats, {"stack_types": ("trend", "seasonality"), "num_blocks": 2, "num_layers": 2, "hidden_size": 8}),
        (TsPatchTst, {"patch_len": 2, "stride": 1, "d_model": 8, "nhead": 2, "num_layers": 1, "dim_feedforward": 16}),
        (TsTcn, {"num_channels": [4, 4], "kernel_size": 2}),
    ],
)
def test_timeseries_incremental_and_reset(cls, extra):
    x, y = _ts_data()
    model = cls(
        preprocess=TsNormGminmax(),
        input_size=4,
        epochs=2,
        batch_size=8,
        random_state=23,
        **extra,
    )
    assert model.incremental is True
    model.fit(x, y)
    first_net = model.network
    before = _snapshot_weights(model)
    model.fit(x, y, epochs=0)
    assert model.network is first_net
    for a, b in zip(before, _snapshot_weights(model)):
        np.testing.assert_allclose(a, b, atol=0.0)

    model.fit(x, y, epochs=2)
    assert model.network is first_net

    model.fit(x, y, epochs=2, incremental=False)
    assert model.network is not first_net

    reset_model = cls(
        preprocess=TsNormGminmax(),
        input_size=4,
        epochs=2,
        batch_size=8,
        random_state=23,
        incremental=False,
        **extra,
    )
    reset_model.fit(x, y)
    p1 = reset_model.predict(x)
    reset_model.fit(x, y)
    p2 = reset_model.predict(x)
    np.testing.assert_allclose(p1, p2, atol=1e-7)


def test_hcp_waypoint_preserves_encoder_incrementally():
    rng = np.random.default_rng(5)
    regime1 = rng.normal(0.0, 0.1, size=120)
    regime2 = rng.normal(3.0, 0.1, size=120)
    series = np.concatenate([regime1, regime2])

    detector = HcpWaypoint(
        input_size=4,
        encoding_size=2,
        warmup=60,
        retrain_size=40,
        buffer_size=30,
        epochs_init=3,
        epochs_retrain=2,
        encoder_hidden_sizes=[8],
        batch_size=8,
        random_state=31,
    )
    detector.fit(series)
    initial_net = detector.model.model
    assert detector.model.incremental is True
    detector.detect(series)
    assert detector.model.model is initial_net


def test_han_tranad_incremental_and_reset():
    rng = np.random.default_rng(19)
    series = np.sin(np.linspace(0, 4 * np.pi, 60)) + 0.05 * rng.normal(size=60)
    det = HanTranAd(
        input_size=6, d_model=8, nhead=2, num_layers=1, dim_feedforward=16,
        epochs=2, batch_size=8, random_state=41,
    )
    assert det.incremental is True
    det.fit(series)
    first_net = det.model
    before = _snapshot_weights(det)
    det.fit(series, epochs=0)
    assert det.model is first_net
    for a, b in zip(before, _snapshot_weights(det)):
        np.testing.assert_allclose(a, b, atol=0.0)
    det.fit(series, epochs=2)
    assert det.model is first_net
    det.fit(series, epochs=2, incremental=False)
    assert det.model is not first_net


def test_mutating_epochs_and_aliases_between_incremental_fits():
    # MLP: 6 epochs then mutate .epochs = 2 (mirrors heimdall train_incremental)
    frame = _classification_frame()
    mlp = TorchClaMlp(
        attribute="target",
        slevels=["A", "B", "C"],
        input_size=3,
        hidden_sizes=[8],
        dropout=0.0,
        epochs=6,
        batch_size=10,
        random_state=17,
    )
    mlp.fit(frame)
    first_net = mlp.model
    assert mlp.epochs_done == 6
    assert len(mlp.train_loss_hist) == 6

    mlp.epochs = 2
    mlp.lr = 0.0005
    assert mlp.learning_rate == pytest.approx(0.0005)
    mlp.fit(frame)
    assert mlp.model is first_net
    assert mlp.epochs_done == 2
    assert len(mlp.train_loss_hist) == 2

    # Autoencoder: 6 epochs then mutate .num_epochs = 2 and .epochs = 3
    data = _autoencoder_data()
    ae = AutoencEd(6, 2, encoder_hidden_sizes=[8], epochs=6, batch_size=8, random_state=42)
    ae.fit(data)
    first_ae = ae.model
    assert ae.epochs_done_ == 6
    assert len(ae.train_loss_) == 6

    ae.num_epochs = 2
    assert ae.epochs == 2
    ae.fit(data)
    assert ae.model is first_ae
    assert ae.epochs_done_ == 2
    assert len(ae.train_loss_) == 2

    ae.epochs = 3
    assert ae.num_epochs == 3
    ae.fit(data)
    assert ae.model is first_ae
    assert ae.epochs_done_ == 3
    assert len(ae.train_loss_) == 3
