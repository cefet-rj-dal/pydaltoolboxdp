import numpy as np
import pandas as pd
import pytest
import torch
from pytspredit import TsRegSW

from pydaltoolboxdp import TorchTsMlp, TsConv1D, TsGru, TsLstm, TsNbeats, TsPatchTst, TsTcn


@pytest.fixture
def lagged_data():
    values = np.linspace(-1.0, 2.3, 15, dtype=np.float32)
    x = pd.DataFrame(
        [values[index : index + 4] for index in range(8)],
        columns=["t4", "t3", "t2", "t1"],
    )
    y = np.asarray([values[index + 4] for index in range(8)], dtype=np.float32)
    return x, y


@pytest.mark.parametrize(
    "factory",
    [
        lambda: TorchTsMlp(
            input_size=4, hidden_sizes=[4], dropout=0.0,
            epochs=2, batch_size=2, random_state=101,
        ),
        lambda: TsConv1D(
            input_size=4, conv_channels=[3], kernel_sizes=[2], strides=[1],
            dense_hidden_sizes=[4], epochs=2, batch_size=2, random_state=103,
        ),
        lambda: TsLstm(
            input_size=4, hidden_size=3, sequence_length=4,
            epochs=2, batch_size=2, random_state=107,
        ),
        lambda: TsGru(
            input_size=4, hidden_size=3, sequence_length=4,
            epochs=2, batch_size=2, random_state=131,
        ),
        lambda: TsTcn(
            input_size=4, num_channels=[4, 4], kernel_size=2,
            epochs=2, batch_size=2, random_state=139,
        ),
        lambda: TsNbeats(
            input_size=4, stack_types=("generic", "generic"), num_blocks=2,
            num_layers=2, hidden_size=8, epochs=2, batch_size=2, random_state=163,
        ),
        lambda: TsPatchTst(
            input_size=4, patch_len=2, stride=1, d_model=8, nhead=2,
            num_layers=1, dim_feedforward=16, epochs=2, batch_size=2, random_state=179,
        ),
    ],
)
def test_forecasters_implement_tsregsw_one_and_multi_step(factory, lagged_data):
    x, y = lagged_data
    model = factory().fit(x, y)

    assert isinstance(model, TsRegSW)
    assert model.predict(x).shape == (len(x),)
    assert model.predict(x.iloc[[0]], steps_ahead=3).shape == (3,)
    assert np.isfinite(model.predict(x.iloc[[0]], steps_ahead=3)).all()
    assert model.epochs_done == 2


@pytest.mark.parametrize(
    "factory",
    [
        lambda: TorchTsMlp(
            input_size=4, hidden_sizes=[4], dropout=0.0,
            epochs=2, batch_size=2, random_state=109,
        ),
        lambda: TsConv1D(
            input_size=4, conv_channels=[3], kernel_sizes=[2], strides=[1],
            dense_hidden_sizes=[4], epochs=2, batch_size=2, random_state=113,
        ),
        lambda: TsLstm(
            input_size=4, hidden_size=3, sequence_length=4,
            epochs=2, batch_size=2, random_state=127,
        ),
        lambda: TsGru(
            input_size=4, hidden_size=3, sequence_length=4,
            epochs=2, batch_size=2, random_state=137,
        ),
        lambda: TsTcn(
            input_size=4, num_channels=[4, 4], kernel_size=2,
            epochs=2, batch_size=2, random_state=149,
        ),
        lambda: TsNbeats(
            input_size=4, stack_types=("trend", "seasonality"), num_blocks=2,
            num_layers=2, hidden_size=8, epochs=2, batch_size=2, random_state=167,
        ),
        lambda: TsPatchTst(
            input_size=4, patch_len=2, stride=2, d_model=8, nhead=2,
            num_layers=1, dim_feedforward=16, epochs=2, batch_size=2, random_state=181,
        ),
    ],
)
def test_forecasters_are_reproducible(factory, lagged_data):
    x, y = lagged_data
    first = factory().fit(x, y)
    second = factory().fit(x, y)
    np.testing.assert_allclose(first.train_loss_, second.train_loss_, atol=1e-7)
    np.testing.assert_allclose(first.predict(x), second.predict(x), atol=1e-7)


def test_conv1d_validates_reshape(lagged_data):
    x, y = lagged_data
    with pytest.raises(ValueError, match="in_channels"):
        TsConv1D(input_size=4, in_channels=3, epochs=1).fit(x, y)


def test_lstm_validates_sequence_length(lagged_data):
    x, y = lagged_data
    with pytest.raises(ValueError, match="divisible"):
        TsLstm(input_size=4, sequence_length=3, epochs=1).fit(x, y)


def test_gru_validates_hyperparameters(lagged_data):
    x, y = lagged_data
    with pytest.raises(ValueError, match="divisible"):
        TsGru(input_size=4, sequence_length=3, epochs=1).fit(x, y)
    with pytest.raises(ValueError, match="hidden_size"):
        TsGru(input_size=4, hidden_size=0)
    with pytest.raises(ValueError, match="num_layers"):
        TsGru(input_size=4, num_layers=0)
    with pytest.raises(ValueError, match="dropout"):
        TsGru(input_size=4, dropout=1.0)


def test_gru_supports_multilayer_bidirectional_head_and_early_stopping(lagged_data):
    x, y = lagged_data
    model = TsGru(
        input_size=4,
        hidden_size=4,
        sequence_length=2,
        num_layers=2,
        dropout=0.1,
        bidirectional=True,
        mlp_hidden_sizes=[6],
        activation="tanh",
        epochs=6,
        batch_size=2,
        learning_rate=0.01,
        validation_strategy="static",
        stopping_rule="patience",
        patience=2,
        random_state=149,
    ).fit(x, y)

    assert len(model.train_loss_hist) == model.epochs_done
    assert len(model.val_loss_hist) == model.epochs_done
    assert np.isfinite(model.predict(x)).all()
    assert model.predict(x.iloc[[0]], steps_ahead=3).shape == (3,)


def test_gru_is_lighter_than_lstm_and_learns_smooth_series():
    t = np.linspace(0.0, 2.0 * np.pi, 44, dtype=np.float32)
    series = np.sin(t)
    x = pd.DataFrame(
        [series[i : i + 4] for i in range(40)],
        columns=["t4", "t3", "t2", "t1"],
    )
    y = series[4:]

    gru = TsGru(
        input_size=4, hidden_size=8, sequence_length=4,
        epochs=30, batch_size=8, learning_rate=0.02, random_state=151,
    ).fit(x, y)
    lstm = TsLstm(
        input_size=4, hidden_size=8, sequence_length=4,
        epochs=1, batch_size=8, learning_rate=0.02, random_state=151,
    ).fit(x, y)

    gru_params = sum(p.numel() for p in gru.network.parameters())
    lstm_params = sum(p.numel() for p in lstm.network.parameters())
    assert gru_params < lstm_params
    assert gru.train_loss_[-1] < gru.train_loss_[0]


def test_tcn_validates_hyperparameters_and_reshape(lagged_data):
    x, y = lagged_data
    with pytest.raises(ValueError, match="in_channels"):
        TsTcn(input_size=4, in_channels=0)
    with pytest.raises(ValueError, match="kernel_size"):
        TsTcn(input_size=4, kernel_size=0)
    with pytest.raises(ValueError, match="dropout"):
        TsTcn(input_size=4, dropout=1.0)
    with pytest.raises(ValueError, match="positive"):
        TsTcn(input_size=4, num_channels=[4, 0])
    with pytest.raises(ValueError, match="in_channels"):
        TsTcn(input_size=4, in_channels=3, epochs=1).fit(x, y)


def test_tcn_is_strictly_causal_and_learns_smooth_series():
    t = np.linspace(0.0, 2.0 * np.pi, 36, dtype=np.float32)
    series = np.sin(t)
    x = pd.DataFrame(
        [series[i : i + 6] for i in range(30)],
        columns=["t6", "t5", "t4", "t3", "t2", "t1"],
    )
    y = series[6:]

    model = TsTcn(
        input_size=6,
        num_channels=[6, 6],
        kernel_size=2,
        dropout=0.0,
        dense_hidden_sizes=[4],
        epochs=15,
        batch_size=8,
        learning_rate=0.02,
        validation_strategy="static",
        stopping_rule="patience",
        patience=5,
        random_state=157,
    ).fit(x, y)

    assert len(model.train_loss_hist) == model.epochs_done
    assert len(model.val_loss_hist) == model.epochs_done
    assert model.train_loss_[-1] < model.train_loss_[0]

    # Causality invariant: perturbing future steps must not alter earlier TCN outputs
    model.network.eval()
    seq = torch.randn(1, 1, 6)
    perturbed = seq.clone()
    perturbed[:, :, 3:] += 10.0
    with torch.no_grad():
        out_base = model.network.tcn(seq)
        out_pert = model.network.tcn(perturbed)
    np.testing.assert_allclose(
        out_base[:, :, :3].numpy(), out_pert[:, :, :3].numpy(), atol=1e-7
    )


def test_nbeats_validates_hyperparameters():
    with pytest.raises(ValueError, match="stack_types"):
        TsNbeats(input_size=4, stack_types=[])
    with pytest.raises(ValueError, match="stack_types"):
        TsNbeats(input_size=4, stack_types=["unknown"])
    with pytest.raises(ValueError, match="num_blocks"):
        TsNbeats(input_size=4, num_blocks=0)
    with pytest.raises(ValueError, match="num_layers"):
        TsNbeats(input_size=4, num_layers=0)
    with pytest.raises(ValueError, match="hidden_size"):
        TsNbeats(input_size=4, hidden_size=0)
    with pytest.raises(ValueError, match="trend_degree"):
        TsNbeats(input_size=4, trend_degree=-1)
    with pytest.raises(ValueError, match="harmonics"):
        TsNbeats(input_size=4, harmonics=0)
    with pytest.raises(ValueError, match="dropout"):
        TsNbeats(input_size=4, dropout=1.0)


def test_nbeats_interpretable_decomposition_and_weight_sharing():
    t = np.linspace(0.0, 2.0 * np.pi, 36, dtype=np.float32)
    series = 0.2 * t + np.sin(t)
    x = pd.DataFrame(
        [series[i : i + 6] for i in range(30)],
        columns=["t6", "t5", "t4", "t3", "t2", "t1"],
    )
    y = series[6:]

    interp = TsNbeats(
        input_size=6,
        stack_types=("trend", "seasonality"),
        num_blocks=2,
        num_layers=2,
        hidden_size=12,
        trend_degree=2,
        harmonics=2,
        share_weights=True,
        epochs=15,
        batch_size=8,
        learning_rate=0.02,
        validation_strategy="static",
        stopping_rule="patience",
        patience=5,
        random_state=173,
    ).fit(x, y)

    unshared = TsNbeats(
        input_size=6,
        stack_types=("trend", "seasonality"),
        num_blocks=2,
        num_layers=2,
        hidden_size=12,
        trend_degree=2,
        harmonics=2,
        share_weights=False,
        epochs=1,
        batch_size=8,
        random_state=173,
    ).fit(x, y)

    assert interp.train_loss_[-1] < interp.train_loss_[0]
    assert interp.network.stacks[0][0] is interp.network.stacks[0][1]
    shared_params = sum(p.numel() for p in interp.network.parameters())
    unshared_params = sum(p.numel() for p in unshared.network.parameters())
    assert shared_params < unshared_params

    # Doubly-residual additive decomposition invariant
    interp.network.eval()
    tensor_x = torch.from_numpy(x.to_numpy(dtype=np.float32, copy=True))
    with torch.no_grad():
        total, components = interp.network.forward_components(tensor_x)
    assert len(components) == 2
    np.testing.assert_allclose(
        total.numpy(), (components[0] + components[1]).numpy(), atol=1e-7
    )


def test_patchtst_validates_hyperparameters_and_patch_length(lagged_data):
    x, y = lagged_data
    with pytest.raises(ValueError, match="in_channels"):
        TsPatchTst(input_size=4, in_channels=0)
    with pytest.raises(ValueError, match="patch_len"):
        TsPatchTst(input_size=4, patch_len=0)
    with pytest.raises(ValueError, match="stride"):
        TsPatchTst(input_size=4, stride=0)
    with pytest.raises(ValueError, match="divisible"):
        TsPatchTst(input_size=4, d_model=10, nhead=3)
    with pytest.raises(ValueError, match="num_layers"):
        TsPatchTst(input_size=4, num_layers=0)
    with pytest.raises(ValueError, match="dim_feedforward"):
        TsPatchTst(input_size=4, dim_feedforward=0)
    with pytest.raises(ValueError, match="dropout"):
        TsPatchTst(input_size=4, dropout=1.0)
    with pytest.raises(ValueError, match="activation"):
        TsPatchTst(input_size=4, activation="tanh")
    with pytest.raises(ValueError, match="patch_len"):
        TsPatchTst(input_size=4, patch_len=6, epochs=1).fit(x, y)


def test_patchtst_channel_independence_patching_and_learning():
    t = np.linspace(0.0, 2.0 * np.pi, 36, dtype=np.float32)
    series = np.sin(t)
    x = pd.DataFrame(
        [series[i : i + 6] for i in range(30)],
        columns=["t6", "t5", "t4", "t3", "t2", "t1"],
    )
    y = series[6:]

    single_ch = TsPatchTst(
        input_size=6,
        in_channels=1,
        patch_len=3,
        stride=2,
        d_model=8,
        nhead=2,
        num_layers=1,
        dim_feedforward=16,
        epochs=15,
        batch_size=8,
        learning_rate=0.02,
        validation_strategy="static",
        stopping_rule="patience",
        patience=5,
        random_state=191,
    ).fit(x, y)

    # For L=6, patch_len=3, stride=2: remainder=(6-3)%2=1 -> pad=1 -> padded=7 -> 3 patches
    assert single_ch.network.num_patches == 3
    assert single_ch.train_loss_[-1] < single_ch.train_loss_[0]

    # Channel independence: Transformer encoder shares exact parameter count across channels
    x_multi = pd.concat([x, x], axis=1)
    x_multi.columns = [f"c{i}" for i in range(12)]
    multi_ch = TsPatchTst(
        input_size=12,
        in_channels=2,
        patch_len=3,
        stride=2,
        d_model=8,
        nhead=2,
        num_layers=1,
        dim_feedforward=16,
        epochs=1,
        batch_size=8,
        random_state=191,
    ).fit(x_multi, y)

    enc_single = sum(p.numel() for p in single_ch.network.encoder.parameters())
    enc_multi = sum(p.numel() for p in multi_ch.network.encoder.parameters())
    assert enc_single == enc_multi
    assert multi_ch.network.head.in_features == 2 * single_ch.network.head.in_features
