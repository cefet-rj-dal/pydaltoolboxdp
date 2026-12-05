import numpy as np
import pytest
import torch
from pyharbinger import Harbinger

from pydaltoolboxdp import HanAutoencoder, HanTranAd, HcpWaypoint


@pytest.fixture
def anomaly_series():
    values = np.sin(np.linspace(0, 5 * np.pi, 96))
    values[70] += 4.0
    return values


def test_han_autoencoder_implements_harbinger_contract(anomaly_series):
    detector = HanAutoencoder(
        6,
        3,
        encoder_hidden_sizes=(8,),
        epochs=2,
        batch_size=8,
        random_state=101,
    ).fit(anomaly_series)
    detection = detector.detect(anomaly_series)

    assert isinstance(detector, Harbinger)
    assert detection.shape == (len(anomaly_series), 3)
    assert detection.columns.tolist() == ["idx", "event", "type"]
    assert detection.attrs["res"].shape == anomaly_series.shape
    assert np.all(detection.attrs["res"][:5] == 0)
    assert np.isfinite(detection.attrs["res"]).all()


def test_han_autoencoder_seed_is_reproducible(anomaly_series):
    options = {
        "encoder_hidden_sizes": (7,),
        "epochs": 2,
        "batch_size": 8,
        "random_state": 103,
    }
    first = HanAutoencoder(5, 2, **options).fit(anomaly_series).detect(anomaly_series)
    second = HanAutoencoder(5, 2, **options).fit(anomaly_series).detect(anomaly_series)

    np.testing.assert_allclose(first.attrs["res"], second.attrs["res"], atol=1e-7)
    np.testing.assert_array_equal(first["event"], second["event"])


def test_hcp_waypoint_exposes_adaptive_diagnostics():
    baseline = np.sin(np.linspace(0, 4 * np.pi, 70)) * 0.1
    changed = 1.5 + np.sin(np.linspace(0, 3 * np.pi, 60)) * 0.1
    serie = np.concatenate([baseline, changed])
    detector = HcpWaypoint(
        6,
        3,
        warmup=40,
        retrain_size=20,
        buffer_size=25,
        h_low=0.5,
        h_high=1.0,
        epochs_init=2,
        epochs_retrain=1,
        encoder_hidden_sizes=(8,),
        batch_size=8,
        random_state=107,
    ).fit(serie)
    detection = detector.detect(serie)

    assert isinstance(detector, Harbinger)
    assert detection.shape == (len(serie), 3)
    assert detector.tau_ is not None
    assert detector.tau_path_.shape == serie.shape
    assert detection.attrs["tau"] == detector.tau_
    assert detection.attrs["drift_indices"] == detector.drift_indices_
    assert all(0 <= index < len(serie) for index in detector.drift_indices_)


def test_event_detectors_restore_missing_positions(anomaly_series):
    serie = anomaly_series.copy()
    serie[11] = np.nan
    detector = HanAutoencoder(5, 2, epochs=1, batch_size=8, random_state=109)
    detection = detector.fit(serie).detect(serie)

    assert len(detection) == len(serie)
    assert not detection.loc[11, "event"]
    assert np.isnan(detection.attrs["res"][11])


@pytest.mark.parametrize("detector", [HanAutoencoder, HcpWaypoint])
def test_event_detectors_validate_sizes(detector):
    with pytest.raises(ValueError, match="positive"):
        detector(0, 2)


def test_han_tranad_implements_harbinger_contract_and_reproducibility(anomaly_series):
    options = {
        "input_size": 6,
        "d_model": 8,
        "nhead": 2,
        "num_layers": 1,
        "dim_feedforward": 16,
        "epochs": 4,
        "batch_size": 8,
        "learning_rate": 0.01,
        "random_state": 113,
    }
    first_det = HanTranAd(**options).fit(anomaly_series)
    second_det = HanTranAd(**options).fit(anomaly_series)
    first = first_det.detect(anomaly_series)
    second = second_det.detect(anomaly_series)

    assert isinstance(first_det, Harbinger)
    assert first.shape == (len(anomaly_series), 3)
    assert first.columns.tolist() == ["idx", "event", "type"]
    assert first.attrs["res"].shape == anomaly_series.shape
    assert np.all(first.attrs["res"][:5] == 0)
    assert np.isfinite(first.attrs["res"]).all()
    np.testing.assert_allclose(first.attrs["res"], second.attrs["res"], atol=1e-7)
    np.testing.assert_array_equal(first["event"], second["event"])
    np.testing.assert_allclose(first_det.train_loss_hist, second_det.train_loss_hist, atol=1e-7)


def test_han_tranad_focus_conditioning_spike_and_nan_restoration(anomaly_series):
    detector = HanTranAd(
        input_size=6,
        d_model=8,
        nhead=2,
        num_layers=1,
        dim_feedforward=16,
        epochs=10,
        batch_size=8,
        learning_rate=0.01,
        validation_strategy="static",
        stopping_rule="patience",
        patience=5,
        random_state=127,
    ).fit(anomaly_series)
    detection = detector.detect(anomaly_series)

    assert detector.val_loss_hist
    # Injected spike at index 70 should produce a higher anomaly score than median baseline
    res = detection.attrs["res"]
    assert res[70] > np.median(res[6:])

    # Focus-score invariant: focus == (o1 - x)^2 >= 0 and o1, o2 in [0, 1]
    detector.model.eval()
    sample = torch.rand(2, 6, 1)
    with torch.no_grad():
        o1, o2, focus = detector.model(sample)
    np.testing.assert_allclose(focus.numpy(), ((o1 - sample) ** 2).numpy(), atol=1e-7)
    assert (o1 >= 0.0).all() and (o1 <= 1.0).all()
    assert (o2 >= 0.0).all() and (o2 <= 1.0).all()

    # Missing value restoration
    with_nan = anomaly_series.copy()
    with_nan[12] = np.nan
    nan_det = detector.detect(with_nan)
    assert len(nan_det) == len(with_nan)
    assert not nan_det.loc[12, "event"]
    assert np.isnan(nan_det.attrs["res"][12])


def test_han_tranad_validates_hyperparameters(anomaly_series):
    with pytest.raises(ValueError, match="input_size"):
        HanTranAd(input_size=0)
    with pytest.raises(ValueError, match="d_model"):
        HanTranAd(d_model=0)
    with pytest.raises(ValueError, match="nhead"):
        HanTranAd(nhead=0)
    with pytest.raises(ValueError, match="divisible"):
        HanTranAd(d_model=10, nhead=3)
    with pytest.raises(ValueError, match="num_layers"):
        HanTranAd(num_layers=0)
    with pytest.raises(ValueError, match="dim_feedforward"):
        HanTranAd(dim_feedforward=0)
    with pytest.raises(ValueError, match="dropout"):
        HanTranAd(dropout=1.0)
    with pytest.raises(ValueError, match="activation"):
        HanTranAd(activation="tanh")
    with pytest.raises(RuntimeError, match="fitted"):
        HanTranAd(input_size=6).detect(anomaly_series)
