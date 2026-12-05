import numpy as np
import pandas as pd
import pytest
import torch
from pydaltoolbox import Classification, Regression

from pydaltoolboxdp import SkclaGb, TorchClaMlp, TorchRegMlp, TorchTabFtTransformer, TorchTabResnet


@pytest.fixture
def classification_data():
    rng = np.random.default_rng(17)
    features = rng.normal(size=(30, 3)).astype(np.float32)
    labels = np.where(features[:, 0] + 0.5 * features[:, 1] > 0, "yes", "no")
    return pd.DataFrame({"x1": features[:, 0], "x2": features[:, 1],
                         "x3": features[:, 2], "class": labels})


@pytest.fixture
def regression_data():
    rng = np.random.default_rng(23)
    features = rng.normal(size=(30, 3)).astype(np.float32)
    target = 1.5 * features[:, 0] - 0.75 * features[:, 1] + 0.25
    return pd.DataFrame({"x1": features[:, 0], "x2": features[:, 1],
                         "x3": features[:, 2], "target": target})


def test_skcla_gb_implements_contract_and_orders_probabilities(classification_data):
    model = SkclaGb(
        "class", ["yes", "no"], n_estimators=8, max_depth=2, random_state=5
    ).fit(classification_data)
    prediction = model.predict(classification_data)

    assert isinstance(model, Classification)
    assert list(prediction.columns) == ["yes", "no"]
    np.testing.assert_allclose(prediction.sum(axis=1), 1.0, atol=1e-7)


def test_torch_classifier_is_seeded_and_returns_scores(classification_data):
    options = {
        "input_size": 3, "hidden_sizes": [5], "dropout": 0.0,
        "epochs": 3, "batch_size": 6, "random_state": 29,
    }
    first = TorchClaMlp("class", ["yes", "no"], **options).fit(classification_data)
    second = TorchClaMlp("class", ["yes", "no"], **options).fit(classification_data)

    assert isinstance(first, Classification)
    assert first.epochs_done == 3
    np.testing.assert_allclose(
        first.predict(classification_data), second.predict(classification_data), atol=1e-7
    )
    np.testing.assert_allclose(first.train_loss_hist, second.train_loss_hist, atol=1e-7)


def test_torch_regressor_infers_input_size_and_is_seeded(regression_data):
    options = {
        "hidden_sizes": [5], "dropout": 0.0, "epochs": 3,
        "batch_size": 6, "random_state": 31,
    }
    first = TorchRegMlp("target", **options).fit(regression_data)
    second = TorchRegMlp("target", **options).fit(regression_data)

    assert isinstance(first, Regression)
    assert first.input_size == 3
    assert first.predict(regression_data).shape == (30,)
    np.testing.assert_allclose(
        first.predict(regression_data), second.predict(regression_data), atol=1e-7
    )
    np.testing.assert_allclose(first.train_loss_hist, second.train_loss_hist, atol=1e-7)


def test_torch_classifier_checks_feature_count(classification_data):
    with pytest.raises(ValueError, match="fitted data has 3 predictors"):
        TorchClaMlp(
            "class", ["yes", "no"], input_size=4, hidden_sizes=[5], epochs=1
        ).fit(classification_data)


def test_torch_regressor_validation_and_stopping(regression_data):
    model = TorchRegMlp(
        "target", hidden_sizes=[4], dropout=0.0, epochs=8, batch_size=4,
        stopping_rule="patience", patience=1, random_state=37,
    ).fit(regression_data)

    assert model.val_loss_hist
    assert model.epochs_done <= 8


def test_tab_resnet_classification_contract_and_seed(classification_data):
    options = {
        "d_block": 8, "num_blocks": 2, "dropout": 0.0, "normalization": "layer",
        "epochs": 4, "batch_size": 6, "learning_rate": 0.01, "random_state": 41,
    }
    first = TorchTabResnet("class", ["yes", "no"], **options).fit(classification_data)
    second = TorchTabResnet("class", ["yes", "no"], **options).fit(classification_data)
    prediction = first.predict(classification_data)

    assert isinstance(first, TorchTabResnet)
    assert isinstance(first, Classification)
    assert first.input_size == 3
    assert list(prediction.columns) == ["yes", "no"]
    np.testing.assert_allclose(prediction.sum(axis=1), 1.0, atol=1e-6)
    np.testing.assert_allclose(prediction, second.predict(classification_data), atol=1e-7)
    np.testing.assert_allclose(first.train_loss_hist, second.train_loss_hist, atol=1e-7)


def test_tab_resnet_regression_contract_early_stopping_and_skip_identity(regression_data):
    options = {
        "d_block": 8, "num_blocks": 2, "d_hidden": 12, "dropout": 0.0,
        "normalization": "layer", "epochs": 15, "batch_size": 6,
        "learning_rate": 0.02, "stopping_rule": "patience", "patience": 5,
        "random_state": 43,
    }
    first = TorchTabResnet("target", **options).fit(regression_data)
    second = TorchTabResnet("target", **options).fit(regression_data)
    prediction = first.predict(regression_data)

    assert isinstance(first, TorchTabResnet)
    assert isinstance(first, Regression)
    assert first.input_size == 3
    assert prediction.shape == (30,)
    assert np.isfinite(prediction).all()
    assert first.val_loss_hist
    assert first.train_loss_[-1] < first.train_loss_[0]
    np.testing.assert_allclose(prediction, second.predict(regression_data), atol=1e-7)

    # Residual skip-connection invariant: zeroing residual branch makes each block an exact identity
    block = first.model.blocks[0]
    block.eval()
    with torch.no_grad():
        for param in block.parameters():
            param.zero_()
        sample = torch.randn(4, 8)
        np.testing.assert_allclose(block(sample).numpy(), sample.numpy(), atol=1e-7)


def test_tab_resnet_validates_hyperparameters(classification_data):
    with pytest.raises(ValueError, match="d_block"):
        TorchTabResnet("class", ["yes", "no"], d_block=0)
    with pytest.raises(ValueError, match="num_blocks"):
        TorchTabResnet("class", ["yes", "no"], num_blocks=0)
    with pytest.raises(ValueError, match="d_hidden"):
        TorchTabResnet("class", ["yes", "no"], d_hidden=0)
    with pytest.raises(ValueError, match="residual_dropout"):
        TorchTabResnet("class", ["yes", "no"], residual_dropout=1.0)
    with pytest.raises(ValueError, match="slevels"):
        TorchTabResnet("class", ["yes", "no"], num_classes=3)
    with pytest.raises(ValueError, match="fitted data has 3 predictors"):
        TorchTabResnet("class", ["yes", "no"], input_size=4, epochs=1).fit(classification_data)


def test_ft_transformer_mixed_classification_unseen_category_and_seed(classification_data):
    mixed = classification_data.copy()
    mixed["region"] = np.where(mixed["x1"] > 0, "north", "south")
    options = {
        "d_token": 8, "nhead": 2, "num_layers": 1, "dim_feedforward": 16,
        "dropout": 0.0, "epochs": 4, "batch_size": 6, "learning_rate": 0.01,
        "random_state": 53,
    }
    first = TorchTabFtTransformer("class", ["yes", "no"], **options).fit(mixed)
    second = TorchTabFtTransformer("class", ["yes", "no"], **options).fit(mixed)
    prediction = first.predict(mixed)

    assert isinstance(first, TorchTabFtTransformer)
    assert isinstance(first, Classification)
    assert first.num_cols_ == ["x1", "x2", "x3"]
    assert first.cat_cols_ == ["region"]
    assert first.model.num_tokens == 1 + 3 + 1
    assert list(prediction.columns) == ["yes", "no"]
    np.testing.assert_allclose(prediction.sum(axis=1), 1.0, atol=1e-6)
    np.testing.assert_allclose(prediction, second.predict(mixed), atol=1e-7)
    np.testing.assert_allclose(first.train_loss_hist, second.train_loss_hist, atol=1e-7)

    # Unseen category at inference time must map safely to unknown token index 0
    unseen = mixed.iloc[[0, 1]].copy()
    unseen["region"] = "west"
    unseen_pred = first.predict(unseen)
    assert np.isfinite(unseen_pred.to_numpy()).all()
    np.testing.assert_allclose(unseen_pred.sum(axis=1), 1.0, atol=1e-6)


def test_ft_transformer_mixed_regression_and_early_stopping(regression_data):
    mixed = regression_data.copy()
    mixed["group"] = np.where(mixed["x1"] > 0, "g1", "g2")
    options = {
        "cat_cols": ["group"], "d_token": 8, "nhead": 2, "num_layers": 1,
        "dim_feedforward": 16, "dropout": 0.0, "epochs": 15, "batch_size": 6,
        "learning_rate": 0.02, "stopping_rule": "patience", "patience": 5,
        "random_state": 59,
    }
    first = TorchTabFtTransformer("target", **options).fit(mixed)
    second = TorchTabFtTransformer("target", **options).fit(mixed)
    prediction = first.predict(mixed)

    assert isinstance(first, TorchTabFtTransformer)
    assert isinstance(first, Regression)
    assert first.cat_cols_ == ["group"]
    assert prediction.shape == (30,)
    assert np.isfinite(prediction).all()
    assert first.val_loss_hist
    assert first.train_loss_[-1] < first.train_loss_[0]
    np.testing.assert_allclose(prediction, second.predict(mixed), atol=1e-7)


def test_ft_transformer_validates_hyperparameters(classification_data):
    with pytest.raises(ValueError, match="d_token"):
        TorchTabFtTransformer("class", ["yes", "no"], d_token=0)
    with pytest.raises(ValueError, match="nhead"):
        TorchTabFtTransformer("class", ["yes", "no"], nhead=0)
    with pytest.raises(ValueError, match="divisible"):
        TorchTabFtTransformer("class", ["yes", "no"], d_token=10, nhead=3)
    with pytest.raises(ValueError, match="num_layers"):
        TorchTabFtTransformer("class", ["yes", "no"], num_layers=0)
    with pytest.raises(ValueError, match="dim_feedforward"):
        TorchTabFtTransformer("class", ["yes", "no"], dim_feedforward=0)
    with pytest.raises(ValueError, match="activation"):
        TorchTabFtTransformer("class", ["yes", "no"], activation="tanh")
    with pytest.raises(ValueError, match="slevels"):
        TorchTabFtTransformer("class", ["yes", "no"], num_classes=3)
    with pytest.raises(ValueError, match="cat_cols"):
        TorchTabFtTransformer("class", ["yes", "no"], cat_cols=["missing"], epochs=1).fit(
            classification_data
        )
