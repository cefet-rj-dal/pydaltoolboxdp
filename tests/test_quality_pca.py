"""R-free parity guard for AutoencPcaE and AutoencPcaEd against R prcomp reference."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from pydaltoolboxdp import AutoencPcaE, AutoencPcaEd

_REF = Path(__file__).resolve().parent.parent / "develop" / "parity" / "pca_ref.json"


def _load() -> dict:
    return json.loads(_REF.read_text(encoding="utf-8"))


@pytest.mark.skipif(not _REF.exists(), reason="run daltoolboxdp/develop/parity/pca_reticulate.R")
def test_pca_autoencoder_matches_r_reference():
    ref = _load()
    data = np.asarray(ref["data"], dtype=np.float64)
    input_size = int(ref["input_size"])
    encoding_size = int(ref["encoding_size"])

    # Exact double-precision parity against R prcomp reference (<= 1e-10)
    enc64 = AutoencPcaE(input_size=input_size, encoding_size=encoding_size, dtype="float64").fit(
        data
    )
    ed64 = AutoencPcaEd(input_size=input_size, encoding_size=encoding_size, dtype="float64").fit(
        data
    )

    np.testing.assert_allclose(
        np.abs(enc64.transform(data)), np.asarray(ref["abs_scores"]), atol=1e-10, rtol=1e-10
    )
    np.testing.assert_allclose(
        ed64.transform(data), np.asarray(ref["reconstruction"]), atol=1e-10, rtol=1e-10
    )
    np.testing.assert_allclose(ed64.train_loss_[0], float(ref["train_loss"]), atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(
        enc64.explained_variance_, np.asarray(ref["explained_variance"]), atol=1e-10, rtol=1e-10
    )
    np.testing.assert_allclose(
        enc64.explained_variance_ratio_,
        np.asarray(ref["explained_variance_ratio"]),
        atol=1e-10,
        rtol=1e-10,
    )

    # Default float32 PyTorch forward parity (<= 1e-6 absolute, ~2 ULPs of float32)
    enc32 = AutoencPcaE(input_size=input_size, encoding_size=encoding_size, dtype="float32").fit(
        data
    )
    ed32 = AutoencPcaEd(input_size=input_size, encoding_size=encoding_size, dtype="float32").fit(
        data
    )
    np.testing.assert_allclose(
        np.abs(enc32.transform(data)), np.asarray(ref["abs_scores"]), atol=1e-6, rtol=0.0
    )
    np.testing.assert_allclose(
        ed32.transform(data), np.asarray(ref["reconstruction"]), atol=1e-6, rtol=0.0
    )
    np.testing.assert_allclose(ed32.train_loss_[0], float(ref["train_loss"]), atol=1e-6, rtol=0.0)
