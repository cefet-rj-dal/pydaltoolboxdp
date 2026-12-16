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

    enc = AutoencPcaE(input_size=input_size, encoding_size=encoding_size).fit(data)
    ed = AutoencPcaEd(input_size=input_size, encoding_size=encoding_size).fit(data)

    scores = enc.transform(data)
    recon = ed.transform(data)

    np.testing.assert_allclose(np.abs(scores), np.asarray(ref["abs_scores"]), atol=1e-7, rtol=1e-7)
    np.testing.assert_allclose(recon, np.asarray(ref["reconstruction"]), atol=1e-7, rtol=1e-7)
    np.testing.assert_allclose(ed.train_loss_[0], float(ref["train_loss"]), atol=1e-7, rtol=1e-7)
    np.testing.assert_allclose(
        enc.explained_variance_, np.asarray(ref["explained_variance"]), atol=1e-7, rtol=1e-7
    )
    np.testing.assert_allclose(
        enc.explained_variance_ratio_,
        np.asarray(ref["explained_variance_ratio"]),
        atol=1e-7,
        rtol=1e-7,
    )
