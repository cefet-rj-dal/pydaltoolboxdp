---
jupyter:
  jupytext:
    text_representation:
      extension: .md
      format_name: markdown
  kernelspec:
    display_name: Python 3
    language: python
    name: python3
---

# PCA autoencoder — encode

`AutoencPcaE` is a tied linear autoencoder whose weights are fitted analytically via
exact SVD rather than iterative gradient descent. Once fitted, the principal-component
weights are loaded into frozen PyTorch `nn.Linear` layers that execute every forward
pass on the configured `dtype` (`"float32"` or `"float64"`) and `device` (`"cpu"` or
`"cuda"`).

Because a linear autoencoder under squared reconstruction error has no suboptimal local
minima and spans the leading principal-component subspace (Bourlard & Kamp, 1988; Baldi
& Hornik, 1989), `AutoencPcaE` provides a fast, deterministic baseline for latent
representation learning. This example mirrors `daltoolboxdp::autoenc_pca_e()`.

## Data and preprocessing

```python
import numpy as np
import pandas as pd
import pytspredit as ts

from pydaltoolboxdp import AutoencPcaE

windows = ts.ts_data(ts.datasets.tsd()["y"], sw=5)
preprocess = ts.TsNormGminmax().fit(windows)
windows = preprocess.transform(windows)
sample = ts.ts_sample(windows, test_size=10)
train, test = sample.train, sample.test

train.head()
```

## Fit a 5 → 3 analytic PCA encoder

No training epochs or learning-rate tuning are required (`epochs_done_ == 0`). You can
optionally choose `dtype="float64"` for double-precision forward passes or
`device="cuda"` when a GPU is available.

```python
model = AutoencPcaE(
    input_size=5,
    encoding_size=3,
    dtype="float32",
    device="cpu",
).fit(train)

pd.DataFrame(
    {
        "component": [f"pc{i}" for i in range(1, model.encoding_size + 1)],
        "explained_variance": model.explained_variance_,
        "explained_variance_ratio": model.explained_variance_ratio_,
    }
)
```

Verify that the learned encoder weight columns are orthonormal (`W^T W = I`):

```python
gram = model.encoder_weights_.T @ model.encoder_weights_
pd.DataFrame(np.round(gram, 6), columns=["pc1", "pc2", "pc3"], index=["pc1", "pc2", "pc3"])
```

## Transform unseen windows

```python
encoded = model.transform(test)
pd.DataFrame(encoded, columns=["pc1", "pc2", "pc3"]).head()
```

```python
encoded.shape, str(encoded.dtype)
```

## What to observe

- **Analytic optimality:** `fit()` solves the rank-`encoding_size` linear bottleneck in
  one SVD call (`epochs_done_ == 0`) with deterministic, canonicalized component signs.
- **PyTorch execution:** `transform()` runs through frozen `nn.Linear` layers on the
  selected `dtype` and `device`, returning a `(n_samples, encoding_size)` array.
- **Drop-in compatibility:** `AutoencPcaE` inherits from `AutoencBaseE` and can be used
  wherever an iterative encoder such as `AutoencE` is accepted.

## References

- Bourlard, H., & Kamp, Y. (1988). *Auto-association by multilayer perceptrons and
  singular value decomposition.* Biological Cybernetics, 59(4-5), 291-294.
  https://doi.org/10.1007/BF00332918
- Baldi, P., & Hornik, K. (1989). *Neural networks and principal component analysis:
  Learning from examples without local minima.* Neural Networks, 2(1), 53-58.
  https://doi.org/10.1016/0893-6080(89)90014-2
- Jolliffe, I. T. (2002). *Principal Component Analysis* (2nd ed.). Springer.
  https://doi.org/10.1007/b98835
