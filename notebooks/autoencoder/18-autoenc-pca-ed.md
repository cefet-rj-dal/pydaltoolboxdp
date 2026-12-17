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

# PCA autoencoder — encode and decode

`AutoencPcaEd` exposes the complete encode/decode path of the analytically fitted tied
linear PCA autoencoder. The leading `encoding_size` principal components are computed
via exact SVD and loaded into frozen PyTorch `nn.Linear` encoder and decoder layers,
achieving the global minimum of squared reconstruction error for a linear bottleneck of
rank `encoding_size` (Bourlard & Kamp, 1988; Baldi & Hornik, 1989).

This example mirrors `daltoolboxdp::autoenc_pca_ed()` and evaluates reconstruction
quality on unseen sliding windows.

## Data and preprocessing

```python
import numpy as np
import pandas as pd
import pytspredit as ts

from pydaltoolboxdp import AutoencPcaEd

windows = ts.ts_data(ts.datasets.tsd()["y"], sw=5)
preprocess = ts.TsNormGminmax().fit(windows)
windows = preprocess.transform(windows)
sample = ts.ts_sample(windows, test_size=10)
train, test = sample.train, sample.test

train.head()
```

## Fit a 5 → 3 → 5 analytic PCA autoencoder

```python
model = AutoencPcaEd(
    input_size=5,
    encoding_size=3,
    dtype="float32",
    device="cpu",
).fit(train)

pd.DataFrame(
    {
        "train_mse": model.train_loss_,
        "cumulative_var_ratio": [float(model.explained_variance_ratio_.sum())],
        "epochs_done": [model.epochs_done_],
    }
)
```

## Reconstruct unseen windows

```python
reconstructed = model.transform(test)
reconstructed = pd.DataFrame(reconstructed, columns=test.columns, index=test.index)
reconstructed.head()
```

```python
mse = ((test - reconstructed) ** 2).mean()
r2 = {
    column: np.corrcoef(test[column], reconstructed[column])[0, 1] ** 2
    for column in test.columns
}
pd.DataFrame({"mse": mse, "R2": pd.Series(r2)})
```

## What to observe

- **Global linear lower bound:** Under squared reconstruction error, no linear
  autoencoder with the same bottleneck size can achieve a lower training MSE than
  `AutoencPcaEd`.
- **Precision and device control:** Set `dtype="float64"` when double-precision
  forward passes are required, or `device="cuda"` for GPU execution.
- **Downstream pipelines:** Because `AutoencPcaEd` implements `AutoencBaseEd`, it plugs
  directly into reconstruction-based anomaly and change-point detectors such as
  `HanAutoencoder` and `HcpWaypoint` as a fast linear baseline.

## References

- Bourlard, H., & Kamp, Y. (1988). *Auto-association by multilayer perceptrons and
  singular value decomposition.* Biological Cybernetics, 59(4-5), 291-294.
  https://doi.org/10.1007/BF00332918
- Baldi, P., & Hornik, K. (1989). *Neural networks and principal component analysis:
  Learning from examples without local minima.* Neural Networks, 2(1), 53-58.
  https://doi.org/10.1016/0893-6080(89)90014-2
- Jolliffe, I. T. (2002). *Principal Component Analysis* (2nd ed.). Springer.
  https://doi.org/10.1007/b98835
