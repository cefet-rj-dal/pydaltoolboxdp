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
linear PCA autoencoder, achieving the global minimum of squared reconstruction error for
a rank-`encoding_size` linear bottleneck.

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
model = AutoencPcaEd(input_size=5, encoding_size=3).fit(train)

pd.DataFrame(
    {
        "train_mse": model.train_loss_,
        "cumulative_var_ratio": [float(model.explained_variance_ratio_.sum())],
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

Because the PCA subspace is globally optimal for linear reconstruction under squared
error, `AutoencPcaEd` provides a fast, deterministic linear baseline for reconstruction
and anomaly-detection pipelines.

## References

- Baldi, P., & Hornik, K. (1989). *Neural networks and principal component analysis:
  Learning from examples without local minima.* Neural Networks, 2(1), 53–58.
  https://doi.org/10.1016/0893-6080(89)90014-2
- Jolliffe, I. T. (2002). *Principal Component Analysis* (2nd ed.). Springer.
  https://doi.org/10.1007/b98835
