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

`AutoencPcaE` fits a tied linear autoencoder analytically via exact SVD, mapping
observations onto the leading `encoding_size` principal components without iterative
gradient epochs. This mirrors the `daltoolboxdp::autoenc_pca_e()` example.

## Data and preprocessing

```python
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

```python
model = AutoencPcaE(input_size=5, encoding_size=3).fit(train)

pd.DataFrame(
    {
        "explained_variance": model.explained_variance_,
        "explained_variance_ratio": model.explained_variance_ratio_,
    }
)
```

## Transform unseen windows

```python
encoded = model.transform(test)
pd.DataFrame(encoded, columns=["pc1", "pc2", "pc3"]).head()
```

```python
encoded.shape
```

The five lag dimensions are projected analytically onto three orthogonal principal
components. Consumers can use `AutoencPcaE` anywhere an `AutoencBaseE` transformation is
accepted.

## References

- Baldi, P., & Hornik, K. (1989). *Neural networks and principal component analysis:
  Learning from examples without local minima.* Neural Networks, 2(1), 53–58.
  https://doi.org/10.1016/0893-6080(89)90014-2
- Jolliffe, I. T. (2002). *Principal Component Analysis* (2nd ed.). Springer.
  https://doi.org/10.1007/b98835
