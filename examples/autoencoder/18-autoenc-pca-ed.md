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




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>t4</th>
      <th>t3</th>
      <th>t2</th>
      <th>t1</th>
      <th>t0</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>0.500450</td>
      <td>0.624351</td>
      <td>0.740549</td>
      <td>0.841818</td>
      <td>0.921863</td>
    </tr>
    <tr>
      <th>1</th>
      <td>0.624351</td>
      <td>0.740549</td>
      <td>0.841818</td>
      <td>0.921863</td>
      <td>0.975706</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0.740549</td>
      <td>0.841818</td>
      <td>0.921863</td>
      <td>0.975706</td>
      <td>1.000000</td>
    </tr>
    <tr>
      <th>3</th>
      <td>0.841818</td>
      <td>0.921863</td>
      <td>0.975706</td>
      <td>1.000000</td>
      <td>0.993235</td>
    </tr>
    <tr>
      <th>4</th>
      <td>0.921863</td>
      <td>0.975706</td>
      <td>1.000000</td>
      <td>0.993235</td>
      <td>0.955830</td>
    </tr>
  </tbody>
</table>
</div>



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




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>train_mse</th>
      <th>cumulative_var_ratio</th>
      <th>epochs_done</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1.540007e-15</td>
      <td>1.0</td>
      <td>0</td>
    </tr>
  </tbody>
</table>
</div>



## Reconstruct unseen windows


```python
reconstructed = model.transform(test)
reconstructed = pd.DataFrame(reconstructed, columns=test.columns, index=test.index)
reconstructed.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>t4</th>
      <th>t3</th>
      <th>t2</th>
      <th>t1</th>
      <th>t0</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>0.725834</td>
      <td>0.829472</td>
      <td>0.912653</td>
      <td>0.970205</td>
      <td>0.998550</td>
    </tr>
    <tr>
      <th>1</th>
      <td>0.829472</td>
      <td>0.912653</td>
      <td>0.970205</td>
      <td>0.998550</td>
      <td>0.995925</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0.912653</td>
      <td>0.970205</td>
      <td>0.998550</td>
      <td>0.995925</td>
      <td>0.962494</td>
    </tr>
    <tr>
      <th>3</th>
      <td>0.970205</td>
      <td>0.998550</td>
      <td>0.995925</td>
      <td>0.962494</td>
      <td>0.900336</td>
    </tr>
    <tr>
      <th>4</th>
      <td>0.998550</td>
      <td>0.995925</td>
      <td>0.962494</td>
      <td>0.900336</td>
      <td>0.813315</td>
    </tr>
  </tbody>
</table>
</div>




```python
mse = ((test - reconstructed) ** 2).mean()
r2 = {
    column: np.corrcoef(test[column], reconstructed[column])[0, 1] ** 2
    for column in test.columns
}
pd.DataFrame({"mse": mse, "R2": pd.Series(r2)})
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>mse</th>
      <th>R2</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>t4</th>
      <td>1.419504e-15</td>
      <td>1.0</td>
    </tr>
    <tr>
      <th>t3</th>
      <td>1.214964e-15</td>
      <td>1.0</td>
    </tr>
    <tr>
      <th>t2</th>
      <td>1.347394e-15</td>
      <td>1.0</td>
    </tr>
    <tr>
      <th>t1</th>
      <td>1.625140e-15</td>
      <td>1.0</td>
    </tr>
    <tr>
      <th>t0</th>
      <td>5.806352e-16</td>
      <td>1.0</td>
    </tr>
  </tbody>
</table>
</div>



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
