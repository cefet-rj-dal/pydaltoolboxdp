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
model = AutoencPcaEd(input_size=5, encoding_size=3).fit(train)

pd.DataFrame(
    {
        "train_mse": model.train_loss_,
        "cumulative_var_ratio": [float(model.explained_variance_ratio_.sum())],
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
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1.711635e-32</td>
      <td>1.0</td>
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
      <td>1.479114e-32</td>
      <td>1.0</td>
    </tr>
    <tr>
      <th>t3</th>
      <td>1.602374e-32</td>
      <td>1.0</td>
    </tr>
    <tr>
      <th>t2</th>
      <td>2.619265e-32</td>
      <td>1.0</td>
    </tr>
    <tr>
      <th>t1</th>
      <td>2.834969e-32</td>
      <td>1.0</td>
    </tr>
    <tr>
      <th>t0</th>
      <td>1.170965e-32</td>
      <td>1.0</td>
    </tr>
  </tbody>
</table>
</div>



Because the PCA subspace is globally optimal for linear reconstruction under squared
error, `AutoencPcaEd` provides a fast, deterministic linear baseline for reconstruction
and anomaly-detection pipelines.

## References

- Baldi, P., & Hornik, K. (1989). *Neural networks and principal component analysis:
  Learning from examples without local minima.* Neural Networks, 2(1), 53–58.
  https://doi.org/10.1016/0893-6080(89)90014-2
- Jolliffe, I. T. (2002). *Principal Component Analysis* (2nd ed.). Springer.
  https://doi.org/10.1007/b98835
