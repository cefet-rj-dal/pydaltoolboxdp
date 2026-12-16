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
      <th>explained_variance</th>
      <th>explained_variance_ratio</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>5.604231e-01</td>
      <td>8.795004e-01</td>
    </tr>
    <tr>
      <th>1</th>
      <td>7.678312e-02</td>
      <td>1.204996e-01</td>
    </tr>
    <tr>
      <th>2</th>
      <td>4.082360e-32</td>
      <td>6.406654e-32</td>
    </tr>
  </tbody>
</table>
</div>



## Transform unseen windows


```python
encoded = model.transform(test)
pd.DataFrame(encoded, columns=["pc1", "pc2", "pc3"]).head()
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
      <th>pc1</th>
      <th>pc2</th>
      <th>pc3</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>0.829755</td>
      <td>-0.174452</td>
      <td>1.511761e-16</td>
    </tr>
    <tr>
      <th>1</th>
      <td>0.948537</td>
      <td>-0.086855</td>
      <td>-1.731249e-16</td>
    </tr>
    <tr>
      <th>2</th>
      <td>1.005740</td>
      <td>0.007416</td>
      <td>1.968318e-16</td>
    </tr>
    <tr>
      <th>3</th>
      <td>0.997808</td>
      <td>0.102499</td>
      <td>2.105407e-16</td>
    </tr>
    <tr>
      <th>4</th>
      <td>0.925233</td>
      <td>0.192484</td>
      <td>4.285056e-17</td>
    </tr>
  </tbody>
</table>
</div>




```python
encoded.shape
```




    (10, 3)



The five lag dimensions are projected analytically onto three orthogonal principal
components. Consumers can use `AutoencPcaE` anywhere an `AutoencBaseE` transformation is
accepted.

## References

- Baldi, P., & Hornik, K. (1989). *Neural networks and principal component analysis:
  Learning from examples without local minima.* Neural Networks, 2(1), 53–58.
  https://doi.org/10.1016/0893-6080(89)90014-2
- Jolliffe, I. T. (2002). *Principal Component Analysis* (2nd ed.). Springer.
  https://doi.org/10.1007/b98835
