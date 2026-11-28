# Encoding and decoding time-series windows

`AutoencEd` maps each `p`-lag window through a `k`-dimensional bottleneck back to `p`
attributes. Windows that contain an atypical value tend to be reconstructed worse, which
is the basis of reconstruction-based anomaly detection (`HanAutoencoder`). This mirrors
`daltoolboxdp` example `02_ts_encode-decode.R`.


```python
import pandas as pd
import pytspredit as ts

from pydaltoolboxdp import AutoencEd

tsd = ts.datasets.tsd()
tsd.loc[38, "y"] = tsd.loc[38, "y"] * 6  # R index 39: synthetic outlier
windows = ts.ts_data(tsd["y"], sw=5)
ts.plot_ts(x=tsd["x"], y=tsd["y"])
```




    
![png](fig/05-ts-encode-decode/output_1_0.png)
    




    
![png](fig/05-ts-encode-decode/output_1_1.png)
    



```python
sample = ts.ts_sample(windows, test_size=5)
train, test = sample.train, sample.test

model = AutoencEd(input_size=5, encoding_size=3, random_state=42).fit(train)
pd.DataFrame(model.transform(train), columns=train.columns).head()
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
      <td>-0.003598</td>
      <td>0.252739</td>
      <td>0.490359</td>
      <td>0.703273</td>
      <td>0.854987</td>
    </tr>
    <tr>
      <th>1</th>
      <td>0.251407</td>
      <td>0.484406</td>
      <td>0.690124</td>
      <td>0.857530</td>
      <td>0.959380</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0.487024</td>
      <td>0.686051</td>
      <td>0.850687</td>
      <td>0.963002</td>
      <td>1.008497</td>
    </tr>
    <tr>
      <th>3</th>
      <td>0.682020</td>
      <td>0.846878</td>
      <td>0.956489</td>
      <td>1.023523</td>
      <td>1.004076</td>
    </tr>
    <tr>
      <th>4</th>
      <td>0.849471</td>
      <td>0.959892</td>
      <td>1.008818</td>
      <td>1.005977</td>
      <td>0.924590</td>
    </tr>
  </tbody>
</table>
</div>




```python
reconstructed = pd.DataFrame(model.transform(test), columns=test.columns, index=test.index)
reconstructed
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
      <td>1.002983</td>
      <td>0.931600</td>
      <td>0.816109</td>
      <td>0.649666</td>
      <td>0.430423</td>
    </tr>
    <tr>
      <th>1</th>
      <td>0.936774</td>
      <td>0.812355</td>
      <td>0.633686</td>
      <td>0.430914</td>
      <td>0.183241</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0.847973</td>
      <td>0.588249</td>
      <td>0.337153</td>
      <td>0.019047</td>
      <td>-0.273564</td>
    </tr>
    <tr>
      <th>3</th>
      <td>0.598598</td>
      <td>0.322684</td>
      <td>0.069290</td>
      <td>-0.220766</td>
      <td>-0.477037</td>
    </tr>
    <tr>
      <th>4</th>
      <td>0.356248</td>
      <td>0.111696</td>
      <td>-0.140513</td>
      <td>-0.382345</td>
      <td>-0.594548</td>
    </tr>
  </tbody>
</table>
</div>




```python
((test - reconstructed) ** 2).mean(axis=1).rename("window MSE")
```




    0    0.000307
    1    0.000183
    2    0.012965
    3    0.019480
    4    0.021967
    Name: window MSE, dtype: float64



## References

- Hinton, G. E., and Salakhutdinov, R. R. (2006). *Reducing the Dimensionality of Data
  with Neural Networks.* Science, 313(5786), 504–507.
