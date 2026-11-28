# Encoding time-series windows

A sliding window turns a series into `p` lagged attributes; `AutoencE` compresses each
window into `k < p` latent attributes. A synthetic outlier is injected to show how an
atypical window is represented. This mirrors `daltoolboxdp` example `01_ts_encode.R`.


```python
import pandas as pd
import pytspredit as ts

from pydaltoolboxdp import AutoencE

tsd = ts.datasets.tsd()
tsd.loc[38, "y"] = tsd.loc[38, "y"] * 6  # R index 39: synthetic outlier
windows = ts.ts_data(tsd["y"], sw=5)
ts.plot_ts(x=tsd["x"], y=tsd["y"])
```




    
![png](fig/04-ts-encode/output_1_0.png)
    




    
![png](fig/04-ts-encode/output_1_1.png)
    



```python
sample = ts.ts_sample(windows, test_size=5)
train, test = sample.train, sample.test

model = AutoencE(input_size=5, encoding_size=3, random_state=42).fit(train)
pd.DataFrame(model.transform(train), columns=["z1", "z2", "z3"]).head()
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
      <th>z1</th>
      <th>z2</th>
      <th>z3</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>0.014893</td>
      <td>-0.445031</td>
      <td>-1.009048</td>
    </tr>
    <tr>
      <th>1</th>
      <td>-0.230547</td>
      <td>-0.725094</td>
      <td>-1.140070</td>
    </tr>
    <tr>
      <th>2</th>
      <td>-0.463132</td>
      <td>-0.959729</td>
      <td>-1.209924</td>
    </tr>
    <tr>
      <th>3</th>
      <td>-0.656233</td>
      <td>-1.120629</td>
      <td>-1.227862</td>
    </tr>
    <tr>
      <th>4</th>
      <td>-0.801245</td>
      <td>-1.197352</td>
      <td>-1.166963</td>
    </tr>
  </tbody>
</table>
</div>




```python
pd.DataFrame(model.transform(test), columns=["z1", "z2", "z3"])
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
      <th>z1</th>
      <th>z2</th>
      <th>z3</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>-0.944157</td>
      <td>-1.015123</td>
      <td>-0.605072</td>
    </tr>
    <tr>
      <th>1</th>
      <td>-0.905403</td>
      <td>-0.807828</td>
      <td>-0.300192</td>
    </tr>
    <tr>
      <th>2</th>
      <td>-0.861228</td>
      <td>-0.452986</td>
      <td>0.237471</td>
    </tr>
    <tr>
      <th>3</th>
      <td>-0.595529</td>
      <td>-0.065067</td>
      <td>0.484951</td>
    </tr>
    <tr>
      <th>4</th>
      <td>-0.370421</td>
      <td>0.265482</td>
      <td>0.632294</td>
    </tr>
  </tbody>
</table>
</div>



## References

- Hinton, G. E., and Salakhutdinov, R. R. (2006). *Reducing the Dimensionality of Data
  with Neural Networks.* Science, 313(5786), 504–507.
