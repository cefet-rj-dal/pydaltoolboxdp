# Multivariate forecasting with PatchTST


```python
import numpy as np
import pandas as pd
import pytspredit as ts
from pydaltoolboxdp import TsPatchTst

y = ts.datasets.tsd()["y"].to_numpy()
x1 = np.concatenate([y[1:], y[-1:]])
mv = ts.ts_data_mv(pd.DataFrame({"y": y, "x1": x1}), y="y")
sample = ts.ts_sample(mv, test_size=5)
make = lambda seed: TsPatchTst(patch_len=2, stride=1, d_model=8, nhead=2,
                               num_layers=1, dim_feedforward=16, epochs=5,
                               batch_size=8, learning_rate=0.01, random_state=seed)
model = ts.TsRegswMv(
    model_y=ts.ts_mv_spec(make(61), variables=["y", "x1"]),
    models_x={"x1": ts.ts_mv_spec(make(67))}, window_size=5,
).fit(sample.train)
prediction = model.predict(steps_ahead=5)
prediction.system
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
      <th>y</th>
      <th>x1</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>0.476501</td>
      <td>0.290751</td>
    </tr>
    <tr>
      <th>1</th>
      <td>0.303479</td>
      <td>0.080412</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0.094894</td>
      <td>-0.151869</td>
    </tr>
    <tr>
      <th>3</th>
      <td>-0.190961</td>
      <td>-0.411783</td>
    </tr>
    <tr>
      <th>4</th>
      <td>-0.550476</td>
      <td>-0.756219</td>
    </tr>
  </tbody>
</table>
</div>




```python
ts.plot_ts_pred_mv(sample.train, sample.test, prediction, variable="y")
```




    
![png](fig/07-ts-patchtst-mv/output_2_0.png)
    




    
![png](fig/07-ts-patchtst-mv/output_2_1.png)
    


References: Nie et al. (2023); Vaswani et al. (2017); Paszke et al. (2019).
