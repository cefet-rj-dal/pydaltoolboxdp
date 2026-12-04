# Multivariate forecasting with GRU


```python
import numpy as np
import pandas as pd
import pytspredit as ts
from pydaltoolboxdp import TsGru

y = ts.datasets.tsd()["y"].to_numpy()
x1 = np.concatenate([y[1:], y[-1:]])
mv = ts.ts_data_mv(pd.DataFrame({"y": y, "x1": x1}), y="y")
sample = ts.ts_sample(mv, test_size=5)
make = lambda seed: TsGru(hidden_size=4, epochs=5, batch_size=8,
                           learning_rate=0.01, random_state=seed)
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
      <td>0.240747</td>
      <td>0.555648</td>
    </tr>
    <tr>
      <th>1</th>
      <td>0.231773</td>
      <td>0.534748</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0.227624</td>
      <td>0.520656</td>
    </tr>
    <tr>
      <th>3</th>
      <td>0.224109</td>
      <td>0.511854</td>
    </tr>
    <tr>
      <th>4</th>
      <td>0.221592</td>
      <td>0.507362</td>
    </tr>
  </tbody>
</table>
</div>




```python
ts.plot_ts_pred_mv(sample.train, sample.test, prediction, variable="y")
```




    
![png](fig/04-ts-gru-mv/output_2_0.png)
    




    
![png](fig/04-ts-gru-mv/output_2_1.png)
    


References: Cho et al. (2014); Chung et al. (2014); Paszke et al. (2019).
