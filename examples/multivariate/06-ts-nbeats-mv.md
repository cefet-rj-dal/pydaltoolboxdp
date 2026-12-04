# Multivariate forecasting with N-BEATS


```python
import numpy as np
import pandas as pd
import pytspredit as ts
from pydaltoolboxdp import TsNbeats

y = ts.datasets.tsd()["y"].to_numpy()
x1 = np.concatenate([y[1:], y[-1:]])
mv = ts.ts_data_mv(pd.DataFrame({"y": y, "x1": x1}), y="y")
sample = ts.ts_sample(mv, test_size=5)
make = lambda seed: TsNbeats(stack_types=("generic", "generic"), num_blocks=2,
                             num_layers=2, hidden_size=12, epochs=5, batch_size=8,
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
      <td>0.294989</td>
      <td>0.636230</td>
    </tr>
    <tr>
      <th>1</th>
      <td>0.199522</td>
      <td>0.623645</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0.159056</td>
      <td>0.661432</td>
    </tr>
    <tr>
      <th>3</th>
      <td>0.228910</td>
      <td>0.706996</td>
    </tr>
    <tr>
      <th>4</th>
      <td>0.395320</td>
      <td>0.723652</td>
    </tr>
  </tbody>
</table>
</div>




```python
ts.plot_ts_pred_mv(sample.train, sample.test, prediction, variable="y")
```




    
![png](fig/06-ts-nbeats-mv/output_2_0.png)
    




    
![png](fig/06-ts-nbeats-mv/output_2_1.png)
    


References: Oreshkin et al. (2020); Paszke et al. (2019).
