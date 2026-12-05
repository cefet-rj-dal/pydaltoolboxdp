# Tabular FT-Transformer regressor

`TorchTabFtTransformer` without `slevels` specializes `pydaltoolbox.Regression`,
tokenizing mixed numerical and categorical predictors for Transformer-based regression.


```python
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from pydaltoolboxdp import TorchTabFtTransformer

data = load_diabetes(as_frame=True).frame.rename(columns={"target": "disease_progression"})
data["bmi_group"] = np.where(data["bmi"] > 0, "high", "low")
train, test = train_test_split(data, test_size=0.25, random_state=7)
num_features = [c for c in data.columns if c not in {"disease_progression", "bmi_group"}]
scaler = StandardScaler().fit(train[num_features])
train.loc[:, num_features] = scaler.transform(train[num_features])
test.loc[:, num_features] = scaler.transform(test[num_features])

model = TorchTabFtTransformer(
    "disease_progression", d_token=16, nhead=2, num_layers=2, dim_feedforward=32,
    dropout=0.1, epochs=30, batch_size=32, learning_rate=0.01, random_state=17,
).fit(train)
prediction = model.predict(test)
evaluation = model.evaluate(test["disease_progression"], prediction)
evaluation["metrics"]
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
      <th>smape</th>
      <th>R2</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>4556.272135</td>
      <td>0.38631</td>
      <td>0.235487</td>
    </tr>
  </tbody>
</table>
</div>




```python
model.num_cols_, model.cat_cols_, model.epochs_done_, model.train_loss_[-1]
```




    (['age', 'sex', 'bmi', 'bp', 's1', 's2', 's3', 's4', 's5', 's6'],
     ['bmi_group'],
     30,
     4986.542147549716)



## References

- Gorishniy, Y., Rubachev, I., Khrulkov, V., & Babenko, A. (2021). *Revisiting Deep
  Learning Models for Tabular Data.* NeurIPS 2021, 34.
- Vaswani, A., et al. (2017). *Attention Is All You Need.* NeurIPS 2017, 30.
- Paszke, A., et al. (2019). *PyTorch: An Imperative Style, High-Performance Deep
  Learning Library.* NeurIPS 32.
