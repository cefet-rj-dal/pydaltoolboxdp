# Tabular FT-Transformer classifier

`TorchTabFtTransformer` tokenizes numerical and categorical features into a sequence
with a `[CLS]` token and encodes them with a pre-norm Transformer (Gorishniy et al., 2021).


```python
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from pydaltoolboxdp import TorchTabFtTransformer

iris = load_iris(as_frame=True).frame.rename(columns={"target": "class"})
iris["class"] = iris["class"].map(dict(enumerate(load_iris().target_names)))
iris["petal_band"] = np.where(iris["petal length (cm)"] > 3.5, "long", "short")
train, test = train_test_split(iris, test_size=0.25, random_state=7, stratify=iris["class"])
num_features = [c for c in iris.columns if c not in {"class", "petal_band"}]
scaler = StandardScaler().fit(train[num_features])
train.loc[:, num_features] = scaler.transform(train[num_features])
test.loc[:, num_features] = scaler.transform(test[num_features])

levels = list(load_iris().target_names)
model = TorchTabFtTransformer(
    "class", levels, d_token=16, nhead=2, num_layers=2, dim_feedforward=32,
    dropout=0.1, epochs=30, batch_size=16, learning_rate=0.01, random_state=13,
).fit(train)
prediction = model.predict(test)
evaluation = model.evaluate(test["class"], prediction)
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
      <th>accuracy</th>
      <th>TP</th>
      <th>TN</th>
      <th>FP</th>
      <th>FN</th>
      <th>precision</th>
      <th>recall</th>
      <th>sensitivity</th>
      <th>specificity</th>
      <th>f1</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>0.973684</td>
      <td>13</td>
      <td>25</td>
      <td>0</td>
      <td>0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
    </tr>
  </tbody>
</table>
</div>




```python
model.num_cols_, model.cat_cols_, model.epochs_done_, model.train_loss_[-1]
```




    (['sepal length (cm)',
      'sepal width (cm)',
      'petal length (cm)',
      'petal width (cm)'],
     ['petal_band'],
     30,
     0.11406279967299529)



## References

- Gorishniy, Y., Rubachev, I., Khrulkov, V., & Babenko, A. (2021). *Revisiting Deep
  Learning Models for Tabular Data.* NeurIPS 2021, 34.
- Vaswani, A., et al. (2017). *Attention Is All You Need.* NeurIPS 2017, 30.
- Paszke, A., et al. (2019). *PyTorch: An Imperative Style, High-Performance Deep
  Learning Library.* NeurIPS 32.
