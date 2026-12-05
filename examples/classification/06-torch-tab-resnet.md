# Tabular ResNet classifier

`TorchTabResnet` applies pre-normalized dense residual blocks (Gorishniy et al., 2021)
for tabular classification under the `pydaltoolbox` `Classification` contract.


```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from pydaltoolboxdp import TorchTabResnet

iris = load_iris(as_frame=True).frame.rename(columns={"target": "class"})
iris["class"] = iris["class"].map(dict(enumerate(load_iris().target_names)))
train, test = train_test_split(iris, test_size=0.25, random_state=7, stratify=iris["class"])
features = [column for column in iris.columns if column != "class"]
scaler = StandardScaler().fit(train[features])
train.loc[:, features] = scaler.transform(train[features])
test.loc[:, features] = scaler.transform(test[features])

levels = list(load_iris().target_names)
model = TorchTabResnet(
    "class", levels, d_block=16, num_blocks=2, dropout=0.1,
    normalization="layer", epochs=40, batch_size=16, learning_rate=0.01,
    random_state=13,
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
      <td>0.947368</td>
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
model.epochs_done_, model.train_loss_[-1]
```




    (40, 0.015056665487853544)



## References

- Gorishniy, Y., Rubachev, I., Khrulkov, V., & Babenko, A. (2021). *Revisiting Deep
  Learning Models for Tabular Data.* NeurIPS 2021, 34.
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image
  Recognition.* CVPR 2016, pp. 770–778.
- Paszke, A., et al. (2019). *PyTorch: An Imperative Style, High-Performance Deep
  Learning Library.* NeurIPS 32.
