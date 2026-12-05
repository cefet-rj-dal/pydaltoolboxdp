# Tabular ResNet regressor

`TorchTabResnet` without `slevels` specializes `pydaltoolbox.Regression`, applying
pre-normalized dense residual blocks (Gorishniy et al., 2021) for tabular regression.


```python
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from pydaltoolboxdp import TorchTabResnet

data = load_diabetes(as_frame=True).frame.rename(columns={"target": "disease_progression"})
train, test = train_test_split(data, test_size=0.25, random_state=7)
features = [column for column in data.columns if column != "disease_progression"]
scaler = StandardScaler().fit(train[features])
train.loc[:, features] = scaler.transform(train[features])
test.loc[:, features] = scaler.transform(test[features])

model = TorchTabResnet(
    "disease_progression", d_block=16, num_blocks=2, dropout=0.1,
    normalization="layer", epochs=40, batch_size=32, learning_rate=0.01,
    random_state=17,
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
      <td>3743.122404</td>
      <td>0.33879</td>
      <td>0.371928</td>
    </tr>
  </tbody>
</table>
</div>




```python
model.input_size, model.epochs_done_, model.train_loss_[-1]
```




    (10, 40, 2444.129893909801)



## References

- Gorishniy, Y., Rubachev, I., Khrulkov, V., & Babenko, A. (2021). *Revisiting Deep
  Learning Models for Tabular Data.* NeurIPS 2021, 34.
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image
  Recognition.* CVPR 2016, pp. 770–778.
- Paszke, A., et al. (2019). *PyTorch: An Imperative Style, High-Performance Deep
  Learning Library.* NeurIPS 32.
