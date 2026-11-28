# PyTorch MLP classifier — dynamic validation with patience

`TorchClaMlp` reshuffles train/validation partitions during training and stops after
`patience` epochs without validation improvement, restoring the best weights. This mirrors
`daltoolboxdp` example `08_torch_cla_mlp_dynamic_patience.R`.


```python
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from pydaltoolboxdp import TorchClaMlp

iris = load_iris(as_frame=True).frame.rename(columns={"target": "class"})
iris["class"] = iris["class"].map(dict(enumerate(load_iris().target_names)))
train, test = train_test_split(iris, test_size=0.25, random_state=1, stratify=iris["class"])
features = [column for column in iris.columns if column != "class"]
scaler = StandardScaler().fit(train[features])
train.loc[:, features] = scaler.transform(train[features])
test.loc[:, features] = scaler.transform(test[features])

levels = list(load_iris().target_names)
model = TorchClaMlp(
    "class", levels, input_size=4, hidden_sizes=[16, 8], epochs=300,
    validation_strategy="dynamic", stopping_rule="patience", patience=20,
    val_ratio=0.2, random_state=42,
).fit(train)
model.epochs_done_
```




    90




```python
train_eval = model.evaluate(train["class"], model.predict(train))
test_eval = model.evaluate(test["class"], model.predict(test))
pd.concat({"train": train_eval["metrics"], "test": test_eval["metrics"]})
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
      <th>train</th>
      <th>0</th>
      <td>0.937500</td>
      <td>38</td>
      <td>74</td>
      <td>0</td>
      <td>0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
    </tr>
    <tr>
      <th>test</th>
      <th>0</th>
      <td>0.894737</td>
      <td>12</td>
      <td>26</td>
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
history = pd.DataFrame({"train_loss": model.train_loss_, "val_loss": model.val_loss_})
history.plot(color=["tab:blue", "tab:orange"], xlabel="epoch", ylabel="cross-entropy");
```


    
![png](fig/03-torch-cla-mlp-dynamic-patience/output_3_0.png)
    


## References

- Prechelt, L. (1998). Early Stopping — But When? In *Neural Networks: Tricks of the
  Trade*, LNCS 1524, 55–69. Springer.
- Goodfellow, I., Bengio, Y., and Courville, A. (2016). *Deep Learning.* MIT Press.
