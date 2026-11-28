# PyTorch MLP regressor — dynamic validation with patience

With `validation_strategy="dynamic"`, `TorchRegMlp` periodically reshuffles the
train/validation partition, so early stopping does not depend on one held-out block.
This mirrors `daltoolboxdp` example `03_torch_reg_mlp_dynamic_patience.R` (the R example
uses `MASS::Boston`; scikit-learn's diabetes data plays the same role here).


```python
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from pydaltoolboxdp import TorchRegMlp

data = load_diabetes(as_frame=True).frame.rename(columns={"target": "disease_progression"})
train, test = train_test_split(data, test_size=0.25, random_state=1)
features = [column for column in data.columns if column != "disease_progression"]
scaler = StandardScaler().fit(train[features])
train.loc[:, features] = scaler.transform(train[features])
test.loc[:, features] = scaler.transform(test[features])

model = TorchRegMlp(
    "disease_progression", hidden_sizes=[16, 8], epochs=300,
    validation_strategy="dynamic", stopping_rule="patience", patience=20,
    val_ratio=0.2, random_state=42,
).fit(train)
model.epochs_done_
```




    70




```python
train_eval = model.evaluate(train["disease_progression"], model.predict(train))
test_eval = model.evaluate(test["disease_progression"], model.predict(test))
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
      <th>mse</th>
      <th>smape</th>
      <th>R2</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>train</th>
      <th>0</th>
      <td>3179.780468</td>
      <td>0.327779</td>
      <td>0.483662</td>
    </tr>
    <tr>
      <th>test</th>
      <th>0</th>
      <td>3531.354198</td>
      <td>0.298752</td>
      <td>0.323646</td>
    </tr>
  </tbody>
</table>
</div>




```python
history = pd.DataFrame({"train_loss": model.train_loss_, "val_loss": model.val_loss_})
history.plot(color=["tab:blue", "tab:orange"], xlabel="epoch", ylabel="MSE");
```


    
![png](fig/03-torch-reg-mlp-dynamic-patience/output_3_0.png)
    


## References

- Prechelt, L. (1998). Early Stopping — But When? In *Neural Networks: Tricks of the
  Trade*, LNCS 1524, 55–69. Springer.
- Goodfellow, I., Bengio, Y., and Courville, A. (2016). *Deep Learning.* MIT Press.
