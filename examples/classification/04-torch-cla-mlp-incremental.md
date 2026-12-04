# PyTorch MLP classifier — incremental learning

By default (`incremental=True`), `TorchClaMlp` keeps its learned weights across repeated
calls to `fit()`, enabling sequential or streaming updates. Passing `incremental=False`
reinitializes the neural network from scratch on each `fit()`. This mirrors
`daltoolboxdp` example `09_torch_cla_mlp_incremental.R`.


```python
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from pydaltoolboxdp import TorchClaMlp

iris = load_iris(as_frame=True).frame.rename(columns={"target": "class"})
iris["class"] = iris["class"].map(dict(enumerate(load_iris().target_names)))
train, test = train_test_split(
    iris, test_size=0.25, random_state=7, stratify=iris["class"]
)
train_1, train_2 = train_test_split(
    train, test_size=0.5, random_state=11, stratify=train["class"]
)

features = [column for column in iris.columns if column != "class"]
scaler = StandardScaler().fit(train[features])
for frame in (train_1, train_2, test):
    frame.loc[:, features] = scaler.transform(frame[features])

levels = list(load_iris().target_names)
```

## Incremental updates (`incremental=True`)


```python
model_inc = TorchClaMlp(
    "class", levels, input_size=4, hidden_sizes=[16, 8], dropout=0.0,
    normalization="layer", epochs=25, batch_size=16, learning_rate=0.01,
    random_state=13, incremental=True,
)
model_inc.fit(train_1)
acc_1 = float(model_inc.evaluate(test["class"], model_inc.predict(test))["metrics"]["accuracy"].iloc[0])
loss_1 = model_inc.train_loss_[-1]

model_inc.fit(train_2)
acc_2 = float(model_inc.evaluate(test["class"], model_inc.predict(test))["metrics"]["accuracy"].iloc[0])
stage2_first_loss_inc = model_inc.train_loss_[0]
```

## Resetting between calls (`incremental=False`)


```python
model_reset = TorchClaMlp(
    "class", levels, input_size=4, hidden_sizes=[16, 8], dropout=0.0,
    normalization="layer", epochs=25, batch_size=16, learning_rate=0.01,
    random_state=13, incremental=False,
)
model_reset.fit(train_1)
model_reset.fit(train_2)
acc_reset = float(model_reset.evaluate(test["class"], model_reset.predict(test))["metrics"]["accuracy"].iloc[0])

pd.Series(
    {
        "accuracy_after_batch_1": acc_1,
        "accuracy_after_batch_2_inc": acc_2,
        "accuracy_after_batch_2_reset": acc_reset,
        "stage1_final_loss": loss_1,
        "stage2_first_loss_inc": stage2_first_loss_inc,
        "stage2_first_loss_reset": model_reset.train_loss_[0],
    }
)
```




    accuracy_after_batch_1          0.947368
    accuracy_after_batch_2_inc      0.973684
    accuracy_after_batch_2_reset    0.973684
    stage1_final_loss               0.011992
    stage2_first_loss_inc           0.217881
    stage2_first_loss_reset         1.114727
    dtype: float64



## References

- Goodfellow, I., Bengio, Y., and Courville, A. (2016). *Deep Learning.* MIT Press.
- Paszke, A., et al. (2019). *PyTorch: An Imperative Style, High-Performance Deep
  Learning Library.* NeurIPS 32.
