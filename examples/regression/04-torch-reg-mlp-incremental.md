# PyTorch MLP regressor — incremental learning

With `incremental=True` (the default), calling `fit()` again on a fitted `TorchRegMlp`
continues training from the existing weights. Setting `incremental=False` resets the
network parameters before training on the new batch. This mirrors `daltoolboxdp`
example `04_torch_reg_mlp_incremental.R`.


```python
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from pydaltoolboxdp import TorchRegMlp

data = load_diabetes(as_frame=True).frame.rename(
    columns={"target": "disease_progression"}
)
train, test = train_test_split(data, test_size=0.25, random_state=7)
train_1, train_2 = train_test_split(train, test_size=0.5, random_state=11)

features = [column for column in data.columns if column != "disease_progression"]
scaler = StandardScaler().fit(train[features])
for frame in (train_1, train_2, test):
    frame.loc[:, features] = scaler.transform(frame[features])
```

## Incremental training (`incremental=True`)


```python
model_inc = TorchRegMlp(
    "disease_progression", hidden_sizes=[16, 8], dropout=0.0,
    normalization="layer", epochs=30, batch_size=32, learning_rate=0.05,
    random_state=17, incremental=True,
)
model_inc.fit(train_1)
mse_1 = float(model_inc.evaluate(test["disease_progression"], model_inc.predict(test))["metrics"]["mse"].iloc[0])

model_inc.fit(train_2)
mse_2 = float(model_inc.evaluate(test["disease_progression"], model_inc.predict(test))["metrics"]["mse"].iloc[0])
stage2_first_loss_inc = model_inc.train_loss_[0]
```

## Resetting between calls (`incremental=False`)


```python
model_reset = TorchRegMlp(
    "disease_progression", hidden_sizes=[16, 8], dropout=0.0,
    normalization="layer", epochs=30, batch_size=32, learning_rate=0.05,
    random_state=17, incremental=False,
)
model_reset.fit(train_1)
model_reset.fit(train_2)
mse_reset = float(model_reset.evaluate(test["disease_progression"], model_reset.predict(test))["metrics"]["mse"].iloc[0])

pd.Series(
    {
        "mse_after_batch_1": mse_1,
        "mse_after_batch_2_inc": mse_2,
        "mse_after_batch_2_reset": mse_reset,
        "stage2_first_loss_inc": stage2_first_loss_inc,
        "stage2_first_loss_reset": model_reset.train_loss_[0],
    }
)
```




    mse_after_batch_1           3673.298514
    mse_after_batch_2_inc       4229.794965
    mse_after_batch_2_reset     4094.643586
    stage2_first_loss_inc       3783.120361
    stage2_first_loss_reset    31592.238281
    dtype: float64



## References

- Goodfellow, I., Bengio, Y., and Courville, A. (2016). *Deep Learning.* MIT Press.
- Paszke, A., et al. (2019). *PyTorch: An Imperative Style, High-Performance Deep
  Learning Library.* NeurIPS 32.
