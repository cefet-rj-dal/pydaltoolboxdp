# PyTorch MLP regressor — static validation with patience

`TorchRegMlp` holds out the last `val_ratio` of the training rows as a fixed validation
set and stops after `patience` epochs without improvement, restoring the best weights.
This mirrors `daltoolboxdp` example `02_torch_reg_mlp_static_patience.R` (the R example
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
    validation_strategy="static", stopping_rule="patience", patience=20,
    val_ratio=0.2, random_state=42,
).fit(train)
model.epochs_done_
```

```python
train_eval = model.evaluate(train["disease_progression"], model.predict(train))
test_eval = model.evaluate(test["disease_progression"], model.predict(test))
pd.concat({"train": train_eval["metrics"], "test": test_eval["metrics"]})
```

```python
history = pd.DataFrame({"train_loss": model.train_loss_, "val_loss": model.val_loss_})
history.plot(color=["tab:blue", "tab:orange"], xlabel="epoch", ylabel="MSE");
```

## References

- Prechelt, L. (1998). Early Stopping — But When? In *Neural Networks: Tricks of the
  Trade*, LNCS 1524, 55–69. Springer.
- Goodfellow, I., Bengio, Y., and Courville, A. (2016). *Deep Learning.* MIT Press.
