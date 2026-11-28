---
jupyter:
  jupytext:
    text_representation:
      extension: .md
      format_name: markdown
  kernelspec:
    display_name: Python 3
    language: python
    name: python3
---

# Dense autoencoder — dynamic validation with patience

With `validation_strategy="dynamic"` the training windows are reshuffled into new
train/validation partitions every `reshuffle_freq` epochs, so the stopping signal is not
tied to a single held-out block. Patience-based stopping and best-weight restoration work
as in the static case. This mirrors `daltoolboxdp` example
`22_autoenc_ed_dynamic_patience.R`.

## Data and preprocessing

```python
import numpy as np
import pandas as pd
import pytspredit as ts

from pydaltoolboxdp import AutoencEd

windows = ts.ts_data(ts.datasets.tsd()["y"], sw=5)
preprocess = ts.TsNormGminmax().fit(windows)
windows = preprocess.transform(windows)
sample = ts.ts_sample(windows, test_size=10)
train, test = sample.train, sample.test
```

## Fit with dynamic validation and patience-based early stopping

```python
model = AutoencEd(
    input_size=5,
    encoding_size=3,
    epochs=300,
    validation_strategy="dynamic",
    stopping_rule="patience",
    patience=20,
    val_ratio=0.2,
    random_state=42,
).fit(train)

model.epochs_done_
```

```python
history = pd.DataFrame({"train_loss": model.train_loss_, "val_loss": model.val_loss_})
history.plot(color=["tab:blue", "tab:orange"], xlabel="epoch", ylabel="MSE");
```

## Reconstruct unseen windows

```python
reconstructed = pd.DataFrame(model.transform(test), columns=test.columns, index=test.index)
r2 = {c: np.corrcoef(test[c], reconstructed[c])[0, 1] ** 2 for c in test.columns}
mape = (abs(reconstructed - test) / test).mean()
scores = pd.DataFrame({"R2": pd.Series(r2), "MAPE": mape})
scores.loc["mean"] = scores.mean()
scores
```

## References

- Prechelt, L. (1998). Early Stopping — But When? In *Neural Networks: Tricks of the
  Trade*, LNCS 1524, 55–69. Springer.
- Hinton, G. E., and Salakhutdinov, R. R. (2006). *Reducing the Dimensionality of Data
  with Neural Networks.* Science, 313(5786), 504–507.
