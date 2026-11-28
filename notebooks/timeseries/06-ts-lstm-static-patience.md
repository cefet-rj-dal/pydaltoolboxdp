# LSTM forecasting — static validation with patience

`TsLstm` reshapes 9 lags into a sequence of 3 steps × 3 features, keeps the last
`val_ratio` of the training windows as fixed validation, and stops after `patience`
epochs without improvement. This mirrors `daltoolboxdp` example
`21_ts_lstm_static_patience.R`.

```python
import numpy as np
import pandas as pd
import pytspredit as ts

from pydaltoolboxdp import TsLstm

tsd = ts.datasets.tsd()
windows = ts.ts_data(tsd["y"], 10)
sample = ts.ts_sample(windows, test_size=5)
train, test = ts.ts_projection(sample.train), ts.ts_projection(sample.test)

model = TsLstm(
    ts.TsNormGminmax(), input_size=9, sequence_length=3, hidden_size=16, epochs=300,
    validation_strategy="static", stopping_rule="patience", patience=20,
    random_state=42,
).fit(train.input, train.output)
model.epochs_done
```

```python
adjusted = model.predict(train.input)
prediction = model.predict(test.input, steps_ahead=1)
output = test.output.to_numpy().ravel()
model.evaluate(output, prediction)["metrics"]
```

```python
y = np.concatenate([train.output.to_numpy().ravel(), output])
ts.plot_ts_pred(y=y, yadj=adjusted, ypred=prediction)
```

```python
history = pd.DataFrame({"train_loss": model.train_loss_hist, "val_loss": model.val_loss_hist})
history.plot(color=["tab:blue", "tab:orange"], xlabel="epoch", ylabel="MSE");
```

## References

- Hochreiter, S., and Schmidhuber, J. (1997). Long Short-Term Memory. *Neural
  Computation*, 9(8), 1735–1780.
- Prechelt, L. (1998). Early Stopping — But When? In *Neural Networks: Tricks of the
  Trade*, LNCS 1524, 55–69. Springer.
