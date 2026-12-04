# LSTM time-series forecasting — incremental learning

With `incremental=True` (the default), `TsLstm` preserves its recurrent and dense weights
across consecutive `fit()` calls so new time-series windows refine the existing model.
Setting `incremental=False` rebuilds the network from scratch on each `fit()`. This
mirrors `daltoolboxdp` example `23_ts_lstm_incremental.R`.


```python
import numpy as np
import pandas as pd
import pytspredit as ts

from pydaltoolboxdp import TsLstm

windows = ts.ts_data(ts.datasets.tsd()["y"], 6)
sample = ts.ts_sample(windows, test_size=5)
train, test = ts.ts_projection(sample.train), ts.ts_projection(sample.test)

mid = len(train.input) // 2
x_1, y_1 = train.input.iloc[:mid], train.output.iloc[:mid]
x_2, y_2 = train.input.iloc[mid:], train.output.iloc[mid:]
```

## Incremental updates (`incremental=True`)


```python
model_inc = TsLstm(
    ts.TsNormGminmax(), input_size=5, hidden_size=5, sequence_length=5,
    epochs=8, batch_size=8, learning_rate=0.01, random_state=41, incremental=True,
)
model_inc.fit(x_1, y_1)
model_inc.fit(x_2, y_2)
pred_inc = model_inc.predict(test.input.iloc[[0]], steps_ahead=5)
metrics_inc = model_inc.evaluate(test.output.to_numpy().ravel(), pred_inc)["metrics"]
stage2_first_loss_inc = model_inc.train_loss_[0]
```

## Retraining from scratch (`incremental=False`)


```python
model_reset = TsLstm(
    ts.TsNormGminmax(), input_size=5, hidden_size=5, sequence_length=5,
    epochs=8, batch_size=8, learning_rate=0.01, random_state=41, incremental=False,
)
model_reset.fit(x_1, y_1)
model_reset.fit(x_2, y_2)
pred_reset = model_reset.predict(test.input.iloc[[0]], steps_ahead=5)
metrics_reset = model_reset.evaluate(test.output.to_numpy().ravel(), pred_reset)["metrics"]

pd.Series(
    {
        "mse_inc": float(metrics_inc["mse"].iloc[0]),
        "mse_reset": float(metrics_reset["mse"].iloc[0]),
        "stage2_first_loss_inc": stage2_first_loss_inc,
        "stage2_first_loss_reset": model_reset.train_loss_[0],
    }
)
```




    mse_inc                    0.507592
    mse_reset                  0.401309
    stage2_first_loss_inc      0.143761
    stage2_first_loss_reset    0.310956
    dtype: float64




```python
adjusted = model_inc.predict(train.input)
y = np.concatenate([train.output.to_numpy().ravel(), test.output.to_numpy().ravel()])
ts.plot_ts_pred(y=y, yadj=adjusted, ypred=pred_inc)
```




    
![png](fig/08-ts-lstm-incremental/output_6_0.png)
    




    
![png](fig/08-ts-lstm-incremental/output_6_1.png)
    


References: Hochreiter & Schmidhuber (1997); Paszke et al. (2019).
