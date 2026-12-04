# GRU time-series forecasting

`TsGru` processes a lag window as a sequence using a Gated Recurrent Unit (GRU) backbone — a lighter recurrent alternative to `TsLstm` — and forecasts through its final recurrent state.

```python
import numpy as np
import pytspredit as ts
from pydaltoolboxdp import TsGru

windows = ts.ts_data(ts.datasets.tsd()["y"], 6)
sample = ts.ts_sample(windows, test_size=5)
train, test = ts.ts_projection(sample.train), ts.ts_projection(sample.test)
model = TsGru(
    ts.TsNormGminmax(), input_size=5, hidden_size=5, sequence_length=5,
    epochs=8, batch_size=8, learning_rate=0.01, random_state=41,
).fit(train.input, train.output)
prediction = model.predict(test.input.iloc[[0]], steps_ahead=5)
model.evaluate(test.output.to_numpy().ravel(), prediction)["metrics"]
```

```python
adjusted = model.predict(train.input)
y = np.concatenate([train.output.to_numpy().ravel(), test.output.to_numpy().ravel()])
ts.plot_ts_pred(y=y, yadj=adjusted, ypred=prediction)
```

References: Cho et al. (2014); Chung et al. (2014); Paszke et al. (2019).
