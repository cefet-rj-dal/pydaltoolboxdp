# N-BEATS time-series forecasting

`TsNbeats` uses doubly-residual stacks of backcast/forecast blocks, supporting both generic stacks and interpretable trend/seasonality basis expansions.

```python
import numpy as np
import pytspredit as ts
from pydaltoolboxdp import TsNbeats

windows = ts.ts_data(ts.datasets.tsd()["y"], 6)
sample = ts.ts_sample(windows, test_size=5)
train, test = ts.ts_projection(sample.train), ts.ts_projection(sample.test)
model = TsNbeats(
    ts.TsNormGminmax(), input_size=5, stack_types=("trend", "seasonality"),
    num_blocks=2, num_layers=2, hidden_size=16,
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

References: Oreshkin et al. (2020); Paszke et al. (2019).
