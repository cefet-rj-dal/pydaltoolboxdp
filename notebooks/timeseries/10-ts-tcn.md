# TCN time-series forecasting

`TsTcn` applies causal dilated 1D residual convolutions over lag windows, expanding the receptive field exponentially across layers without future leakage.

```python
import numpy as np
import pytspredit as ts
from pydaltoolboxdp import TsTcn

windows = ts.ts_data(ts.datasets.tsd()["y"], 6)
sample = ts.ts_sample(windows, test_size=5)
train, test = ts.ts_projection(sample.train), ts.ts_projection(sample.test)
model = TsTcn(
    ts.TsNormGminmax(), input_size=5, num_channels=[8, 8], kernel_size=2,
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

References: Bai, Kolter, & Koltun (2018); Paszke et al. (2019).
