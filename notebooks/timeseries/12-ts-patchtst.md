# PatchTST time-series forecasting

`TsPatchTst` segments lag windows into temporal patches and encodes each channel independently through a shared Transformer encoder backbone.

```python
import numpy as np
import pytspredit as ts
from pydaltoolboxdp import TsPatchTst

windows = ts.ts_data(ts.datasets.tsd()["y"], 6)
sample = ts.ts_sample(windows, test_size=5)
train, test = ts.ts_projection(sample.train), ts.ts_projection(sample.test)
model = TsPatchTst(
    ts.TsNormGminmax(), input_size=5, patch_len=2, stride=1,
    d_model=16, nhead=2, num_layers=2, dim_feedforward=32,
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

References: Nie et al. (2023); Vaswani et al. (2017); Paszke et al. (2019).
