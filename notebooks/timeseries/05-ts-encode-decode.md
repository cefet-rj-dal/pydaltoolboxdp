# Encoding and decoding time-series windows

`AutoencEd` maps each `p`-lag window through a `k`-dimensional bottleneck back to `p`
attributes. Windows that contain an atypical value tend to be reconstructed worse, which
is the basis of reconstruction-based anomaly detection (`HanAutoencoder`). This mirrors
`daltoolboxdp` example `02_ts_encode-decode.R`.

```python
import pandas as pd
import pytspredit as ts

from pydaltoolboxdp import AutoencEd

tsd = ts.datasets.tsd()
tsd.loc[38, "y"] = tsd.loc[38, "y"] * 6  # R index 39: synthetic outlier
windows = ts.ts_data(tsd["y"], sw=5)
ts.plot_ts(x=tsd["x"], y=tsd["y"])
```

```python
sample = ts.ts_sample(windows, test_size=5)
train, test = sample.train, sample.test

model = AutoencEd(input_size=5, encoding_size=3, random_state=42).fit(train)
pd.DataFrame(model.transform(train), columns=train.columns).head()
```

```python
reconstructed = pd.DataFrame(model.transform(test), columns=test.columns, index=test.index)
reconstructed
```

```python
((test - reconstructed) ** 2).mean(axis=1).rename("window MSE")
```

## References

- Hinton, G. E., and Salakhutdinov, R. R. (2006). *Reducing the Dimensionality of Data
  with Neural Networks.* Science, 313(5786), 504–507.
