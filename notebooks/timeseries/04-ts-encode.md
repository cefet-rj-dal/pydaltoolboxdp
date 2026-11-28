# Encoding time-series windows

A sliding window turns a series into `p` lagged attributes; `AutoencE` compresses each
window into `k < p` latent attributes. A synthetic outlier is injected to show how an
atypical window is represented. This mirrors `daltoolboxdp` example `01_ts_encode.R`.

```python
import pandas as pd
import pytspredit as ts

from pydaltoolboxdp import AutoencE

tsd = ts.datasets.tsd()
tsd.loc[38, "y"] = tsd.loc[38, "y"] * 6  # R index 39: synthetic outlier
windows = ts.ts_data(tsd["y"], sw=5)
ts.plot_ts(x=tsd["x"], y=tsd["y"])
```

```python
sample = ts.ts_sample(windows, test_size=5)
train, test = sample.train, sample.test

model = AutoencE(input_size=5, encoding_size=3, random_state=42).fit(train)
pd.DataFrame(model.transform(train), columns=["z1", "z2", "z3"]).head()
```

```python
pd.DataFrame(model.transform(test), columns=["z1", "z2", "z3"])
```

## References

- Hinton, G. E., and Salakhutdinov, R. R. (2006). *Reducing the Dimensionality of Data
  with Neural Networks.* Science, 313(5786), 504–507.
