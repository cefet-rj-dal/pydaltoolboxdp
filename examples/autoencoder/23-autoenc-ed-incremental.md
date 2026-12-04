# Dense autoencoder — incremental learning

By default (`incremental=True`), repeated calls to `fit()` on `AutoencEd` preserve the
learned network weights and continue optimization from the current state. Setting
`incremental=False` reinitializes the network from scratch on every `fit()`. This mirrors
`daltoolboxdp` example `23_autoenc_ed_incremental.R`.

## Data and sequential batches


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

mid = len(train) // 2
train_batch_1 = train.iloc[:mid]
train_batch_2 = train.iloc[mid:]
```

## Incremental training (`incremental=True`)


```python
model_inc = AutoencEd(
    input_size=5,
    encoding_size=3,
    epochs=20,
    batch_size=8,
    learning_rate=0.01,
    random_state=42,
    incremental=True,
)
model_inc.fit(train_batch_1)
loss_stage_1 = list(model_inc.train_loss_)
mse_after_batch_1 = float(np.mean((test.to_numpy() - model_inc.transform(test)) ** 2))

model_inc.fit(train_batch_2)
loss_stage_2 = list(model_inc.train_loss_)
mse_after_batch_2 = float(np.mean((test.to_numpy() - model_inc.transform(test)) ** 2))

pd.Series(
    {"mse_after_batch_1": mse_after_batch_1, "mse_after_batch_2": mse_after_batch_2}
)
```




    mse_after_batch_1    0.005520
    mse_after_batch_2    0.026414
    dtype: float64




```python
loss_curve = pd.DataFrame(
    {
        "epoch": range(1, len(loss_stage_1) + len(loss_stage_2) + 1),
        "train_loss": loss_stage_1 + loss_stage_2,
    }
).set_index("epoch")
loss_curve.plot(xlabel="cumulative epoch", ylabel="MSE", legend=False);
```


    
![png](fig/23-autoenc-ed-incremental/output_4_0.png)
    


## Training from scratch (`incremental=False`)


```python
model_reset = AutoencEd(
    input_size=5,
    encoding_size=3,
    epochs=20,
    batch_size=8,
    learning_rate=0.01,
    random_state=42,
    incremental=False,
)
model_reset.fit(train_batch_1)
model_reset.fit(train_batch_2)
mse_reset = float(np.mean((test.to_numpy() - model_reset.transform(test)) ** 2))

pd.Series(
    {
        "incremental_mse": mse_after_batch_2,
        "reset_mse": mse_reset,
        "stage2_first_loss_inc": loss_stage_2[0],
        "stage2_first_loss_reset": model_reset.train_loss_[0],
    }
)
```




    incremental_mse            0.026414
    reset_mse                  0.018322
    stage2_first_loss_inc      0.080871
    stage2_first_loss_reset    0.126392
    dtype: float64



Notice that `stage2_first_loss_inc` starts much lower than `stage2_first_loss_reset`
because the incremental model continues from the weights learned on the first batch.

## References

- Hinton, G. E., and Salakhutdinov, R. R. (2006). *Reducing the Dimensionality of Data
  with Neural Networks.* Science, 313(5786), 504–507.
- Paszke, A., et al. (2019). *PyTorch: An Imperative Style, High-Performance Deep
  Learning Library.* NeurIPS 32.
