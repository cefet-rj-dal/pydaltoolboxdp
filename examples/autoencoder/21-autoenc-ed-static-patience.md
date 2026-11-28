# Dense autoencoder — static validation with patience

`AutoencEd` can reserve the last fraction of the training windows as a fixed (static)
validation set and stop when the validation loss fails to improve for `patience` epochs.
The best weights observed on validation are restored at the end. This mirrors
`daltoolboxdp` example `21_autoenc_ed_static_patience.R`.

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

## Fit with static validation and patience-based early stopping


```python
model = AutoencEd(
    input_size=5,
    encoding_size=3,
    epochs=300,
    validation_strategy="static",
    stopping_rule="patience",
    patience=20,
    val_ratio=0.2,
    random_state=42,
).fit(train)

model.epochs_done_
```




    111



The effective training duration is usually much shorter than the 300-epoch budget.


```python
history = pd.DataFrame({"train_loss": model.train_loss_, "val_loss": model.val_loss_})
history.plot(color=["tab:blue", "tab:orange"], xlabel="epoch", ylabel="MSE");
```


    
![png](fig/21-autoenc-ed-static-patience/output_5_0.png)
    


## Reconstruct unseen windows


```python
reconstructed = pd.DataFrame(model.transform(test), columns=test.columns, index=test.index)
r2 = {c: np.corrcoef(test[c], reconstructed[c])[0, 1] ** 2 for c in test.columns}
mape = (abs(reconstructed - test) / test).mean()
scores = pd.DataFrame({"R2": pd.Series(r2), "MAPE": mape})
scores.loc["mean"] = scores.mean()
scores
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>R2</th>
      <th>MAPE</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>t4</th>
      <td>0.999412</td>
      <td>0.003836</td>
    </tr>
    <tr>
      <th>t3</th>
      <td>0.999785</td>
      <td>0.002122</td>
    </tr>
    <tr>
      <th>t2</th>
      <td>0.999861</td>
      <td>0.004392</td>
    </tr>
    <tr>
      <th>t1</th>
      <td>0.999983</td>
      <td>0.001372</td>
    </tr>
    <tr>
      <th>t0</th>
      <td>0.999862</td>
      <td>0.004817</td>
    </tr>
    <tr>
      <th>mean</th>
      <td>0.999781</td>
      <td>0.003308</td>
    </tr>
  </tbody>
</table>
</div>



## References

- Prechelt, L. (1998). Early Stopping — But When? In *Neural Networks: Tricks of the
  Trade*, LNCS 1524, 55–69. Springer.
- Hinton, G. E., and Salakhutdinov, R. R. (2006). *Reducing the Dimensionality of Data
  with Neural Networks.* Science, 313(5786), 504–507.
