# Spectral clustering

`SkcluSpectral` constructs an affinity graph, embeds observations using the leading
eigenvectors of its normalized Laplacian, and partitions the embedding into `n_clusters`
groups. This is the Python counterpart of `daltoolboxdp::skclu_spectral()`.


```python
import pandas as pd

import pydaltoolbox as dal
from pydaltoolboxdp import SkcluSpectral

iris = dal.datasets.iris()
x = iris.drop(columns="Species")
ref = iris["Species"]

model = SkcluSpectral(n_clusters=3, affinity="rbf", gamma=1.0, random_state=42).fit(x)
clu = model.cluster(x)
pd.Series(clu).value_counts().sort_index()
model.evaluate(clu, ref)["metrics"]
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
      <th>metric</th>
      <th>value</th>
      <th>goal</th>
      <th>type</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>wcss</td>
      <td>79.541505</td>
      <td>minimize</td>
      <td>internal</td>
    </tr>
    <tr>
      <th>1</th>
      <td>entropy</td>
      <td>0.337718</td>
      <td>minimize</td>
      <td>external</td>
    </tr>
    <tr>
      <th>2</th>
      <td>purity</td>
      <td>0.900000</td>
      <td>maximize</td>
      <td>external</td>
    </tr>
    <tr>
      <th>3</th>
      <td>adjusted_rand_index</td>
      <td>0.745504</td>
      <td>maximize</td>
      <td>external</td>
    </tr>
  </tbody>
</table>
</div>



## References

- Ng, A. Y., Jordan, M. I., and Weiss, Y. (2001). *On Spectral Clustering: Analysis and
  an Algorithm.* NeurIPS 2001, 849–856.
- Von Luxburg, U. (2007). *A Tutorial on Spectral Clustering.* Statistics and Computing,
  17(4), 395–416.
