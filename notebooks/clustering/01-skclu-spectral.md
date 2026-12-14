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

## References

- Ng, A. Y., Jordan, M. I., and Weiss, Y. (2001). *On Spectral Clustering: Analysis and
  an Algorithm.* NeurIPS 2001, 849–856.
- Von Luxburg, U. (2007). *A Tutorial on Spectral Clustering.* Statistics and Computing,
  17(4), 395–416.
