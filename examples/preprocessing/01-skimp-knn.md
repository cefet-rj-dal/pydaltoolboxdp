# KNN imputation

`SkimpKnn` imputes missing numeric values from the `n_neighbors` closest training
observations under the NaN-aware Euclidean metric. This is the Python counterpart of
`daltoolboxdp::skimp_knn()`.


```python
import numpy as np

import pydaltoolbox as dal
from pydaltoolboxdp import SkimpKnn

iris_na = dal.datasets.iris().copy()
iris_na.loc[[1, 10, 25], "sepal_length"] = np.nan
iris_na.loc[[5, 20], "petal_width"] = np.nan

imp = SkimpKnn(n_neighbors=5, weights="uniform").fit(iris_na)
out = imp.transform(iris_na)
out.isna().sum()
```




    sepal_length    0
    sepal_width     0
    petal_length    0
    petal_width     0
    Species         0
    dtype: int64



## References

- Troyanskaya, O., et al. (2001). *Missing value estimation methods for DNA microarrays.*
  Bioinformatics, 17(6), 520–525.
