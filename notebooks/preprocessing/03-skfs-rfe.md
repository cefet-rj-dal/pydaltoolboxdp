# Recursive feature elimination (RFE)

`SkfsRfe` recursively fits a supervised estimator and prunes the weakest features until
`n_features_to_select` remain. This is the Python counterpart of `daltoolboxdp::skfs_rfe()`.

```python
import pydaltoolbox as dal
from pydaltoolboxdp import SkfsRfe

iris = dal.datasets.iris()
fs = SkfsRfe("Species", n_features_to_select=2, estimator="random_forest", random_state=42).fit(iris)
fs.features
fs.transform(iris).head()
```

## References

- Guyon, I., Weston, J., Barnhill, S., and Vapnik, V. (2002). *Gene Selection for Cancer
  Classification using Support Vector Machines.* Machine Learning, 46(1–3), 389–422.
