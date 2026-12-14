# Model-based feature selection (SelectFromModel)

`SkfsModel` selects predictors whose importance or coefficient magnitude in a supervised
estimator meets `threshold` (optionally capped at `max_features`). This is the Python
counterpart of `daltoolboxdp::skfs_model()`.

```python
import pydaltoolbox as dal
from pydaltoolboxdp import SkfsModel

iris = dal.datasets.iris()
fs = SkfsModel("Species", max_features=2, estimator="random_forest", random_state=42).fit(iris)
fs.features
fs.transform(iris).head()
```

## References

- Tibshirani, R. (1996). *Regression Shrinkage and Selection via the Lasso.* Journal of
  the Royal Statistical Society: Series B, 58(1), 267–288.
- Breiman, L. (2001). *Random Forests.* Machine Learning, 45(1), 5–32.
