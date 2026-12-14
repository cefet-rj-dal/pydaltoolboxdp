# SelectKBest feature selection

`SkfsKbest` scores each numeric predictor independently against the target attribute and
keeps the top `k` features. This is the Python counterpart of `daltoolboxdp::skfs_kbest()`.

```python
import pydaltoolbox as dal
from pydaltoolboxdp import SkfsKbest

iris = dal.datasets.iris()
fs = SkfsKbest("Species", k=2, score_func="f_classif").fit(iris)
fs.features
fs.transform(iris).head()
```

## References

- Guyon, I., and Elisseeff, A. (2003). *An Introduction to Variable and Feature
  Selection.* Journal of Machine Learning Research, 3, 1157–1182.
