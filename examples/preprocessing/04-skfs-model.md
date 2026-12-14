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
      <th>petal_length</th>
      <th>petal_width</th>
      <th>Species</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1.4</td>
      <td>0.2</td>
      <td>setosa</td>
    </tr>
    <tr>
      <th>1</th>
      <td>1.4</td>
      <td>0.2</td>
      <td>setosa</td>
    </tr>
    <tr>
      <th>2</th>
      <td>1.3</td>
      <td>0.2</td>
      <td>setosa</td>
    </tr>
    <tr>
      <th>3</th>
      <td>1.5</td>
      <td>0.2</td>
      <td>setosa</td>
    </tr>
    <tr>
      <th>4</th>
      <td>1.4</td>
      <td>0.2</td>
      <td>setosa</td>
    </tr>
  </tbody>
</table>
</div>



## References

- Tibshirani, R. (1996). *Regression Shrinkage and Selection via the Lasso.* Journal of
  the Royal Statistical Society: Series B, 58(1), 267–288.
- Breiman, L. (2001). *Random Forests.* Machine Learning, 45(1), 5–32.
