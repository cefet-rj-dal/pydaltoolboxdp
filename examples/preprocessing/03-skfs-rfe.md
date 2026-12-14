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

- Guyon, I., Weston, J., Barnhill, S., and Vapnik, V. (2002). *Gene Selection for Cancer
  Classification using Support Vector Machines.* Machine Learning, 46(1–3), 389–422.
