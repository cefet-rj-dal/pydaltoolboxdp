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

- Guyon, I., and Elisseeff, A. (2003). *An Introduction to Variable and Feature
  Selection.* Journal of Machine Learning Research, 3, 1157–1182.
