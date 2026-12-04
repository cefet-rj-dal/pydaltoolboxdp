# Gradient boosting classifier — incremental learning

`SkclaGb` wraps scikit-learn's `GradientBoostingClassifier` with `warm_start=True` when
`incremental=True` (the default). Each subsequent call to `fit()` appends `n_estimators`
new boosting stages onto the existing ensemble instead of discarding previous trees.
Setting `incremental=False` retrains the ensemble from scratch. This mirrors
`daltoolboxdp` example `06_skcla_gb_incremental.R`.


```python
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from pydaltoolboxdp import SkclaGb

iris = load_iris(as_frame=True).frame.rename(columns={"target": "class"})
iris["class"] = iris["class"].map(dict(enumerate(load_iris().target_names)))
train, test = train_test_split(
    iris, test_size=0.25, random_state=7, stratify=iris["class"]
)
train_1, train_2 = train_test_split(
    train, test_size=0.5, random_state=11, stratify=train["class"]
)
levels = list(load_iris().target_names)
```

## Incremental boosting (`incremental=True`)


```python
model_inc = SkclaGb(
    "class", levels, n_estimators=40, learning_rate=0.05,
    max_depth=2, random_state=11, incremental=True,
)
model_inc.fit(train_1)
trees_after_1 = len(model_inc.model.estimators_)
acc_1 = float(model_inc.evaluate(test["class"], model_inc.predict(test))["metrics"]["accuracy"].iloc[0])

model_inc.fit(train_2)
trees_after_2 = len(model_inc.model.estimators_)
acc_2 = float(model_inc.evaluate(test["class"], model_inc.predict(test))["metrics"]["accuracy"].iloc[0])
```

## Retraining from scratch (`incremental=False`)


```python
model_reset = SkclaGb(
    "class", levels, n_estimators=40, learning_rate=0.05,
    max_depth=2, random_state=11, incremental=False,
)
model_reset.fit(train_1)
model_reset.fit(train_2)
trees_reset = len(model_reset.model.estimators_)
acc_reset = float(model_reset.evaluate(test["class"], model_reset.predict(test))["metrics"]["accuracy"].iloc[0])

pd.Series(
    {
        "trees_after_batch_1": trees_after_1,
        "trees_after_batch_2_inc": trees_after_2,
        "trees_after_batch_2_reset": trees_reset,
        "accuracy_after_batch_1": acc_1,
        "accuracy_after_batch_2_inc": acc_2,
        "accuracy_after_batch_2_reset": acc_reset,
    }
)
```




    trees_after_batch_1             40.000000
    trees_after_batch_2_inc         80.000000
    trees_after_batch_2_reset       40.000000
    accuracy_after_batch_1           0.973684
    accuracy_after_batch_2_inc       0.947368
    accuracy_after_batch_2_reset     0.947368
    dtype: float64



## References

- Friedman, J. H. (2001). *Greedy Function Approximation: A Gradient Boosting
  Machine.* Annals of Statistics, 29(5), 1189–1232.
