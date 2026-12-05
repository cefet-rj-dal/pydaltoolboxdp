# TranAD Transformer anomaly detection

`HanTranAd` applies focus-score conditioned two-phase Transformer reconstruction
(Tuli et al., 2022) on top of the `pyharbinger.Harbinger` anomaly-detection pipeline.


```python
from pyharbinger import datasets
from pydaltoolboxdp import HanTranAd

dataset = datasets.examples_anomalies()["simple"]
serie = dataset["serie"]
event = dataset["event"]

detector = HanTranAd(
    input_size=6,
    d_model=16,
    nhead=2,
    num_layers=1,
    dim_feedforward=32,
    epochs=10,
    batch_size=8,
    learning_rate=0.01,
    random_state=42,
).fit(serie)

detection = detector.detect(serie)
metrics = detector.evaluate(detection, event)
print("detected:", detection.index[detection["event"]].tolist())
print("metrics:", metrics)
```

    detected: [49]
    metrics: {'TP': 1, 'FP': 0, 'FN': 0, 'TN': 100, 'confMatrix':                  event_TRUE  event_FALSE
    detection_TRUE            1            0
    detection_FALSE           0          100, 'accuracy': 1.0, 'sensitivity': 1.0, 'specificity': 1.0, 'prevalence': 0.009900990099009901, 'PPV': 1.0, 'NPV': 1.0, 'detection_rate': 0.009900990099009901, 'detection_prevalence': 0.009900990099009901, 'balanced_accuracy': 1.0, 'precision': 1.0, 'recall': 1.0, 'F1': 1.0}
    

## References

- Tuli, S., Casale, G., & Jennings, N. R. (2022). *TranAD: Deep Transformer Networks
  for Anomaly Detection in Multivariate Time Series Data.* PVLDB, 15(6), 1201–1214.
- Vaswani, A., et al. (2017). *Attention Is All You Need.* NeurIPS 2017, 30.
