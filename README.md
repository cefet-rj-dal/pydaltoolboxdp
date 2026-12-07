# <img src='https://raw.githubusercontent.com/cefet-rj-dal/daltoolboxdp/master/inst/logo.png' alt='DAL Toolbox Deep ++ logo' align='centre' height='150' width='139'/> pydaltoolboxdp

[![PyPI version](https://img.shields.io/pypi/v/pydaltoolboxdp.svg)](https://pypi.org/project/pydaltoolboxdp/)
[![PyPI Downloads](https://img.shields.io/pypi/dm/pydaltoolboxdp)](https://pypi.org/project/pydaltoolboxdp/)
[![Python versions](https://img.shields.io/pypi/pyversions/pydaltoolboxdp.svg)](https://pypi.org/project/pydaltoolboxdp/)
[![GitHub Stars](https://img.shields.io/github/stars/cefet-rj-dal/pydaltoolboxdp?logo=Github)](https://github.com/cefet-rj-dal/pydaltoolboxdp)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/cefet-rj-dal/pydaltoolboxdp/blob/main/LICENSE)

Python implementation of the DAL ecosystem's **Deep ++** layer — deep-learning and advanced
models that extend the Experiment Line contracts of
**[pydaltoolbox](https://github.com/cefet-rj-dal/pydaltoolbox)**,
**[pytspredit](https://github.com/cefet-rj-dal/pytspredit)**, and
**[pyharbinger](https://github.com/cefet-rj-dal/pyharbinger)**.

The sibling R package, [daltoolboxdp](https://github.com/cefet-rj-dal/daltoolboxdp), is a
thin `reticulate` interface over these classes — the Python implementations live here once
and are shared across both ecosystems.

## Installation

```bash
pip install pydaltoolboxdp
```

PyTorch is a core dependency. Models run on CPU by default, with optional GPU (CUDA)
acceleration when available.

## Quickstart

```python
import pydaltoolbox as dal
from pydaltoolboxdp import AutoencEd

iris = dal.datasets.iris()
x = iris.drop(columns="Species")

model = AutoencEd(input_size=4, encoding_size=2, epochs=20, random_state=42).fit(x)
reconstructed = model.transform(x)
print(reconstructed.head())
```

## What's included

Every class specializes the Experiment Line contracts from `pydaltoolbox`, `pytspredit`, or
`pyharbinger`, so training, transformation, forecasting, event detection, and evaluation
follow the same unified interface.

| Group | Classes |
|---|---|
| **Dense & Denoising Autoencoders** | `AutoencE`, `AutoencEd`, `AutoencDenoiseE`, `AutoencDenoiseEd` |
| **Convolutional & Recurrent Autoencoders** | `AutoencConvE`, `AutoencConvEd`, `AutoencLstmE`, `AutoencLstmEd` |
| **Stacked, Variational & Adversarial Autoencoders** | `AutoencStackedE`, `AutoencStackedEd`, `AutoencVariationalE`, `AutoencVariationalEd`, `AutoencAdvE`, `AutoencAdvEd` |
| **Tabular Classification & Regression** | `SkclaGb`, `TorchClaMlp`, `TorchRegMlp`, `TorchTabResnet`, `TorchTabFtTransformer` |
| **Deep Time Series Forecasting** | `TorchTsMlp`, `TsConv1D`, `TsGru`, `TsLstm`, `TsNbeats`, `TsPatchTst`, `TsTcn` |
| **Deep Event Detection** | `HanAutoencoder` (reconstruction-based anomaly detection), `HanTranAd` (focus-conditioned Transformer anomaly detection), `HcpWaypoint` (adaptive autoencoder/CUSUM change-point detection) |

## Guided Tutorial Track

If you are new to `pydaltoolboxdp`, start with the
[GitHub examples index](https://github.com/cefet-rj-dal/pydaltoolboxdp/blob/main/examples/README.md)
and follow the environment and autoencoder entry points:

- [GPU and environment](https://github.com/cefet-rj-dal/pydaltoolboxdp/blob/main/examples/gpu/README.md) — CPU defaults, optional CUDA acceleration, and the R/Python `reticulate` boundary.
- [Autoencoders](https://github.com/cefet-rj-dal/pydaltoolboxdp/blob/main/examples/autoencoder/README.md) — progressive walkthrough of all seven encoder and encoder-decoder families plus early stopping.

## Thematic Example Collections

Jump directly to any thematic example collection on GitHub:

- [GPU and environment](https://github.com/cefet-rj-dal/pydaltoolboxdp/blob/main/examples/gpu/README.md) — CPU defaults, optional CUDA, and environment setup.
- [Autoencoders](https://github.com/cefet-rj-dal/pydaltoolboxdp/blob/main/examples/autoencoder/README.md) — dense, denoising, Conv1D, LSTM, stacked, variational, and adversarial autoencoders with validation and stopping rules.
- [Classification](https://github.com/cefet-rj-dal/pydaltoolboxdp/blob/main/examples/classification/README.md) — gradient boosting (`SkclaGb`), PyTorch MLP (`TorchClaMlp`), tabular ResNet (`TorchTabResnet`), and FT-Transformer (`TorchTabFtTransformer`).
- [Regression](https://github.com/cefet-rj-dal/pydaltoolboxdp/blob/main/examples/regression/README.md) — PyTorch MLP (`TorchRegMlp`), tabular ResNet (`TorchTabResnet`), FT-Transformer (`TorchTabFtTransformer`), and validation strategies.
- [Time series](https://github.com/cefet-rj-dal/pydaltoolboxdp/blob/main/examples/timeseries/README.md) — temporal representation learning and univariate deep forecasting (`TorchTsMlp`, `TsConv1D`, `TsGru`, `TsLstm`, `TsNbeats`, `TsPatchTst`, `TsTcn`).
- [Multivariate time series](https://github.com/cefet-rj-dal/pydaltoolboxdp/blob/main/examples/multivariate/README.md) — multivariate sliding-window forecasting with MLP, Conv1D, GRU, LSTM, N-BEATS, PatchTST, and TCN architectures.
- [Event detection](https://github.com/cefet-rj-dal/pydaltoolboxdp/blob/main/examples/events/README.md) — deep anomaly detection (`HanAutoencoder`, `HanTranAd`) and adaptive change-point detection (`HcpWaypoint`).

## Main Capabilities

- **Unified Deep ++ abstractions** extending `pydaltoolbox`, `pytspredit`, and `pyharbinger` under the Experiment Line contract (`fit` → `transform` / `predict` / `detect` → `evaluate`).
- **Seven autoencoder families** (14 encoder and encoder-decoder classes) covering dense, denoising, Conv1D, LSTM, stacked, variational, and adversarial architectures with configurable validation and early-stopping strategies.
- **Deep tabular learning** with PyTorch MLP (`TorchClaMlp`, `TorchRegMlp`), tabular ResNet (`TorchTabResnet`), FT-Transformer (`TorchTabFtTransformer`), and gradient-boosted classification (`SkclaGb`).
- **Deep time-series forecasting** supporting one-step, multi-step, univariate, and multivariate sliding-window workflows (`TorchTsMlp`, `TsConv1D`, `TsGru`, `TsLstm`, `TsNbeats`, `TsPatchTst`, `TsTcn`).
- **Deep event detection** combining reconstruction-error anomaly detection (`HanAutoencoder`, `HanTranAd`) and adaptive autoencoder/CUSUM change-point detection (`HcpWaypoint`).

## Related DAL projects

- [pydaltoolbox](https://github.com/cefet-rj-dal/pydaltoolbox) — foundation (Python)
- [pytspredit](https://github.com/cefet-rj-dal/pytspredit) — time series prediction (Python)
- [pyharbinger](https://github.com/cefet-rj-dal/pyharbinger) — time series event detection (Python)
- [daltoolbox](https://github.com/cefet-rj-dal/daltoolbox) / [daltoolboxdp](https://github.com/cefet-rj-dal/daltoolboxdp) / [tspredit](https://github.com/cefet-rj-dal/tspredit) / [harbinger](https://github.com/cefet-rj-dal/harbinger) — R siblings
- [Data Analytics Lab](https://eic.cefet-rj.br/~dal/)

## License

MIT
