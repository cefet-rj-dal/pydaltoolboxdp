# Deep ++ examples

These are the executable Python counterparts of the R examples in `daltoolboxdp`.
The R package demonstrates its S3 adapters through `reticulate`; these notebooks use
the shared implementation directly from `pydaltoolboxdp`.

- [GPU and environment](gpu/README.md) — CPU defaults, optional CUDA, and the R/Python environment boundary.
- [Autoencoders](autoencoder/README.md) — Seven encoder and encoder-decoder families plus early stopping.
- [Classification](classification/README.md) — Gradient boosting and PyTorch MLP classification.
- [Regression](regression/README.md) — PyTorch MLP regression and validation strategies.
- [Time series](timeseries/README.md) — Representation learning and univariate forecasting.
- [Multivariate time series](multivariate/README.md) — MLP, Conv1D, and LSTM forecasting.
- [Event detection](events/README.md) — Twelve R cases represented by three aggregate Python notebooks.

Sources under `notebooks/` are executed by `python notebooks/conversor.py`; rendered
Markdown and figures are written to the matching paths under `examples/`.
