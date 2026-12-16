# R ↔ Python parity — `daltoolboxdp` → `pydaltoolboxdp`

Reproducible artifacts that verify the deep-learning (`torch`) families. Methodology, the
three-gate protocol and the verdict matrix: `../parity_result.md` (standard: `../parity.md`).
Canonical cross-port parity authority: `../../../pydaltoolbox/develop/parity.md` (§11).

**Profile:** D — *delegation (reticulate)*. The R `daltoolboxdp` does **not** reimplement; it
**delegates to `pydaltoolboxdp`** through `reticulate`, over the same `torch` engine. Because
both sides run the same code, the bar is *stricter*, not looser: **bit-for-bit (`0.0`) or exact
`1e-7`** (CPU/float32 is the parity reference; CUDA is validated separately).

## The three gates (see `../parity.md`)

1. **Legacy → new class.** While the embedded backend existed, same input/architecture/seed/
   epochs against it and against the new class. Frozen in `<family>_ref.json`.
2. **Python direct → R/reticulate.** The same published class called both ways; a difference
   here is a **bridge/conversion** defect. Exercised by `<family>_reticulate.R`.
3. **Scientific result.** The family invariant (latent, reconstruction, forecast, events).

## Families

JSON references live here (Python repo); the reticulate gates live in the **R repo**
`daltoolboxdp/develop/parity/`, except `events_reticulate.R`, which lives here.

| Family | Reference (here) | Reticulate gate | Guard |
|---|---|---|---|
| Dense autoencoder | `dense_ref.json` | `daltoolboxdp/.../dense_reticulate.R` | `test_quality_dense.py` |
| Denoising autoencoder | `denoise_ref.json` | `daltoolboxdp/.../denoise_reticulate.R` | `test_quality_denoise.py` |
| Convolutional autoencoder | `conv_ref.json` | `daltoolboxdp/.../conv_reticulate.R` | `test_quality_conv.py` |
| LSTM autoencoder | `lstm_ref.json` | `daltoolboxdp/.../lstm_reticulate.R` | `test_quality_lstm.py` |
| Stacked autoencoder | `stacked_ref.json` | `daltoolboxdp/.../stacked_reticulate.R` | `test_quality_stacked.py` |
| Variational autoencoder | `variational_ref.json` | `daltoolboxdp/.../variational_reticulate.R` | `test_quality_variational.py` |
| Adversarial autoencoder | `adv_ref.json` | `daltoolboxdp/.../adv_reticulate.R` | `test_quality_adv.py` |
| PCA autoencoder | `pca_ref.json` | `daltoolboxdp/.../pca_reticulate.R` | `test_quality_pca.py` |
| Supervised (cla/reg MLP, GB) | `supervised_ref.json` | `daltoolboxdp/.../supervised_reticulate.R` | `test_quality_supervised.py` |
| Time series (MLP/Conv1D/LSTM/GRU/TCN/N-BEATS/PatchTST) | `timeseries_ref.json` | `daltoolboxdp/.../timeseries_reticulate.R` | `test_quality_timeseries.py` |
| TranAD anomaly detector (`HanTranAd`) | n/a (native) | `daltoolboxdp/.../tranad_reticulate.R` | `test_events.py`, `test_incremental.py` |
| Deep detectors (HAN/Waypoint) | `events_ref.json` | `events_reticulate.R` (here) | `test_quality_events.py` |

> **Convention (Phase C2):** JSON references live here (Python repo, R-free at test time).
> Reticulate bridge gates for `daltoolboxdp` classes live in the R repo
> `daltoolboxdp/develop/parity/` because they exercise the installed R package; the sole
> exception `events_reticulate.R` lives here because `han_autoencoder`/`hcp_waypoint` R
> contracts belong to `harbinger` (cross-repo orchestration over `pydaltoolboxdp` autoencoders).

## Regenerate a reference / run a gate

The reference JSON is committed, so the Python guards are **R-free at test time**. To rerun a
reticulate gate, run it from the `daltoolboxdp` repo root with `RETICULATE_PYTHON` pointing at
the validated `pydaltoolboxdp` environment (each gate's header states its exact command):

```sh
Rscript --vanilla develop/parity/dense_reticulate.R
```
