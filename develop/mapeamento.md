# Mapeamento R ↔ Python — Deep ++

Convenções: construtores S3 em `snake_case` tornam-se classes Python em `PascalCase`;
genéricos S3 tornam-se métodos; a implementação Python vive somente em `pydaltoolboxdp`.

Legenda: ✅ implementado · 🔜 próximo · ⬜ planejado · 🗑 redundante/remover.

## Autoencoders (`pydaltoolbox`)

| R `daltoolboxdp` | Python | Base | Status |
|---|---|---|---|
| `autoenc_e` | `AutoencE` | `AutoencBaseE` | ✅ 0.1.0 (ponte R e paridade) |
| `autoenc_ed` | `AutoencEd` | `AutoencBaseEd` | ✅ 0.1.0 (ponte R e paridade) |
| `autoenc_denoise_e/ed` | `AutoencDenoiseE/Ed` | `AutoencBaseE/Ed` | ✅ 0.1.0 (ponte R e paridade) |
| `autoenc_conv_e/ed` | `AutoencConvE/Ed` | `AutoencBaseE/Ed` | ✅ 0.1.0 (ponte R e paridade) |
| `autoenc_lstm_e/ed` | `AutoencLstmE/Ed` | `AutoencBaseE/Ed` | ✅ 0.2.0 local (ponte R e paridade) |
| `autoenc_stacked_e/ed` | `AutoencStackedE/Ed` | `AutoencBaseE/Ed` | ✅ 0.3.0 (ponte R e paridade) |
| `autoenc_variational_e/ed` | `AutoencVariationalE/Ed` | `AutoencBaseE/Ed` | ✅ 0.3.0 (ponte R e paridade) |
| `autoenc_adv_e/ed` | `AutoencAdvE/Ed` | `AutoencBaseE/Ed` | ✅ 0.3.0 (ponte R e paridade) |

## Classificação e regressão (`pydaltoolbox`)

| R | Python | Base | Status |
|---|---|---|---|
| `skcla_gb` | `SkclaGb` | `Classification` | ✅ 0.4.0 local (ponte R e paridade) |
| `torch_cla_mlp` | `TorchClaMlp` | `Classification` | ✅ 0.4.0 local (ponte R e paridade) |
| `torch_reg_mlp` | `TorchRegMlp` | `Regression` | ✅ 0.4.0 publicada (ponte R e paridade) |
| `torch_tab_resnet` | `TorchTabResnet` | `Classification` / `Regression` | ✅ 1.5.707 publicada (ponte R e paridade) |
| `torch_tab_fttransformer` | `TorchTabFtTransformer` | `Classification` / `Regression` | ✅ 1.6.707 publicada (ponte R e paridade) |
| `skcla_knn` | `ClaKnn` (pydaltoolbox) | — | 🗑 removido do DP em 0.4.0 |
| `skcla_nb` | `ClaNb` (pydaltoolbox) | — | 🗑 removido do DP em 0.4.0 |
| `skcla_svc` | `ClaSvm` (pydaltoolbox) | — | 🗑 removido do DP em 0.4.0 |
| `skcla_rf` | `ClaRf` (pydaltoolbox) | — | 🗑 removido do DP em 0.4.0 |
| `skcla_mlp` | `ClaMlp` (pydaltoolbox) | — | 🗑 removido do DP em 0.4.0 |

## Séries temporais (`pytspredit`)

| R | Python | Base | Status |
|---|---|---|---|
| `torch_ts_mlp` | `TorchTsMlp` | `TsRegSW` | ✅ 0.5.0 local (ponte R e paridade) |
| `ts_conv1d` | `TsConv1D` | `TsRegSW` | ✅ 0.5.0 publicada (ponte R e paridade) |
| `ts_gru` | `TsGru` | `TsRegSW` | ✅ 1.1.707 publicada (ponte R e paridade) |
| `ts_lstm` | `TsLstm` | `TsRegSW` | ✅ 0.5.0 publicada (ponte R e paridade) |
| `ts_nbeats` | `TsNbeats` | `TsRegSW` | ✅ 1.3.707 publicada (ponte R e paridade) |
| `ts_patchtst` | `TsPatchTst` | `TsRegSW` | ✅ 1.4.707 publicada (ponte R e paridade) |
| `ts_tcn` | `TsTcn` | `TsRegSW` | ✅ 1.2.707 publicada (ponte R e paridade) |

## Detecção de eventos (`pyharbinger`)

| R `harbinger` | Python Deep ++ | Base | Status |
|---|---|---|---|
| `han_autoencoder` | `HanAutoencoder` | `Harbinger` | ✅ 0.6.0 publicada (paridade exata) |
| `han_tranad` | `HanTranAd` | `Harbinger` | ✅ 1.7.707 publicada (ponte R e paridade) |
| `hcp_waypoint` | `HcpWaypoint` | `Harbinger` | ✅ 0.6.0 publicada (paridade exata) |

Os contratos/orquestrações genéricos permanecem no harbinger. Os modelos concretos e todos
os exemplos que usam um backend Deep ++ pertencem a daltoolboxdp/pydaltoolboxdp.

## Cobertura dos exemplos R ↔ Python

Os caminhos abaixo são relativos a `notebooks/` de cada DP. Um par é conceitual: R exercita
o adaptador S3/reticulate e Python exercita diretamente a implementação compartilhada.

| Finalidade | `daltoolboxdp` (R) | `pydaltoolboxdp` (Python) | Cobertura |
|---|---|---|---|
| autoencoders base | `autoencoder/01`--`07`, `11`--`17` | `autoencoder/01`--`07`, `11`--`17` | 14 ↔ 14 |
| early stopping de autoencoder | `autoencoder/21`, `22` | `autoencoder/21`, `22` | 2 ↔ 2 |
| classificação | `classification/05`--`11` | `classification/01`--`07` | 7 ↔ 7 |
| regressão | `regression/01`--`06` | `regression/01`--`06` | 6 ↔ 6; Boston no R e diabetes no Python são documentados |
| representação e previsão TS | `timeseries/01`, `02`, `11`--`17`, `21`--`23` | `timeseries/04`, `05`, `01`--`03`, `06`--`12` | 12 ↔ 12 |
| previsão multivariada | `multivariate/16`--`22` | `multivariate/01`--`07` | 7 ↔ 7 |
| ambiente | `gpu/00` | `gpu/00` | 1 ↔ 1 |
| eventos Deep ++ | 13 casos em `anomalies/` e `change_point/` | 13 configurações em `events/01`--`04` | 13 ↔ 13 |

### Matriz explícita dos eventos

| Exemplo R | Configuração no notebook Python |
|---|---|
| `anomalies/34-regression-ml-hanr_ml_lstm.Rmd` | `events/01-hanr-ml-deep.md`: `HanrMl` + `TsLstm` |
| `anomalies/35-regression-ml-hanr_ml_conv1d.Rmd` | `events/01-hanr-ml-deep.md`: `HanrMl` + `TsConv1D` |
| `anomalies/80-autoencoder-han_autoenc_ed.Rmd` | `events/02-han-autoencoder.md`: `HanAutoencoder` + `AutoencEd` |
| `anomalies/81-autoencoder-han_autoenc_denoise_ed.Rmd` | `events/02-han-autoencoder.md`: `HanAutoencoder` + `AutoencDenoiseEd` |
| `anomalies/82-autoencoder-han_autoenc_conv_ed.Rmd` | `events/02-han-autoencoder.md`: `HanAutoencoder` + `AutoencConvEd` |
| `anomalies/83-autoencoder-han_autoenc_lstm_ed.Rmd` | `events/02-han-autoencoder.md`: `HanAutoencoder` + `AutoencLstmEd` |
| `anomalies/84-autoencoder-han_autoenc_stacked_ed.Rmd` | `events/02-han-autoencoder.md`: `HanAutoencoder` + `AutoencStackedEd` |
| `anomalies/85-autoencoder-han_autoenc_variational_ed.Rmd` | `events/02-han-autoencoder.md`: `HanAutoencoder` + `AutoencVariationalEd` |
| `anomalies/86-autoencoder-han_autoenc_adv_ed.Rmd` | `events/02-han-autoencoder.md`: `HanAutoencoder` + `AutoencAdvEd` |
| `change_point/11-waypoint-hcp_waypoint_ed.Rmd` | `events/03-hcp-waypoint.md`: `HcpWaypoint` + `AutoencEd` |
| `change_point/12-waypoint-hcp_waypoint_lstm.Rmd` | `events/03-hcp-waypoint.md`: `HcpWaypoint` + `AutoencLstmEd` |
| `change_point/13-waypoint-hcp_waypoint_conv.Rmd` | `events/03-hcp-waypoint.md`: `HcpWaypoint` + `AutoencConvEd` |
