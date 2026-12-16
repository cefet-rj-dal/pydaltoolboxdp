# Parity Execution Results — `pydaltoolboxdp`

*Perfil D — **delegação (reticulate)**: o R `daltoolboxdp` delega para `pydaltoolboxdp` sobre o
mesmo motor `torch`, então a barra é **bit-a-bit (`0.0`) / exato `1e-7`**, mais rígida que o
perfil de reimplementação. Norma canônica de 3 camadas: [`parity.md`](parity.md) (idêntica nos 5 repos Python). Artefatos em `develop/parity/` — ver seu
`README.md`.*

## Protocolo

Cada família passa por três gates:

1. **Legado → classe nova:** enquanto o backend embarcado existir, executar a mesma entrada,
   arquitetura, pesos/seed, batches e épocas contra ele e contra pydaltoolboxdp.
2. **Python direto → R/reticulate:** chamar a mesma classe publicada pelos dois caminhos;
   diferenças aqui são defeitos de ponte/conversão.
3. **Resultado científico:** medir o invariante da família (representação, reconstrução,
   previsão ou eventos), não apenas ausência de erro.

CPU e float32 são a referência de paridade. CUDA é validada separadamente porque kernels e
reduções podem variar. Toda tolerância deve vir acompanhada de evidência.

## Invariantes

| Família | Invariante |
|---|---|
| encoder | matriz latente, forma e finitude |
| encoder-decoder | reconstrução e MSE por observação |
| classificação | ordem de classes, probabilidades e decisão |
| regressão | vetor previsto e métricas |
| TS | previsões one-step/multi-step |
| HanAutoencoder | resíduos, limiar e índices de anomalia |
| HcpWaypoint | resíduos, tau e índices de mudança |

## Matriz atual

**Legenda de veredictos compartilhada** (padrão dos ports DAL, ver
`../../pydaltoolbox/develop/parity.md` §10–§11): **bridge-exact** (Perfil D:
bit-a-bit `0.0` ou `≤1e-7` sobre a ponte reticulate) · **exact** (`≤1e-7` legado→nova) ·
**✨** (classe nativa sem contraparte legada no Gate 1) · **🐞** (defeito corrigido nos dois
lados).

| Componente | Gate 1 | Gate 2 | Gate 3 | Guarda |
|---|---|---|---|---|
| `autoenc_e` → `AutoencE` | exato (`1e-7`) | exato (`1e-7`) | forma, finitude e seed | `test_autoencoder.py`, `test_quality_dense.py` |
| `autoenc_ed` → `AutoencEd` | exato (`1e-7`) | exato (`1e-7`) | reconstrução, MSE e seed | `test_autoencoder.py`, `test_quality_dense.py` |
| `autoenc_denoise_e` → `AutoencDenoiseE` | exato (`1e-7`) | exato (`1e-7`) | latente limpo após treino ruidoso | `test_quality_denoise.py` |
| `autoenc_denoise_ed` → `AutoencDenoiseEd` | exato (`1e-7`) | exato (`1e-7`) | reconstrução limpa e seed | `test_quality_denoise.py` |
| `autoenc_conv_e` → `AutoencConvE` | bit a bit (`0.0`) | exato (`1e-7`) | latente, forma e seed | `test_quality_conv.py` |
| `autoenc_conv_ed` → `AutoencConvEd` | bit a bit (`0.0`) | exato (`1e-7`) | reconstrução, forma e seed | `test_quality_conv.py` |
| `autoenc_lstm_e` → `AutoencLstmE` | bit a bit (`0.0`) | exato (`1e-7`) | latente temporal, forma e seed | `test_quality_lstm.py` |
| `autoenc_lstm_ed` → `AutoencLstmEd` | bit a bit (`0.0`) | exato (`1e-7`) | reconstrução temporal e MSE | `test_quality_lstm.py` |
| `autoenc_stacked_e` → `AutoencStackedE` | bit a bit (`0.0`) | exato (`1e-7`) | latente hierárquico, forma e seed | `test_quality_stacked.py` |
| `autoenc_stacked_ed` → `AutoencStackedEd` | bit a bit (`0.0`) | exato (`1e-7`) | reconstrução reversa e MSE | `test_quality_stacked.py` |
| `autoenc_variational_e` → `AutoencVariationalE` | bit a bit (`0.0`) | exato (`1e-7`) | parâmetros latentes e seed | `test_quality_variational.py` |
| `autoenc_variational_ed` → `AutoencVariationalEd` | bit a bit (`0.0`) | exato (`1e-7`) | reconstrução estocástica, MSE e seed | `test_quality_variational.py` |
| `autoenc_adv_e` → `AutoencAdvE` | bit a bit (`0.0`) | exato (`1e-7`) | latente adversarial, forma e seed | `test_quality_adv.py` |
| `autoenc_adv_ed` → `AutoencAdvEd` | bit a bit (`0.0`) | exato (`1e-7`) | reconstrução adversarial e MSE | `test_quality_adv.py` |
| `autoenc_pca_e` → `AutoencPcaE` | n/a (nativa) | exato (`1e-7`) | scores latentes PCA (`abs`), variância explicada e ortonormalidade | `test_autoencoder.py`, `test_quality_pca.py` |
| `autoenc_pca_ed` → `AutoencPcaEd` | n/a (nativa) | exato (`1e-7`) | reconstrução linear ótima, MSE e variância explicada | `test_autoencoder.py`, `test_quality_pca.py` |
| `skcla_gb` → `SkclaGb` | bit a bit (`0.0`) | exato (`1e-7`) | ordem de classes, probabilidades e decisão | `test_quality_supervised.py` |
| `torch_cla_mlp` → `TorchClaMlp` | bit a bit (`0.0`) | exato (`1e-7`) | loss, probabilidades, decisão e seed | `test_supervised.py`, `test_quality_supervised.py` |
| `torch_reg_mlp` → `TorchRegMlp` | bit a bit (`0.0`) | exato (`1e-7`) | loss, vetor previsto, métricas e seed | `test_supervised.py`, `test_quality_supervised.py` |
| `torch_tab_resnet` → `TorchTabResnet` | n/a (nativa) | exato (`1e-7`) | loss, skip residual, probabilidades/regressão, incremental e seed | `test_supervised.py`, `test_incremental.py` |
| `torch_tab_fttransformer` → `TorchTabFtTransformer` | n/a (nativa) | exato (`1e-7`) | loss, tokenização mista, categorias inéditas, probabilidades/regressão, incremental e seed | `test_supervised.py`, `test_incremental.py` |
| `torch_ts_mlp` → `TorchTsMlp` | bit a bit (`0.0`) | exato (`1e-7`) | loss, one-step, multi-step e seed | `test_timeseries.py`, `test_quality_timeseries.py` |
| `ts_conv1d` → `TsConv1D` | exato (`1e-7`) | exato (`1e-7`) | loss, one-step, multi-step e seed | `test_timeseries.py`, `test_quality_timeseries.py` |
| `ts_gru` → `TsGru` | n/a (nativa) | exato (`1e-7`) | loss, one-step, multi-step, incremental e seed | `test_timeseries.py`, `test_incremental.py` |
| `ts_lstm` → `TsLstm` | bit a bit (`0.0`) | exato (`1e-7`) | loss, one-step, multi-step e seed | `test_timeseries.py`, `test_quality_timeseries.py` |
| `ts_nbeats` → `TsNbeats` | n/a (nativa) | exato (`1e-7`) | loss, decomposição aditiva, one-step, multi-step, incremental e seed | `test_timeseries.py`, `test_incremental.py` |
| `ts_patchtst` → `TsPatchTst` | n/a (nativa) | exato (`1e-7`) | loss, patching/independência de canais, one-step, multi-step, incremental e seed | `test_timeseries.py`, `test_incremental.py` |
| `ts_tcn` → `TsTcn` | n/a (nativa) | exato (`1e-7`) | loss, causalidade, one-step, multi-step, incremental e seed | `test_timeseries.py`, `test_incremental.py` |
| `han_autoencoder` → `HanAutoencoder` | exato (`1e-7`) | n/a | resíduos, limiar, eventos e seed | `test_events.py`, `test_quality_events.py` |
| `han_tranad` → `HanTranAd` | n/a (nativa) | exato (`1e-7`) | loss, focus score, resíduos, limiar, eventos, incremental e seed | `test_events.py`, `test_incremental.py` |
| `hcp_waypoint` → `HcpWaypoint` | exato (`1e-7`) | n/a | resíduos, tau, drift e seed | `test_events.py`, `test_quality_events.py` |
| `skclu_spectral` → `SkcluSpectral` | n/a (nativa) | `test-clustering.R` (4 PASS) | agrupamento espectral, rótulos e métricas | `test_clustering.py` |
| `skimp_knn` → `SkimpKnn` | n/a (nativa) | `test-preprocessing.R` (6 PASS) | imputação k-NN sem vazamento | `test_preprocessing.py` |
| `skfs_kbest/rfe/model` → `SkfsKbest/Rfe/Model` | n/a (nativa) | `test-preprocessing.R` (6 PASS) | seleção de atributos supervisionada | `test_preprocessing.py` |

O backend denso foi apagado somente depois que os gates 1 e 2 ficaram verdes. A referência
legada permanece congelada em `develop/parity/dense_ref.json`, e a ponte é exercitada por
`daltoolboxdp/develop/parity/dense_reticulate.R`.

As referências das famílias seguintes estão em `develop/parity/denoise_ref.json` e
`develop/parity/conv_ref.json`, `develop/parity/lstm_ref.json`,
`develop/parity/stacked_ref.json`, `develop/parity/variational_ref.json` e
`develop/parity/adv_ref.json`; seus gates R ficam nos scripts homônimos sob
`daltoolboxdp/develop/parity`.

A referência da classificação/regressão está em `develop/parity/supervised_ref.json`;
o gate R conjunto está em `daltoolboxdp/develop/parity/supervised_reticulate.R`.

A referência das séries temporais está em `develop/parity/timeseries_ref.json`; o gate R
conjunto está em `daltoolboxdp/develop/parity/timeseries_reticulate.R`. A diferença máxima
do Conv1D legado foi um ULP (`5.96e-8`), dentro da tolerância exata adotada de `1e-7`.

A referência dos detectores Deep está em `develop/parity/events_ref.json`; o gate conjunto
R↔Python está em `develop/parity/events_reticulate.R`. Como os contratos R permanecem no
harbinger e usam os autoencoders públicos do DP, o gate compara diretamente as duas
orquestrações sobre o mesmo backend: diferenças máximas de `2.7e-15` (anomalias) e
`1.5e-14` (Waypoint), com eventos e `tau` idênticos.

## Revalidação isolada — 2026-11-28

Todos os scripts reticulate (`dense`, `denoise`, `conv`, `lstm`, `stacked`, `variational`,
`adv`, `supervised`, `timeseries` e `events`) foram repetidos com o pacote R instalado em
biblioteca isolada e a wheel local 0.6.0 em venv CPU. As famílias supervisionada e temporal
também passaram com warnings Python promovidos a erro. As tolerâncias e os eventos da matriz
acima permaneceram inalterados.

## Revalidação completa (3 camadas) — 2026-12-16 (`1.12.767` ↔ `1.12.767`)

Executada auditoria completa das 3 camadas (`develop/parity.md`) sobre `pydaltoolboxdp 1.12.767`
e `daltoolboxdp 1.12.767` (incluindo `AutoencPcaE`/`AutoencPcaEd` e as 5 extensões `1.11`):

- **Camada 1 (Design & API):** **PASS** — **36** classes únicas em `pydaltoolboxdp.__all__` ↔
  **34** construtores exportados em `daltoolboxdp/NAMESPACE` (+ `HanAutoencoder`/`HcpWaypoint` no
  `harbinger`), incluindo `AutoencPcaE`/`AutoencPcaEd` e as 5 extensões `1.11` (`SkcluSpectral`,
  `SkimpKnn`, `SkfsKbest`, `SkfsRfe`, `SkfsModel`); `0` símbolos sem par;
  `daltoolboxdp/inst/python` ausente; zero `source_python` em `daltoolboxdp/R/`.
- **Camada 2 (Behavioral):** **PASS** — `pytest` no `pydaltoolboxdp` com **167 passed, 0 failed**
  (todas as guardas R-free `test_quality_*.py`, incluindo `test_quality_pca.py` + `pca_ref.json`,
  unitárias, incrementais e contrato); `testthat::test_local()` no `daltoolboxdp` com
  **74 PASS, 0 FAIL, 0 WARN** (`autoenc-pca`: 5, `clustering`: 4, `incremental`: 59,
  `preprocessing`: 6); todos os **12 gates `*_reticulate.R`** (`adv`, `conv`, `denoise`, `dense`,
  `lstm`, `pca`, `stacked`, `supervised`, `timeseries`, `tranad`, `variational` e `events`)
  **`exact (tolerance=1e-7)`** (`Han` max diff `2.66e-15`, `Waypoint` max diff `1.42e-14`,
  eventos e `tau` idênticos); `ruff check src tests` limpo.
- **Camada 3 (Documentation, Credit & Examples):** **PASS** — `tests/test_quality_contract.py`
  com **43 passed, 0 failed** (`36/36` classes Python com `Parameters:`, `References:` e
  `Porting:`, `34/34` arquivos R com `@references` pareadas 1:1, 0 frases proibidas, `UFCIRJ`,
  READMEs com badges dinâmicos e 0 versões hardcoded, `notebooks/` ↔ `examples/` pareados com
  `61 ↔ 61` notebooks Python e `70 ↔ 70` notebooks R, `0` `.docx`, `0` tracebacks, `0` links
  quebrados); `R CMD check --as-cran` limpo (**0 errors | 0 warnings | 0 notes**).

## Revalidação completa (3 camadas) — 2026-12-08 (`1.10.747` ↔ `1.10.747`)

Executada auditoria completa das 3 camadas (`develop/parity.md`) sobre `pydaltoolboxdp 1.10.747` e
`daltoolboxdp 1.10.747`:

- **Camada 1 (Design & API):** **PASS** — 29 classes únicas em `pydaltoolboxdp.__all__` ↔ 27
  construtores exportados em `daltoolboxdp/NAMESPACE` (+ `HanAutoencoder`/`HcpWaypoint` no
  `harbinger`); convenções `snake_case` → `PascalCase` íntegras; `daltoolboxdp/inst/python`
  ausente; zero `source_python` em `daltoolboxdp/R/`.
- **Camada 2 (Behavioral):** **PASS** — `pytest` com **147 passed, 0 failed** (todas as 10 guardas
  R-free `test_quality_*.py` + suítes unitárias, incrementais e de contrato); `ruff check src tests`
  limpo; `test-incremental.R` no `daltoolboxdp` com **59 PASS, 0 FAIL**; todos os **11 gates
  `*_reticulate.R`** (`adv`, `conv`, `denoise`, `dense`, `lstm`, `stacked`, `supervised`,
  `timeseries`, `tranad`, `variational` e `events`) **`exact (tolerance=1e-7)`** (`Han` max diff
  `2.66e-15`, `Waypoint` max diff `1.42e-14`, eventos e `tau` idênticos).
- **Camada 3 (Documentation, Credit & Examples):** **PASS** —
  - 29/29 classes Python com `Parameters:`, `References:` e `Porting:` (todos os 29 `.R` citados
    existem nos repos irmãos `daltoolboxdp` e `harbinger`); referências 100% pareadas 1:1 entre
    Python `References:` e R `@references` (27/27 arquivos em `daltoolboxdp/R/` alinhados e `.Rd`
    regenerados via `roxygen2::roxygenise()`, mais `HcpWaypoint` alinhado às 7 referências do
    `harbinger`); 0 frases de
    `FORBIDDEN_DOCSTRING_PHRASES` em `src/` e `daltoolboxdp/R/`; 0 ocorrências de `CEFET/RJ`;
    0 `.docx`; `notebooks/` ↔ `examples/` pareados (**62 ↔ 62** em Python, com 0 tracebacks e 0
    links/imagens quebrados; **72 ↔ 72** em R); `README.md` de ambos os repos com logo, badges
    dinâmicos e 0 versões hardcoded; `twine check dist/*` **PASSED**;
    `tests/test_quality_contract.py` expandido para cobrir toda a Camada 3 e
    `develop/parity/README.md` atualizado com `tranad_reticulate.R`.

## Revalidação completa (3 camadas) — 2026-12-07 (`1.10.737` ↔ `1.10.737`)

Executada auditoria completa sobre `pydaltoolboxdp 1.10.737` (instalado do PyPI) e
`daltoolboxdp 1.10.737`:

- **Camada 1 (Design & API):** 29 classes em `pydaltoolboxdp.__all__` ↔ 27 construtores exportados
  em `daltoolboxdp/NAMESPACE` (+ `HanAutoencoder`/`HcpWaypoint` no `harbinger`); `inst/python`
  ausente; zero `source_python` em `daltoolboxdp/R/`.
- **Camada 2 (Behavioral):** `pytest` com **112 passed**; `test-incremental.R` no `daltoolboxdp`
  com **59 PASS, 0 FAIL**; todos os **11 gates `*_reticulate.R`** (`dense`, `denoise`, `conv`,
  `lstm`, `stacked`, `variational`, `adv`, `supervised`, `timeseries`, `tranad` e `events`)
  **`exact (tolerance=1e-7)`** (`Han` max diff `2.66e-15`, `Waypoint` max diff `1.42e-14`).
- **Camada 3 (Documentation, Credit & Examples):** 29/29 classes Python com `References:` e
  `Porting:`, 27/27 modelos R em `daltoolboxdp/R/` com `@references` (6 arquivos completados e
  `.Rd` regenerados via `roxygen2::roxygenise()`), guarda automatizada adicionada em
  `tests/test_quality_contract.py`, zero `.docx`, zero versões hardcoded nos `README.md`,
  `notebooks/` ↔ `examples/` pareados (`62 ↔ 62` em Python, `72 ↔ 72` em R).

---

## Paridade de Design e API — Mapeamento `daltoolboxdp` ↔ `pydaltoolboxdp`


Convenções: construtores S3 em `snake_case` tornam-se classes Python em `PascalCase`;
genéricos S3 tornam-se métodos; a implementação Python vive somente em `pydaltoolboxdp`.

Legenda: ✅ implementado · 🔜 próximo · ⬜ planejado · 🗑 redundante/remover.

### Autoencoders (`pydaltoolbox`)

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
| `autoenc_pca_e/ed` | `AutoencPcaE/Ed` | `AutoencBaseE/Ed` | ✅ 1.12.767 (ponte R e paridade) |

### Classificação e regressão (`pydaltoolbox`)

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

### Clustering e pré-processamento (`pydaltoolbox`)

| R | Python | Base | Status |
|---|---|---|---|
| `skclu_spectral` | `SkcluSpectral` | `Clusterer` | ✅ 1.11.757 publicada (ponte R e testes) |
| `skimp_knn` | `SkimpKnn` | `DalTransform` | ✅ 1.11.757 publicada (ponte R e testes) |
| `skfs_kbest` | `SkfsKbest` | `DalTransform` | ✅ 1.11.757 publicada (ponte R e testes) |
| `skfs_rfe` | `SkfsRfe` | `DalTransform` | ✅ 1.11.757 publicada (ponte R e testes) |
| `skfs_model` | `SkfsModel` | `DalTransform` | ✅ 1.11.757 publicada (ponte R e testes) |

### Séries temporais (`pytspredit`)

| R | Python | Base | Status |
|---|---|---|---|
| `torch_ts_mlp` | `TorchTsMlp` | `TsRegSW` | ✅ 0.5.0 local (ponte R e paridade) |
| `ts_conv1d` | `TsConv1D` | `TsRegSW` | ✅ 0.5.0 publicada (ponte R e paridade) |
| `ts_gru` | `TsGru` | `TsRegSW` | ✅ 1.1.707 publicada (ponte R e paridade) |
| `ts_lstm` | `TsLstm` | `TsRegSW` | ✅ 0.5.0 publicada (ponte R e paridade) |
| `ts_nbeats` | `TsNbeats` | `TsRegSW` | ✅ 1.3.707 publicada (ponte R e paridade) |
| `ts_patchtst` | `TsPatchTst` | `TsRegSW` | ✅ 1.4.707 publicada (ponte R e paridade) |
| `ts_tcn` | `TsTcn` | `TsRegSW` | ✅ 1.2.707 publicada (ponte R e paridade) |

### Detecção de eventos (`pyharbinger`)

| R `harbinger` | Python Deep ++ | Base | Status |
|---|---|---|---|
| `han_autoencoder` | `HanAutoencoder` | `Harbinger` | ✅ 0.6.0 publicada (paridade exata) |
| `han_tranad` | `HanTranAd` | `Harbinger` | ✅ 1.7.707 publicada (ponte R e paridade) |
| `hcp_waypoint` | `HcpWaypoint` | `Harbinger` | ✅ 0.6.0 publicada (paridade exata) |

Os contratos/orquestrações genéricos permanecem no harbinger. Os modelos concretos e todos
os exemplos que usam um backend Deep ++ pertencem a daltoolboxdp/pydaltoolboxdp.

### Cobertura dos exemplos R ↔ Python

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

#### Matriz explícita dos eventos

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

---

## Documentation, Credit & Examples Audit

- **Docstrings & roxygen:** 29/29 exported Python classes have `Parameters:`, `References:`, and `Porting:` (all 29 cited `.R` files verified in sibling repos); 27/27 `daltoolboxdp/R/` model files have `@references`; Deep ++ ownership boundary verified (zero leakage into base repos, zero `inst/python`, zero `source_python`).
- **Examples:** 62 Python Markdown notebooks ↔ 62 rendered examples (`notebooks/conversor.py`, 0 tracebacks, 0 broken links/images); 72 ↔ 72 in `daltoolboxdp`; 13 Deep ++ event equivalence mapped above.
- **README & PyPI metadata:** logo + dynamic badges, zero hardcoded versions or pairing tables, `twine check dist/*` passed.
- **Contract guard:** `tests/test_quality_contract.py` passing (enforces `__all__` uniqueness, `Parameters:`/`References:`/`Porting:`, full `FORBIDDEN_DOCSTRING_PHRASES`, `UFCIRJ`, README/docx hygiene, `notebooks/`↔`examples/` parity with 0 tracebacks/broken links, sibling `daltoolboxdp/R/` `@references`, and existence of all `.R` files cited in `Porting:`).
