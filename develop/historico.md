# Histórico — pydaltoolboxdp

## Arquitetura consolidada

- `pydaltoolboxdp` é a única implementação Python da camada Deep ++; `daltoolboxdp`
  preserva adaptadores S3 finos via `reticulate` e perde os backends embarcados somente
  depois dos gates de cada família.
- Deep ++ especializa `pydaltoolbox` para modelos tabulares, `pytspredit` para séries
  temporais e `pyharbinger` para eventos.
- Exemplos de classes concretas Deep ++ pertencem aos dois pacotes DP, não aos pacotes-base.

## Fundação Deep ++ — 0.1.0 validado localmente (2026-11-27)

- Definida a arquitetura: Python implementado uma única vez em pydaltoolboxdp; o pacote R
  passa a ser adaptador `reticulate`, sem backend Python duplicado.
- `dp` redefinido como **Deep ++**, adequado aos dois idiomas e às especializações de
  pydaltoolbox, pytspredit e pyharbinger.
- Inventariados 25 construtores públicos do daltoolboxdp, os backends órfãos, 6 exemplos
  deep no tspredit e 12 no harbinger.
- Criado o pacote Python e a infraestrutura inicial de treino/validação/stopping PyTorch.
- Implementados `AutoencE` e `AutoencEd`, com seed opcional, CPU por padrão, histórico de
  loss e override de épocas para consumidores adaptativos.
- Criado ambiente isolado para contornar a instalação global quebrada de torch/Python 3.14.
- Congelada uma referência do backend legado e comprovada paridade exata (tolerância `1e-7`)
  de loss, representação latente e reconstrução para `AutoencE/AutoencEd`.
- Migrados `daltoolboxdp::autoenc_e/autoenc_ed` para `pydaltoolboxdp` via helper único de
  importação `reticulate`; o backend duplicado `inst/python/autoenc.py` foi então removido.
- Gerados e executados os dois exemplos Python; `ruff` passou e `pytest` terminou com 7 testes.
- O sdist e a wheel passaram por `twine check`; não houve publicação.
- O pacote R foi construído e passou instalação, carga, exemplos e integração. O `R CMD check`
  terminou com um warning preexistente de assinaturas `.Rd` desatualizadas nas famílias ainda
  não migradas; ele será eliminado junto da documentação de cada família.
- Definido Python `>=3.10`, compatível com as anotações de tipo realmente usadas pelo código.

## Denoising — 0.1.0 (2026-11-27)

- Implementados `AutoencDenoiseE/Ed` com ruído gaussiano nas entradas de treino e alvos limpos.
- Comprovada paridade exata a `1e-7` contra o backend embarcado e pela ponte R/reticulate.
- Congelada a saída legada em `develop/parity/denoise_ref.json` e adicionada guarda ao pytest.
- Migrados os dois wrappers R e removido `inst/python/autoenc_denoise.py` após os gates verdes.
- Criados e executados os exemplos Python 02 e 12; os exemplos R equivalentes permanecem no DP.
- Corrigidas as assinaturas `.Rd` apenas desta família, reduzindo a dívida sem misturar escopos.

## Conv1D — 0.1.0 (2026-11-27)

- Implementados `AutoencConvE/Ed` com reshape interno para um canal, duas convoluções no
  encoder, bottleneck linear e decoder com convoluções transpostas e saída sigmoide.
- Comprovada paridade bit a bit contra o backend legado e paridade exata a `1e-7` pela
  ponte R/reticulate; a referência ficou congelada em `develop/parity/conv_ref.json`.
- Migrados os wrappers R e removido `inst/python/autoenc_conv.py` somente após os gates.
- Criados e executados os exemplos Python 03 e 13, cobrindo latente e reconstrução.
- Corrigidas as assinaturas `.Rd` somente da família Conv1D.

## Publicação inicial — 0.1.0 (2026-11-27)

- Alinhados os exemplos Conv1D R/Python em arquitetura, seed, épocas, batch e métricas;
  os quatro exemplos foram executados com sucesso.
- Publicados wheel e sdist no PyPI após `twine check` e instalados novamente sem cache.
- Confirmados, a partir de `site-packages`, versão `0.1.0`, encode `(6, 2)` e reconstrução
  `(6, 4)`; os exemplos R também rodaram usando a distribuição pública instalada.

## LSTM e publicação — 0.2.0 (2026-11-27)

- Implementados `AutoencLstmE/Ed` com reshape configurável de sequência, encoder LSTM,
  projeção latente e decoder LSTM, mantendo suporte a profundidade e dropout recorrentes.
- O gate legado↔novo foi bit a bit para loss, latente e reconstrução; o gate Python↔R
  foi exato a `1e-7` para os dois adaptadores.
- Congelada a referência em `develop/parity/lstm_ref.json`, adicionados testes de contrato,
  seed, reshape e qualidade, e removido `inst/python/autoenc_lstm.py` após os gates verdes.
- Alinhados e executados os exemplos 04/14 R e Python com arquitetura, seed, épocas, batch
  e métricas idênticos.
- Atualizada a versão para `0.2.0`; sdist e wheel passaram por `twine check` e foram
  publicados no PyPI com autorização explícita.
- A wheel pública foi reinstalada sem cache e o smoke test confirmou versão 0.2.0 e
  reconstrução LSTM `(6, 5)` a partir de `site-packages`.
- Como a descrição publicada da 0.2.0 ainda fixava o comando de instalação em 0.1.0,
  a instrução foi tornada não versionada e a correção documental 0.2.1 foi publicada e
  reinstalada a partir do índice público.

## Stacked — 0.3.0 parcial (2026-11-27)

- Implementados `AutoencStackedE/Ed` com treinamento guloso por estágio, larguras latentes
  configuráveis, arquiteturas densas compartilhadas ou específicas e decodificação reversa.
- Os gates legado↔novo foram bit a bit para loss, latente e reconstrução; os adaptadores
  Python↔R foram exatos a `1e-7` para encode e encode-decode.
- Congelada a referência em `develop/parity/stacked_ref.json`, adicionados testes de contrato,
  seed, configuração por estágio e qualidade, e removido `inst/python/autoenc_stacked.py`.
- Alinhados e executados os exemplos R/Python 05/15 com seed, arquitetura, épocas, batch e
  métricas idênticos. Não houve nova publicação.
- `ruff` passou, o pytest terminou com 23 testes, sdist/wheel passaram por `twine check` e
  o smoke test da wheel local confirmou reconstrução Stacked `(6, 4)`.

## VAE, AAE e fechamento dos autoencoders — 0.3.0 (2026-11-27)

- Implementados `AutoencVariationalE/Ed` e `AutoencAdvE/Ed`, fechando as 14 classes das
  sete famílias de autoencoders Deep ++.
- Os gates legado↔novo foram bit a bit; os quatro adaptadores R foram exatos a `1e-7`,
  inclusive com reinício explícito de seed nas transformações estocásticas do VAE.
- Congeladas referências para VAE e AAE, adicionadas guardas de contrato, seed e qualidade,
  e removidos os dois backends embarcados somente após os gates verdes.
- Alinhados e executados os exemplos R/Python 06/16 e 07/17 com arquitetura, seed, épocas,
  batch e métricas MSE/R² idênticos.
- Publicados wheel e sdist 0.3.0 no PyPI com autorização explícita; a wheel pública foi
  reinstalada sem cache e os smoke tests confirmaram VAE e AAE com saída `(6, 4)`.
- Como a descrição empacotada da 0.3.0 ainda marcava 0.3.x como local, a correção documental
  0.3.1 foi publicada e reinstalada da wheel pública, mantendo os mesmos smoke tests verdes.

## Classificação e regressão — 0.4.0 (2026-11-27)

- Implementados `SkclaGb`, `TorchClaMlp` e `TorchRegMlp` sobre os contratos
  `Classification`/`Regression` de pydaltoolbox, com CPU por padrão, seed opcional,
  probabilidades ordenadas e históricos de treino/validação.
- Os gates legado→novo foram bit a bit para probabilidades, decisões, loss e regressão;
  os três adaptadores R→Python foram exatos a `1e-7`.
- Congelada a referência em `develop/parity/supervised_ref.json`, adicionadas guardas de
  contrato, reprodutibilidade, early stopping e qualidade, e removidos os três backends
  embarcados somente após os gates verdes.
- Criados, executados e renderizados exemplos Python para Gradient Boosting, MLP de
  classificação e MLP de regressão; os exemplos R concretos permanecem no daltoolboxdp.
- Removidos de daltoolboxdp os APIs redundantes `skcla_knn/nb/svc/rf/mlp`, seus backends,
  documentação e exemplos; os equivalentes vivem em daltoolbox/pydaltoolbox.
- A auditoria confirmou que `skimb_smote`, `skimb_smote_tomek` e `skimb_tomek_links` não
  tinham API pública nem consumidores; os scripts órfãos foram removidos, assim como o
  helper `autoenc_common.py` já sem consumidores.
- `ruff` passou, o pytest terminou com 38 testes, sdist/wheel 0.4.0 passaram por
  `twine check`, e `R CMD check` concluiu com apenas o warning preexistente das assinaturas
  `.Rd` das três famílias de séries temporais previstas para 0.5.0.
- Wheel e sdist 0.4.0 foram publicados no PyPI com autorização explícita; a wheel pública
  foi reinstalada sem cache em `site-packages`, o smoke test confirmou `SkclaGb` e o gate
  R/reticulate permaneceu exato a `1e-7` sem usar a árvore-fonte.

## Séries temporais e publicação — 0.5.0 (2026-11-28)

- Implementados `TorchTsMlp`, `TsConv1D` e `TsLstm` sobre `pytspredit.TsRegSW`, preservando
  arquiteturas, validação, critérios de parada e históricos do legado em CPU.
- Cobertas previsões one-step e recursivas multi-step, reprodutibilidade, erros de reshape e
  referências científicas congeladas em `develop/parity/timeseries_ref.json`.
- MLP e LSTM foram bit a bit contra o legado; Conv1D diferiu no máximo um ULP (`5.96e-8`).
  Os três adaptadores R/reticulate foram exatos a `1e-7` e só então os backends embarcados
  foram removidos do daltoolboxdp.
- Criados, executados e renderizados seis exemplos Python, cobrindo as três famílias em
  previsão univariada e multivariada. Os seis exemplos Deep ++ foram retirados do tspredit;
  os três univariados já estavam consolidados no daltoolboxdp e os três multivariados foram
  transferidos para ele.
- Corrigidas as assinaturas `.Rd` das três famílias e atualizado o requisito reticulate para
  `pydaltoolboxdp>=0.5.0`. `ruff` e os 49 testes passaram; wheel/sdist passaram por
  `twine check`, a wheel local passou no smoke test isolado e `R CMD check` terminou OK.
- Com autorização explícita, os três repositórios foram atualizados após `pull --rebase`:
  pydaltoolboxdp recebeu as classes, daltoolboxdp os adaptadores/exemplos e tspredit perdeu
  os exemplos duplicados. Wheel e sdist foram publicados no PyPI.
- A wheel pública 0.5.0 foi instalada sem cache em venv novo e os três modelos produziram
  previsões finitas. O daltoolboxdp foi instalado de `GitHub/main` em biblioteca R isolada e
  executou `torch_ts_mlp` via reticulate contra o pacote Python público.

## Harbinger Deep — 0.6.0 (2026-11-28)

- Implementados `HanAutoencoder` e `HcpWaypoint` sobre `pyharbinger.Harbinger`, reutilizando
  os sete encoder-decoders Deep ++ e o contrato de normalização do pytspredit.
- `HanAutoencoder` preserva janelas, min-max global, soma do erro de reconstrução e pipeline
  Harbinger de desvio/filtro/seleção; `HcpWaypoint` preserva warm-up, MSE, `tau`, buffer,
  CUSUM bilateral, confirmação e retreinamento adaptativo.
- O gate contra a orquestração R foi exato a `1e-7`: diferenças máximas `2.7e-15` e
  `1.5e-14`, eventos Waypoint no mesmo índice e `tau` idêntico. Referências congeladas e
  guardas ficaram em `develop/parity/events_ref.json` e `tests/test_quality_events.py`.
- Criados e executados três notebooks Python que cobrem os 12 pares: dois `HanrMl` deep,
  sete variantes de `HanAutoencoder` e três variantes de Waypoint.
- Os 12 exemplos R, seus scripts e figuras foram transferidos do harbinger para o
  daltoolboxdp; os contratos genéricos R permaneceram no pacote-base para compatibilidade.
- A memória ativa de harbinger e pyharbinger foi atualizada antes/depois da intervenção.

## Reestruturação dos exemplos e gates de maturidade (2026-11-28)

- Consolidada no pacote R a mudança das 54 fontes de `Rmd/` para `notebooks/`; referências,
  índices e links foram atualizados, e o conversor novo passou a gerar apenas Markdown,
  scripts R e figuras sob `examples/`.
- Auditados 45 exemplos concretos R contra 36 notebooks Python. A diferença é intencional:
  os 12 casos de eventos R estão cobertos por 12 configurações explícitas em três notebooks
  Python agregadores. A matriz por finalidade ficou registrada em `mapeamento.md`.
- Completados e renderizados os exemplos Python de early stopping, séries temporais e
  ambiente GPU/CPU. Os 36 notebooks renderizaram sem traceback; os 54 notebooks R foram
  regenerados sem erros embutidos e todos os links dos resultados renderizados são válidos.
- Confirmada a ausência dos exemplos concretos Deep ++ nos seis pacotes-base auditados e a
  ausência de `source_python`, `system.file(..., "python", ...)` e `inst/python` no pacote R.
- Removidos 41 `.docx` obsoletos das seis árvores `examples/**/doc` do pacote R após confirmar
  que o conversor e os índices não os consomem; os arquivos continuam recuperáveis pelo Git.
- Corrigida a cópia defensiva de arrays NumPy antes de `torch.from_numpy` nas famílias
  supervisionada e temporal, eliminando o aviso de memória somente leitura. Os gates dessas
  famílias também passaram com warnings promovidos a erro.
- `ruff` passou e os 57 testes passaram. Wheel e sdist 0.6.0 passaram por `twine check`; a
  wheel foi instalada em venv CPU limpo e passou nos smoke tests de autoencoder, eventos e
  séries temporais.
- Todos os gates reticulate passaram a `1e-7`; nos eventos, as diferenças máximas foram
  `2.7e-15` e `1.5e-14`, com evento e `tau` idênticos. O pacote R construído do estado final
  passou em `R CMD check --no-manual` com status OK numa biblioteca isolada.
- A auditoria das 22 classes exportadas encontrou `References:`/`Porting:` em todas elas e
  todos os créditos pessoais do Python também no `DESCRIPTION` R. A compatibilidade e a
  instalação limpa foram documentadas nos READMEs.
- Com autorização explícita, o código foi enviado ao `main` no commit `bfc27d2`; wheel e
  sdist 0.6.0 foram publicados no PyPI. A wheel pública foi reinstalada sem cache em venv
  CPU e confirmou versão 0.6.0, origem em `site-packages` e as classes de autoencoder,
  séries temporais, anomalias e mudança de conceito.
- Confirmada a integração dos repositórios irmãos em `origin`: `daltoolboxdp` (`9a777a0`) e
  `harbinger` (`f850d98a`). Na auditoria do `daltoolboxdp`, foram removidos do rastreamento
  Git os artefatos `daltoolboxdp_1.3.767.tar.gz` e `daltoolboxdp.Rcheck/`, com inclusão de
  `*.tar.gz` e `*.Rcheck/` no `.gitignore`.

## Aprendizado incremental (`incremental=True`) — 1.0.737 (2026-12-04)

- Diagnosticada a regressão introduzida na migração de `daltoolboxdp/inst/python` (commit
  `e038986`): as classes PyTorch passaram a reconstruir a rede do zero em toda chamada de
  `fit()`, perdendo o aprendizado incremental que existia no código legado (inclusive em
  consumidores adaptativos como `HcpWaypoint`).
- Adicionado o parâmetro `incremental: bool = True` em todas as 19 classes PyTorch
  (`AutoencE/Ed`, `AutoencDenoiseE/Ed`, `AutoencConvE/Ed`, `AutoencLstmE/Ed`,
  `AutoencStackedE/Ed`, `AutoencVariationalE/Ed`, `AutoencAdvE/Ed`, `TorchClaMlp`,
  `TorchRegMlp`, `TorchTsMlp`, `TsConv1D`, `TsLstm`), preservando pesos entre chamadas de
  `fit()` quando `True` e reinicializando do zero quando `False` (com suporte a override por
  chamada `fit(..., incremental=...)`).
- Adicionado suporte equivalente em `SkclaGb` (`sklearn.ensemble.GradientBoostingClassifier`)
  via `warm_start=True` e incremento de `n_estimators` a cada `fit()` incremental.
- Adicionados 21 novos testes em `tests/test_incremental.py` cobrindo todas as 20 classes
  treináveis e o retreinamento incremental do `HcpWaypoint`; o teste de referência congelada
  do `HcpWaypoint` em `tests/test_quality_events.py` foi marcado com `incremental=False`
  para manter a guarda exata sobre `events_ref.json`.
- Criados e renderizados 5 exemplos executáveis de aprendizado incremental em `notebooks/` →
  `examples/` (`autoencoder/23`, `classification/04`, `classification/05`, `regression/04` e
  `timeseries/08`) e atualizados os respectivos `README.md`.
- `ruff check .` e 78 testes em `pytest` passaram; pacote `1.0.737` construído, verificado
  com `twine check`, enviado ao GitHub, publicado no PyPI e instalado localmente.

## GRU para séries temporais (`TsGru` / `ts_gru`) — 1.1.707 (2026-12-04)

- Implementada a classe `TsGru` sobre `(_TorchTsMixin, TsRegSW)` em `src/pydaltoolboxdp/timeseries.py`
  e exportada em `src/pydaltoolboxdp/__init__.py`, com PyTorch em CPU por padrão, `random_state`,
  validação/early stopping, múltiplas camadas/dropout/bidirecionalidade, cabeça densa opcional,
  aprendizado incremental (`incremental=True` por padrão e override por chamada em `fit()`) e
  docstring completa com teoria, `References:` (Cho et al. 2014; Chung et al. 2014; Paszke et al.
  2019) e `Porting:`.
- Adicionados testes de contrato (`TsRegSW` one-step e multi-step), reprodutibilidade (`seed`),
  validação de hiperparâmetros, configurações avançadas com early stopping, invariantes científicos
  (menor número de parâmetros que `TsLstm` e queda de loss em série suave) e aprendizado
  incremental em `tests/test_timeseries.py` e `tests/test_incremental.py`; `ruff check .` e 84
  testes em `pytest` passaram.
- Criados e renderizados os exemplos Python `notebooks/timeseries/09-ts-gru.md` e
  `notebooks/multivariate/04-ts-gru-mv.md` (e respectivos `README.md`) sob `examples/`.
- Implementado o adaptador S3 fino `ts_gru` em `daltoolboxdp` (`1.4.707`, requerendo
  `pydaltoolboxdp>=1.1.707`), com `man/ts_gru.Rd`, `NAMESPACE`, testes incrementais em
  `tests/testthat/test-incremental.R` (21/21 PASS), exemplos R univariado e multivariado e gate
  `daltoolboxdp/develop/parity/timeseries_reticulate.R` exato a `1e-7`.
- `python -m build` gerou `pydaltoolboxdp-1.1.707` (sdist e wheel), `twine check` passou e o
  smoke test em venv CPU isolado confirmou versão `1.1.707` e previsões multi-step finitas.
  Publicada no PyPI e integrada ao `main` de ambos os repositórios com autorização explícita.

## TCN para séries temporais (`TsTcn` / `ts_tcn`) — 1.2.707 (2026-12-04)

- Implementada a classe `TsTcn` (com `_Chomp1d`, `_TemporalBlock` e `_TcnNetwork`, convoluções
  causais dilatadas 1D com dilatações exponenciais `2**i` e conexões residuais) sobre
  `(_TorchTsMixin, TsRegSW)` em `src/pydaltoolboxdp/timeseries.py` e exportada em
  `src/pydaltoolboxdp/__init__.py`, com CPU por padrão, `random_state`, validação/early
  stopping, aprendizado incremental (`incremental=True` por padrão e override em `fit()`) e
  docstring completa com teoria, `References:` (Bai, Kolter, & Koltun 2018; Paszke et al. 2019)
  e `Porting:`.
- Adicionados testes de contrato (`TsRegSW` one-step e multi-step), reprodutibilidade (`seed`),
  validação de hiperparâmetros/reshape, invariante científico de causalidade estrita (perturbar
  passos futuros não altera saídas causais anteriores) e aprendizado incremental em
  `tests/test_timeseries.py` e `tests/test_incremental.py`; `ruff check .` e 89 testes em
  `pytest` passaram.
- Criados e renderizados os exemplos Python `notebooks/timeseries/10-ts-tcn.md` e
  `notebooks/multivariate/05-ts-tcn-mv.md` (e respectivos `README.md`) sob `examples/`.
- Implementado o adaptador S3 fino `ts_tcn` em `daltoolboxdp` (`1.5.707`, requerendo
  `pydaltoolboxdp>=1.2.707`), com `man/ts_tcn.Rd`, `NAMESPACE`, testes incrementais em
  `tests/testthat/test-incremental.R`, exemplos R univariado e multivariado e gate
  `daltoolboxdp/develop/parity/timeseries_reticulate.R` exato a `1e-7`.
- `python -m build`, `twine check` e smoke test da wheel `1.2.707` em venv CPU limpo validados;
  publicada no PyPI e integrada ao `main` de ambos os repositórios com autorização explícita.

## N-BEATS para séries temporais (`TsNbeats` / `ts_nbeats`) — 1.3.707 (2026-12-04)

- Implementada a classe `TsNbeats` (com `_NbeatsBlock` e `_NbeatsNetwork`, pilhas duplamente
  residuais de backcast/forecast nos modos genérico e interpretável de tendência polinomial e
  sazonalidade de Fourier, além de `share_weights` opcional) sobre `(_TorchTsMixin, TsRegSW)` em
  `src/pydaltoolboxdp/timeseries.py` e exportada em `src/pydaltoolboxdp/__init__.py`, com CPU por
  padrão, `random_state`, validação/early stopping, aprendizado incremental (`incremental=True`
  por padrão) e docstring completa com teoria, `References:` (Oreshkin et al. 2020; Paszke et al.
  2019) e `Porting:`.
- Adicionados testes de contrato (`TsRegSW` one-step e multi-step), reprodutibilidade (`seed`),
  validação de hiperparâmetros, invariantes científicos (decomposição aditiva exata das pilhas
  interpretáveis, compartilhamento de pesos e queda de loss) e aprendizado incremental em
  `tests/test_timeseries.py` e `tests/test_incremental.py`; `ruff check .` e 94 testes em
  `pytest` passaram.
- Criados e renderizados os exemplos Python `notebooks/timeseries/11-ts-nbeats.md` e
  `notebooks/multivariate/06-ts-nbeats-mv.md` (e respectivos `README.md`) sob `examples/`.
- Implementado o adaptador S3 fino `ts_nbeats` em `daltoolboxdp` (`1.6.707`, requerendo
  `pydaltoolboxdp>=1.3.707`), com `man/ts_nbeats.Rd`, `NAMESPACE`, testes incrementais em
  `tests/testthat/test-incremental.R` (27/27 PASS), exemplos R univariado e multivariado, gate
  `daltoolboxdp/develop/parity/timeseries_reticulate.R` exato a `1e-7` e `R CMD check --no-manual` OK.
- `python -m build`, `twine check` e smoke test da wheel `1.3.707` em venv CPU limpo validados;
  publicada no PyPI e integrada ao `main` de ambos os repositórios com autorização explícita.

## PatchTST para séries temporais (`TsPatchTst` / `ts_patchtst`) — 1.4.707 (2026-12-05)

- Implementada a classe `TsPatchTst` (com `_PatchTstNetwork`, segmentação em patches temporais
  com end-padding replicado, codificação posicional aprendível, independência de canais sobre
  encoder Transformer compartilhado e cabeça linear) sobre `(_TorchTsMixin, TsRegSW)` em
  `src/pydaltoolboxdp/timeseries.py` e exportada em `src/pydaltoolboxdp/__init__.py`, com CPU
  por padrão, `random_state`, validação/early stopping, aprendizado incremental
  (`incremental=True` por padrão) e docstring completa com teoria, `References:` (Nie et al.
  2023; Vaswani et al. 2017; Paszke et al. 2019) e `Porting:`.
- Adicionados testes de contrato (`TsRegSW` one-step e multi-step), reprodutibilidade (`seed`),
  validação de hiperparâmetros e comprimento de patch, invariantes científicos (independência de
  canais no encoder Transformer, contagem exata de patches com padding e queda de loss) e
  aprendizado incremental em `tests/test_timeseries.py` e `tests/test_incremental.py`; `ruff
  check .` e 99 testes em `pytest` passaram.
- Criados e renderizados os exemplos Python `notebooks/timeseries/12-ts-patchtst.md` e
  `notebooks/multivariate/07-ts-patchtst-mv.md` (e respectivos `README.md`) sob `examples/`.
- Implementado o adaptador S3 fino `ts_patchtst` em `daltoolboxdp` (`1.7.707`, requerendo
  `pydaltoolboxdp>=1.4.707`), com `man/ts_patchtst.Rd`, `NAMESPACE`, testes incrementais em
  `tests/testthat/test-incremental.R` (30/30 PASS), exemplos R univariado e multivariado, gate
  `daltoolboxdp/develop/parity/timeseries_reticulate.R` exato a `1e-7` e `R CMD check --no-manual` OK.
- `python -m build`, `twine check` e smoke test da wheel `1.4.707` em venv CPU limpo validados;
  publicada no PyPI e integrada ao `main` de ambos os repositórios com autorização explícita.

## Tabular ResNet (`TorchTabResnet` / `torch_tab_resnet`) — 1.5.707 (2026-12-05)

- Implementada a classe `TorchTabResnet` (com `_TabResnetBlock` pré-normalizado e
  `_TabResnetNetwork`, despachando para `_TorchClaTabResnet(Classification)` quando `slevels` é
  informado e `_TorchRegTabResnet(Regression)` quando `slevels=None`) em
  `src/pydaltoolboxdp/supervised.py` e exportada em `src/pydaltoolboxdp/__init__.py`, com CPU
  por padrão, `random_state`, validação/early stopping, aprendizado incremental
  (`incremental=True` por padrão) e docstring completa com teoria, `References:` (Gorishniy et
  al. 2021; He et al. 2016; Paszke et al. 2019) e `Porting:`.
- Adicionados testes de contrato `Classification`/`Regression`, reprodutibilidade (`seed`),
  validação de hiperparâmetros, invariante científico da conexão residual (zerar o ramo residual
  torna o bloco uma identidade exata) e aprendizado incremental em `tests/test_supervised.py` e
  `tests/test_incremental.py`; `ruff check .` e 103 testes em `pytest` passaram.
- Criados e renderizados os exemplos Python `notebooks/classification/06-torch-tab-resnet.md` e
  `notebooks/regression/05-torch-tab-resnet.md` (e respectivos `README.md`) sob `examples/`.
- Implementado o adaptador S3 fino `torch_tab_resnet` em `daltoolboxdp` (`1.8.707`, requerendo
  `pydaltoolboxdp>=1.5.707`), com `man/torch_tab_resnet.Rd`, `NAMESPACE`, testes incrementais em
  `tests/testthat/test-incremental.R` (34/34 PASS), exemplos R de classificação e regressão,
  gate `daltoolboxdp/develop/parity/supervised_reticulate.R` exato a `1e-7` e
  `R CMD check --no-manual` OK.
- `python -m build`, `twine check` e smoke test da wheel `1.5.707` em venv CPU limpo validados;
  publicada no PyPI e integrada ao `main` de ambos os repositórios com autorização explícita.

## Tabular FT-Transformer (`TorchTabFtTransformer` / `torch_tab_fttransformer`) — 1.6.707 (2026-12-05)

- Implementada a classe `TorchTabFtTransformer` (com `_FeatureTokenizer` para atributos
  numéricos e categóricos + token `[CLS]`, encoder Transformer pre-norm e cabeça de predição,
  despachando para `Classification` quando `slevels` é informado e `Regression` quando
  `slevels=None`, com mapeamento seguro de categorias inéditas para índice `0`) em
  `src/pydaltoolboxdp/supervised.py` e exportada em `src/pydaltoolboxdp/__init__.py`, com CPU
  por padrão, `random_state`, validação/early stopping, aprendizado incremental
  (`incremental=True` por padrão) e docstring completa com teoria, `References:` (Gorishniy et
  al. 2021; Vaswani et al. 2017; Paszke et al. 2019) e `Porting:`.
- Adicionados testes de contrato `Classification`/`Regression` com dados mistos (numéricos +
  categóricos), categorias inéditas na inferência, contagem exata de tokens (`1 + n_num +
  n_cat`), reprodutibilidade (`seed`), validação de hiperparâmetros e aprendizado incremental em
  `tests/test_supervised.py` e `tests/test_incremental.py`; `ruff check .` e 107 testes em
  `pytest` passaram.
- Criados e renderizados os exemplos Python `notebooks/classification/07-torch-tab-fttransformer.md`
  e `notebooks/regression/06-torch-tab-fttransformer.md` (e respectivos `README.md`) sob `examples/`.
- Implementado o adaptador S3 fino `torch_tab_fttransformer` em `daltoolboxdp` (`1.9.707`,
  requerendo `pydaltoolboxdp>=1.6.707`), com `man/torch_tab_fttransformer.Rd`, `NAMESPACE`,
  testes incrementais em `tests/testthat/test-incremental.R` (38/38 PASS), exemplos R de
  classificação e regressão, gate `daltoolboxdp/develop/parity/supervised_reticulate.R` exato a
  `1e-7` e `R CMD check --no-manual` OK.
- `python -m build`, `twine check` e smoke test da wheel `1.6.707` em venv CPU limpo validados;
  publicada no PyPI e integrada ao `main` de ambos os repositórios com autorização explícita.

## TranAD para detecção de anomalias (`HanTranAd` / `han_tranad`) — 1.7.707 (2026-12-05)

- Implementada a classe `HanTranAd` (com `_TranAdNetwork`, reconstrução Transformer em duas
  fases condicionada ao focus score `c = (o1 - x)^2` e perda evolutiva `w*MSE(o1,x) +
  (1-w)*MSE(o2,x)`) sobre `pyharbinger.Harbinger` em `src/pydaltoolboxdp/events.py` e exportada
  em `src/pydaltoolboxdp/__init__.py`, com CPU por padrão, `random_state`, validação/early
  stopping, aprendizado incremental (`incremental=True` por padrão) e docstring completa com
  teoria, `References:` (Tuli, Casale, & Jennings 2022; Vaswani et al. 2017; Salles et al. 2020)
  e `Porting:`.
- Adicionados testes de contrato `Harbinger`, reprodutibilidade (`seed`), validação de
  hiperparâmetros, restauração de `NaN`, invariantes científicos (focus score exato, saídas em
  `[0, 1]` e elevação de resíduo no pico anômalo) e aprendizado incremental em
  `tests/test_events.py` e `tests/test_incremental.py`; `ruff check .` e 111 testes em `pytest`
  passaram.
- Criado e renderizado o exemplo Python `notebooks/events/04-han-tranad.md` (e `README.md`) sob
  `examples/`.
- Implementado o adaptador S3 fino `han_tranad` em `daltoolboxdp` (`1.10.707`, requerendo
  `pydaltoolboxdp>=1.7.707`), com `man/han_tranad.Rd`, `NAMESPACE` (`S3method(harbinger::detect,
  han_tranad)`), testes incrementais em `tests/testthat/test-incremental.R` (41/41 PASS),
  exemplo R `notebooks/anomalies/87-transformer-han_tranad.Rmd`, gate
  `daltoolboxdp/develop/parity/tranad_reticulate.R` exato a `1e-7` e `R CMD check --no-manual` OK.
- `python -m build`, `twine check` e smoke test da wheel `1.7.707` em venv CPU limpo validados;
  publicada no PyPI e integrada ao `main` de ambos os repositórios com autorização explícita.

## Fechamento operacional e pré-CRAN — CI, matriz e `--as-cran` (2026-12-05)

- **CI CPU-only (`pydaltoolboxdp`):** criado `.github/workflows/ci.yml` (commit `ecbc265`),
  executando `ruff check .`, `pytest`, `python -m build`, `twine check dist/*` e smoke test da
  wheel em venv limpo, na matriz Python 3.10–3.13. PyTorch instalado do índice CPU
  (`download.pytorch.org/whl/cpu`) e `CUDA_VISIBLE_DEVICES=""`, sem exigir CUDA. YAML validado;
  `ruff` e 111 testes verdes no ambiente local.
- **Matriz de compatibilidade (`daltoolboxdp`):** `README.Rmd` atualizado e `README.md`
  regenerado (commit `1376b9e`) refletindo o pareamento 0.5.x → `pydaltoolboxdp 1.7.707` ↔
  `daltoolboxdp 1.10.717`, com os 7 modelos pós-`1.0.0` e `incremental = TRUE` documentado, além
  das descrições de exemplos atualizadas.
- **Padrão de instalação `pak`:** substituído `library(devtools)` + `devtools::install_github`
  por `# install.packages("pak")` + `pak::pak("cefet-rj-dal/<pkg>")` nos READMEs, e
  `devtools::install(...)` por `pak::local_install(dependencies = TRUE)` nos `package.R`, nos 5
  pacotes R (daltoolbox `eab6f06`, harbinger `0428ce2b`, tspredit `5df326c`, heimdall `b6653f4`,
  daltoolboxdp `0ad29b4`). Integrados em `origin` com autorização explícita.
- **Verificação `--as-cran` dos 5 pacotes R (R 4.5.0, Windows, vignettes no `heimdall`):** todos
  com status OK, sem ERROR nem WARNING. NOTEs residuais apenas de `incoming feasibility` /
  `Days since last update` (prazo de submissão ao CRAN, irrelevante) e, nos pacotes checados
  antes do ajuste de ambiente, `V8 unavailable`.
- **Correções de NOTE:** no `tspredit`, URL do Ipeadata `http://www.ipeadata.gov.br` →
  `https://www.ipeadata.gov.br/` na fonte roxygen (`R/tspredbench.R`) e nos `.Rd`
  (`ipeadata.d`, `ipeadata.m`), commit `d46d286` em `origin`. Instalado `V8` 8.3.0 no ambiente R
  local (engine 14.6.202.33), eliminando o NOTE de renderização de matemática: o `heimdall`,
  checado após a instalação, já passou sem esse NOTE.
- **Sem publicação:** nenhuma release ou upload ao PyPI nesta sessão; apenas commits documentais
  e de CI integrados ao `main`.

## Uniformização da paridade R↔Python — Fase C (2026-12-05)

- **Alinhamento ao padrão canônico (Perfil D):** adicionada a legenda compartilhada de veredictos
  (`bridge-exact` / `exact` / `✨` / `🐞`) ao `develop/parity.md` e documentada em
  `develop/parity/README.md` a convenção de localização dos scripts `*_reticulate.R` (JSONs no
  repo Python; gates de classes `daltoolboxdp` no repo R; `events_reticulate.R` no repo Python
  por orquestrar contratos R que vivem no `harbinger`). Commit `16a7a54`.
- **Ritual de paridade committada (Fase F2):** incorporado às regras permanentes de
  `develop/planejamento.md`. Sem mudança de código nem publicação.


## Governança unificada de documentação/paridade e alinhamento Boeing — 1.10.727 (2026-12-06)

- Adotada a autoridade única `develop/documentation_authority.md` e consolidada a paridade em duas camadas (Design/API + Behavioral) no único `develop/parity.md` (removido `mapeamento.md`).
- Padronizados logo, badges dinâmicos (incluindo `img.shields.io/pypi/dm/pydaltoolboxdp`) e `[project.urls]` (`Examples`) sem versões fixas no `README.md`.
- Formalizada a política de versionamento Boeing conduzida pelo Python e alinhada a versão para **1.10.727** (+1 sequência Boeing sobre o R 1.10.717).

